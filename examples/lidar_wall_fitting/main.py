#!/usr/bin/env python

"""
Localizes a 2D lidar in a rectangular room by fitting lines to the room's walls
in one scan.

A segmentation step has grouped the scan's points by wall, but furniture and
people in front of a wall block some of its beams, so their points end up in
that wall's group. A least squares fit lets those points pull the walls toward
them. A Cauchy loss of each point's distance from its wall ignores points much
farther away than the range noise, and constraining adjacent walls to be
perpendicular uses the fact that the room is rectangular.

The lidar is at the origin of its own frame, so a wall's closest point to the
origin is the lidar's closest point on that wall. Its norm is the lidar's
distance from the wall, and the walls' directions give the lidar's heading.
"""

import math
import sys

import numpy as np
import numpy.typing as npt
from sleipnir.autodiff import Real, log
from sleipnir.optimization import ExitStatus, Problem

Vector = npt.NDArray[np.float64]


def ray_box_distance(
    origin: Vector, direction: Vector, box_min: Vector, box_max: Vector
) -> float | None:
    """
    Returns the distance along a ray to a box aligned with the room's axes, or
    None if the ray misses it.

    Parameter ``origin``:
        The ray's origin, outside the box.

    Parameter ``direction``:
        The ray's unit direction.

    Parameter ``box_min``:
        The box's corner with the smallest coordinates.

    Parameter ``box_max``:
        The box's corner with the largest coordinates.

    Returns:
        The distance along the ray to the box.
    """
    # The ray is inside the box's x and y extents between the distances where
    # it crosses each pair of sides, so it hits the box where the later entry
    # distance comes before the earlier exit distance
    with np.errstate(divide="ignore"):
        t_min = (box_min - origin) / direction
        t_max = (box_max - origin) / direction
    entry = float(np.max(np.minimum(t_min, t_max)))
    exit = float(np.min(np.maximum(t_min, t_max)))
    if entry > exit or entry <= 0.0:
        return None
    return entry


def fit_walls(
    points: list[tuple[Vector, int]], robust: bool
) -> list[tuple[Vector, Vector]] | None:
    """
    Fits lines to the walls.

    Parameter ``points``:
        The lidar points, each a position in the lidar's frame and the index of
        the wall whose group it's in.

    Parameter ``robust``:
        Whether to use a Cauchy loss and constrain adjacent walls to be
        perpendicular instead of using least squares.

    Returns:
        Each wall's unit direction and the lidar's closest point on it, in the
        lidar's frame, or None if the solver failed.
    """
    problem = Problem()

    # Each wall's initial guess is the line through the first and last points
    # in its group
    walls = []
    for wall in range(4):
        group = [position for position, i in points if i == wall]
        line = problem.line2_decision_variable()
        line.set_value(group[0], group[-1] - group[0])
        walls.append(line)
    directions = [line.direction() for line in walls]

    # The signed distance from a point p to a wall is d × (p − o), where d is
    # the wall's direction and o is its closest point to the origin. Points much
    # farther than c from their wall barely affect the Cauchy loss.
    c = 0.03
    J = Real(0.0)
    for position, wall in points:
        d = directions[wall]
        o = walls[wall].closest_point_to_origin()
        r = d[0] * (position[1] - o[1]) - d[1] * (position[0] - o[0])
        if robust:
            J += c**2 * log(1.0 + r**2 / c**2)
        else:
            J += r**2
    problem.minimize(J)

    # Adjacent walls are perpendicular, which also makes opposite walls parallel
    if robust:
        for wall in range(3):
            d1 = directions[wall]
            d2 = directions[wall + 1]
            problem.subject_to(d1[0] * d2[0] + d1[1] * d2[1] == 0.0)

    if problem.solve() != ExitStatus.SUCCESS:
        return None

    return [
        (
            line.direction().value().ravel(),
            line.closest_point_to_origin().value().ravel(),
        )
        for line in walls
    ]


def main() -> None:
    # The room is 6 m long along its x-axis and 4 m wide. Its walls are, in
    # order, y = 0, x = 6, y = 4, and x = 0.
    length = 6.0
    width = 4.0

    # The lidar's position and heading in the room
    lidar_position = np.array([2.2, 1.5])
    lidar_heading = 0.4

    # A cabinet against wall x = 0, a sofa against wall y = 4, and a person
    # block some of the lidar's beams
    obstacles = [
        (np.array([0.0, 0.8]), np.array([0.5, 2.6])),
        (np.array([2.6, 3.1]), np.array([4.8, 4.0])),
        (np.array([4.3, 0.8]), np.array([4.7, 1.2])),
    ]

    # Standard deviation of each range measurement
    σ = 0.01

    # The lidar takes 360 range measurements, one per degree. The seed is fixed
    # so the results are repeatable.
    rng = np.random.default_rng(1)
    points = []
    for beam in range(360):
        angle = math.radians(beam)
        room_direction = np.array(
            [math.cos(lidar_heading + angle), math.sin(lidar_heading + angle)]
        )

        # The beam's distance to each wall, in the walls' order
        with np.errstate(divide="ignore"):
            wall_distances = np.array(
                [
                    -lidar_position[1] / room_direction[1],
                    (length - lidar_position[0]) / room_direction[0],
                    (width - lidar_position[1]) / room_direction[1],
                    -lidar_position[0] / room_direction[0],
                ]
            )
        wall = int(np.argmin(np.where(wall_distances > 0.0, wall_distances, np.inf)))
        range_ = float(wall_distances[wall])

        # An obstacle in front of the wall returns the beam first, but its point
        # stays in the wall's group
        for box_min, box_max in obstacles:
            distance = ray_box_distance(
                lidar_position, room_direction, box_min, box_max
            )
            if distance is not None and distance < range_:
                range_ = distance

        range_ += rng.normal(0.0, σ)
        points.append((range_ * np.array([math.cos(angle), math.sin(angle)]), wall))

    print(
        f"True position: ({lidar_position[0]:.4f}, {lidar_position[1]:.4f}) m, "
        f"heading: {lidar_heading:.4f} rad"
    )

    for robust in (False, True):
        walls = fit_walls(points, robust)
        if walls is None:
            sys.exit(1)

        # The lidar's distances from the walls x = 0 and y = 0 are its position
        # in the room. Wall y = 0 runs along the room's x-axis, so its direction
        # in the lidar's frame is the room's x-axis rotated by −heading. Lines
        # have no orientation, so the heading is only known up to a half turn.
        x = np.linalg.norm(walls[3][1])
        y = np.linalg.norm(walls[0][1])
        d = walls[0][0]
        heading = math.remainder(-math.atan2(d[1], d[0]), math.pi)

        name = "Robust fit" if robust else "Least squares"
        print(f"{name} position: ({x:.4f}, {y:.4f}) m, heading: {heading:.4f} rad")


if __name__ == "__main__":
    main()
