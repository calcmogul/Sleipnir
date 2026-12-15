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
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sleipnir.autodiff import Real
from sleipnir.optimization import ExitStatus, Problem, cauchy_loss

Vector = npt.NDArray[np.float64]


@dataclass
class Point:
    """
    A lidar point.

    Attributes:
        position: The point's position in the lidar's frame.
        wall: The index of the wall whose group the point is in.
    """

    position: Vector
    wall: int


@dataclass
class Box:
    """
    A box-shaped obstacle aligned with the room's axes.

    Attributes:
        min: The box's corner with the smallest coordinates, in the room's
            frame.
        max: The box's corner with the largest coordinates, in the room's
            frame.
    """

    min: Vector
    max: Vector


@dataclass
class Wall:
    """
    A fitted wall.

    Attributes:
        direction: The wall's unit direction in the lidar's frame.
        closest_point: The lidar's closest point on the wall, in the lidar's
            frame.
    """

    direction: Vector
    closest_point: Vector


def ray_box_distance(origin: Vector, direction: Vector, box: Box) -> float | None:
    """
    Returns the distance along a ray to a box, or None if the ray misses it.

    Args:
        origin: The ray's origin, outside the box.
        direction: The ray's unit direction.
        box: The box.

    Returns:
        The distance along the ray to the box.
    """
    # The ray is inside the box's x and y extents between the distances where
    # it crosses each pair of sides, so it hits the box where the later entry
    # distance comes before the earlier exit distance
    with np.errstate(divide="ignore"):
        t_min = (box.min - origin) / direction
        t_max = (box.max - origin) / direction
    entry = float(np.max(np.minimum(t_min, t_max)))
    exit = float(np.min(np.maximum(t_min, t_max)))
    if entry > exit or entry <= 0.0:
        return None
    return entry


def fit_walls(points: list[Point], robust: bool) -> list[Wall] | None:
    """
    Fits lines to the walls.

    Args:
        points: The lidar points.
        robust: Whether to use a Cauchy loss and constrain adjacent walls to be
            perpendicular instead of using least squares.

    Returns:
        The fitted walls, or None if the solver failed.
    """
    problem = Problem()

    # Each wall's initial guess is the line through the first and last points
    # in its group
    walls = []
    for wall in range(4):
        group = [point.position for point in points if point.wall == wall]
        line = problem.line2_decision_variable()
        line.set_value(group[0], group[-1] - group[0])
        walls.append(line)
    directions = [line.direction() for line in walls]

    # The Cauchy loss's scale is a few times the range noise
    c = 0.03

    J = Real(0.0)
    for point in points:
        r = walls[point.wall].signed_distance(point.position)
        if robust:
            J += cauchy_loss(r * r, c)
        else:
            J += r * r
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
        Wall(line.direction().value(), line.closest_point_to_origin().value())
        for line in walls
    ]


def main() -> None:
    # The room is 6 m long along its x-axis and 4 m wide. Its walls are, in
    # order, y = 0, x = 6, y = 4, and x = 0.
    length = 6.0
    width = 4.0

    # The lidar's position and heading in the room
    lidar_position = np.array([[2.2], [1.5]])
    lidar_heading = 0.4

    # A cabinet against wall x = 0, a sofa against wall y = 4, and a person
    # block some of the lidar's beams
    obstacles = [
        Box(np.array([[0.0], [0.8]]), np.array([[0.5], [2.6]])),
        Box(np.array([[2.6], [3.1]]), np.array([[4.8], [4.0]])),
        Box(np.array([[4.3], [0.8]]), np.array([[4.7], [1.2]])),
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
            [[math.cos(lidar_heading + angle)], [math.sin(lidar_heading + angle)]]
        )

        # The beam's distance to each wall, in the walls' order
        with np.errstate(divide="ignore"):
            wall_distances = np.array(
                [
                    -lidar_position[1, 0] / room_direction[1, 0],
                    (length - lidar_position[0, 0]) / room_direction[0, 0],
                    (width - lidar_position[1, 0]) / room_direction[1, 0],
                    -lidar_position[0, 0] / room_direction[0, 0],
                ]
            )
        wall = int(np.argmin(np.where(wall_distances > 0.0, wall_distances, np.inf)))
        range_ = float(wall_distances[wall])

        # An obstacle in front of the wall returns the beam first, but its point
        # stays in the wall's group
        for obstacle in obstacles:
            distance = ray_box_distance(lidar_position, room_direction, obstacle)
            if distance is not None and distance < range_:
                range_ = distance

        range_ += rng.normal(0.0, σ)
        points.append(
            Point(range_ * np.array([[math.cos(angle)], [math.sin(angle)]]), wall)
        )

    print(
        f"True position: ({lidar_position[0, 0]:.4f}, {lidar_position[1, 0]:.4f}) m, "
        f"heading: {lidar_heading:.4f} rad"
    )

    fits = []
    for robust in (False, True):
        walls = fit_walls(points, robust)
        if walls is None:
            sys.exit(1)

        # The lidar's distances from the walls x = 0 and y = 0 are its position
        # in the room. Wall y = 0 runs along the room's x-axis, so its direction
        # in the lidar's frame is the room's x-axis rotated by −heading. Lines
        # have no orientation, so the heading is only known up to a half turn.
        x = np.linalg.norm(walls[3].closest_point)
        y = np.linalg.norm(walls[0].closest_point)
        d = walls[0].direction
        heading = math.remainder(-math.atan2(d[1, 0], d[0, 0]), math.pi)

        name = "Robust fit" if robust else "Least squares"
        print(f"{name} position: ({x:.4f}, {y:.4f}) m, heading: {heading:.4f} rad")
        fits.append((name, walls, np.array([[x], [y]])))

    # The plot is in the room's frame. The true lidar pose maps the scan and the
    # fitted walls from the lidar's frame into it, so a fitted wall's offset
    # from the room's wall is its fit error.
    rotation = np.array(
        [
            [math.cos(lidar_heading), -math.sin(lidar_heading)],
            [math.sin(lidar_heading), math.cos(lidar_heading)],
        ]
    )

    plt.figure()
    ax = plt.gca()
    ax.set_title("Lidar Wall Fitting")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")

    ax.plot(
        [0.0, length, length, 0.0, 0.0],
        [0.0, 0.0, width, width, 0.0],
        color="grey",
        linewidth=4,
        alpha=0.5,
        label="Room",
    )
    for i, obstacle in enumerate(obstacles):
        size = obstacle.max - obstacle.min
        ax.add_patch(
            plt.Rectangle(
                (obstacle.min[0, 0], obstacle.min[1, 0]),
                size[0, 0],
                size[1, 0],
                color="grey",
                alpha=0.3,
                label="Obstacles" if i == 0 else None,
            )
        )

    room_points = lidar_position + rotation @ np.hstack(
        [point.position for point in points]
    )
    groups = np.array([point.wall for point in points])
    for wall, name in enumerate(["y = 0", "x = 6", "y = 4", "x = 0"]):
        ax.scatter(
            room_points[0, groups == wall],
            room_points[1, groups == wall],
            s=4,
            label=f"Wall {name} points",
        )

    ax.plot(
        lidar_position[0, 0],
        lidar_position[1, 0],
        color="black",
        marker="x",
        linestyle="none",
        label="True position",
    )

    for (name, walls, position), color, linestyle, marker in zip(
        fits, ["C4", "black"], ["--", "-"], ["^", "o"]
    ):
        for i, wall in enumerate(walls):
            point = lidar_position + rotation @ wall.closest_point
            direction = rotation @ wall.direction
            ends = point + direction * np.array([[-10.0, 10.0]])
            ax.plot(
                ends[0],
                ends[1],
                color=color,
                linestyle=linestyle,
                linewidth=1,
                label=f"{name} walls" if i == 0 else None,
            )
        ax.plot(
            position[0, 0],
            position[1, 0],
            color=color,
            marker=marker,
            fillstyle="none",
            linestyle="none",
            label=f"{name} position",
        )

    ax.set_xlim(-0.5, length + 0.5)
    ax.set_ylim(-0.5, width + 0.5)
    ax.set_aspect("equal")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
