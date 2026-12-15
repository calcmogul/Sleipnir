#!/usr/bin/env python

"""
Maps the straight edges of a corridor with a stereo camera rig while estimating
the rig's trajectory (bundle adjustment with line landmarks).

Man-made scenes have long straight edges, like wall–floor junctions and door
frames, that stay detectable where point features are scarce. An infinite 3D
line has four degrees of freedom, which a Line3 decision variable stores
without constraints.

A single camera can't observe absolute scale, and a camera moving straight down
a corridor can't triangulate the lines parallel to its motion. A stereo rig's
two cameras are a known baseline apart, which fixes the scale and triangulates
those lines in every keyframe.

Each detection is a 2D line segment. Its endpoints don't correspond to points on
the 3D line, since detectors break and shorten edges, so the error of a
detection is the pixel distance from each of its endpoints to the projected
line.
"""

import math
import sys
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import Rotation
from sleipnir.autodiff import Line3, Pose3, Rotation3, Twist3
from sleipnir.optimization import ExitStatus, Problem

Vector = npt.NDArray[np.float64]


@dataclass
class Segment:
    """
    A 3D line segment.

    Attributes:
        start: The first endpoint.
        end: The second endpoint.
    """

    start: Vector
    end: Vector


@dataclass
class Detection:
    """
    A line segment detected in a camera image.

    Attributes:
        keyframe: The index of the keyframe.
        camera: The index of the camera in the rig.
        line: The index of the line.
        endpoints: The pixel coordinates (u, v) of the detected segment's
            endpoints.
    """

    keyframe: int
    camera: int
    line: int
    endpoints: list[tuple[float, float]]


def main() -> None:
    # Number of keyframes
    N = 8

    # Camera calibration: the focal length and principal point in pixels
    f = 600.0
    cx = 640.0
    cy = 480.0

    # Distance between the rig's two cameras
    baseline = 0.2

    # Standard deviation of a detected endpoint's pixel coordinates. Fitting a
    # line to an edge's pixels locates it to a fraction of a pixel.
    σ_pixel = 0.5

    # The corridor is 2 m wide, 2.5 m high, and 10 m long. It runs along the
    # world's x-axis, with z up. Its lines are the wall–floor and wall–ceiling
    # junctions, a door frame on each side wall, and a doorway in the end wall.
    true_lines = [
        Segment(np.array([start]).T, np.array([end]).T)
        for start, end in [
            # Wall–floor and wall–ceiling junctions
            ((6.0, 1.0, 0.0), (10.0, 1.0, 0.0)),
            ((6.0, -1.0, 0.0), (10.0, -1.0, 0.0)),
            ((6.0, 1.0, 2.5), (10.0, 1.0, 2.5)),
            ((6.0, -1.0, 2.5), (10.0, -1.0, 2.5)),
            # Left door frame
            ((6.5, 1.0, 0.0), (6.5, 1.0, 2.0)),
            ((7.4, 1.0, 0.0), (7.4, 1.0, 2.0)),
            ((6.5, 1.0, 2.0), (7.4, 1.0, 2.0)),
            # Right door frame
            ((8.0, -1.0, 0.0), (8.0, -1.0, 2.0)),
            ((8.9, -1.0, 0.0), (8.9, -1.0, 2.0)),
            ((8.0, -1.0, 2.0), (8.9, -1.0, 2.0)),
            # End wall doorway
            ((10.0, 0.45, 0.0), (10.0, 0.45, 2.0)),
            ((10.0, -0.45, 0.0), (10.0, -0.45, 2.0)),
            ((10.0, -0.45, 2.0), (10.0, 0.45, 2.0)),
        ]
    ]
    L = len(true_lines)

    # The rig walks 0.5 m down the corridor per keyframe, weaving and yawing
    # slightly. The rig frame is x forward, y left, and z up. world2rig maps a
    # point in the rig's frame to the world frame.
    true_world2rig = []
    for i in range(N):
        phase = math.pi * i / 4.0
        yaw = 0.08 * math.sin(phase + 0.5)
        true_world2rig.append(
            Pose3(
                np.array(
                    [
                        [0.5 * i],
                        [0.15 * math.sin(phase)],
                        [1.2 + 0.03 * math.sin(2.0 * phase)],
                    ]
                ),
                Rotation3(math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)),
            )
        )

    # The cameras are x right, y down, and z forward, and are half the baseline
    # to the left and right of the rig's origin
    x, y, z, w = Rotation.from_matrix(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ]
    ).as_quat()
    rig2camera_rotation = Rotation3(w, x, y, z)
    rig2camera = [
        Pose3(np.array([[0.0], [baseline / 2.0], [0.0]]), rig2camera_rotation),
        Pose3(np.array([[0.0], [-baseline / 2.0], [0.0]]), rig2camera_rotation),
    ]

    # Every line is in view of both cameras in every keyframe. A detection
    # covers a random part of the line's projection, from within the first 20%
    # of the segment to within the last 20%, with pixel noise on each endpoint.
    # The seed is fixed so the results are repeatable.
    rng = np.random.default_rng(42)
    detections = []
    for i in range(N):
        for camera in range(2):
            camera2world = (true_world2rig[i] * rig2camera[camera]).inverse()
            for line, segment in enumerate(true_lines):
                start = segment.start
                end = segment.end
                fractions = (rng.uniform(0.0, 0.2), rng.uniform(0.8, 1.0))
                detection = Detection(i, camera, line, [])
                for fraction in fractions:
                    point = (camera2world @ (start + fraction * (end - start))).value()
                    u = (
                        f * point[0, 0] / point[2, 0]
                        + cx
                        + σ_pixel * rng.standard_normal()
                    )
                    v = (
                        f * point[1, 0] / point[2, 0]
                        + cy
                        + σ_pixel * rng.standard_normal()
                    )
                    detection.endpoints.append((u, v))
                detections.append(detection)

    # Odometry chains noisy relative poses between keyframes for the initial
    # guess, with standard deviations of 2 cm and 0.01 rad per keyframe. The
    # first keyframe defines the world frame.
    odometry = [true_world2rig[0]]
    for i in range(N - 1):
        noise = Twist3(rng.normal(0.0, 0.02, (3, 1)), rng.normal(0.0, 0.01, (3, 1)))
        odometry.append(
            odometry[i]
            * true_world2rig[i + 1].relative_to(true_world2rig[i])
            * noise.exp()
        )

    def triangulate(point: Vector) -> Vector:
        """
        Returns a point as triangulated from the first keyframe's stereo pair.

        A pixel of error moves the point sideways by depth/f, but changes the
        disparity f·baseline/depth by a pixel, so the depth error grows with the
        depth squared.
        """
        rig_point = (true_world2rig[0].inverse() @ point).value()
        depth = rig_point[0, 0]
        σ_depth = depth**2 * σ_pixel / (f * baseline)
        σ_lateral = depth * σ_pixel / f

        # Depth error moves the point along the ray from the rig
        rig_point *= 1.0 + rng.normal(0.0, σ_depth) / depth
        rig_point[1:] += rng.normal(0.0, σ_lateral, (2, 1))
        return (true_world2rig[0] @ rig_point).value()

    # Each line's initial guess is triangulated from the first keyframe
    initial_lines = [
        Segment(triangulate(segment.start), triangulate(segment.end))
        for segment in true_lines
    ]

    def position_errors(poses: list[Pose3]) -> Vector:
        """Each keyframe's distance from its true rig position."""
        return np.array(
            [
                np.linalg.norm(
                    pose.translation().value() - true_pose.translation().value()
                )
                for pose, true_pose in zip(poses, true_world2rig)
            ]
        )

    def line_errors(estimated_lines: list[Line3]) -> Vector:
        """
        Each line's root mean square distance from its true segment's endpoints.
        """
        return np.array(
            [
                math.sqrt(
                    (
                        estimate.distance(segment.start).value() ** 2
                        + estimate.distance(segment.end).value() ** 2
                    )
                    / 2.0
                )
                for estimate, segment in zip(estimated_lines, true_lines)
            ]
        )

    def rms(errors: Vector) -> float:
        """Root mean square of errors."""
        return math.sqrt(np.mean(errors**2))

    odometry_errors = position_errors(odometry)
    print(f"Odometry RMS position error: {rms(odometry_errors):.4f} m")
    initial_line_errors = line_errors(
        [Line3(segment.start, segment.end - segment.start) for segment in initial_lines]
    )
    print(
        f"Initial guess lines RMS endpoint distance: {rms(initial_line_errors):.4f} m"
    )

    problem = Problem()

    # The first keyframe is fixed because it defines the world frame. The stereo
    # baseline fixes the scale.
    world2rig = [odometry[0]]
    for i in range(1, N):
        pose = problem.pose3_decision_variable()
        pose.translation().set_value(odometry[i].translation().value())
        pose.rotation().set_value(*odometry[i].rotation().value())
        world2rig.append(pose)

    lines: list[Line3] = []
    for segment in initial_lines:
        line = problem.line3_decision_variable()
        line.set_value(segment.start, segment.end - segment.start)
        lines.append(line)

    # The camera poses that map world points into each camera's frame
    camera2world = [
        [(world2rig[i] * rig2camera[camera]).inverse() for camera in range(2)]
        for i in range(N)
    ]

    # The error of each detection is the distance from each of its endpoints to
    # the projected line, divided by the endpoints' noise standard deviation, so
    # the cost is the detections' negative log-likelihood up to a constant. The
    # distances are in normalized image coordinates (x̄, ȳ) = ((u − cx)/f,
    # (v − cy)/f), where the noise standard deviation is σ_pixel/f.
    σ = σ_pixel / f
    J = 0.0
    for detection in detections:
        # The line's moment n in the camera's frame is normal to the
        # plane through the line and the camera center. Every point p on the
        # line satisfies n · p = 0, so its projection (x̄, ȳ, 1) = p/p_z does
        # too.
        n = (
            camera2world[detection.keyframe][detection.camera] * lines[detection.line]
        ).moment()

        # The squared distance from (x̄, ȳ) to the projected line is
        # (n · (x̄, ȳ, 1))²/(n₀² + n₁²)
        normal_sq = n[0] ** 2 + n[1] ** 2
        for u, v in detection.endpoints:
            x̄ = (u - cx) / f
            ȳ = (v - cy) / f
            residual = n[0] * x̄ + n[1] * ȳ + n[2]
            J += residual**2 / normal_sq / σ**2
    problem.minimize(J)

    # The cost's curvature is about 10⁷ along the rig positions, so rounding
    # them to double precision alone leaves a gradient near 10⁻⁸. The tolerance
    # is above that.
    if problem.solve(tolerance=1e-6, diagnostics=True) != ExitStatus.SUCCESS:
        sys.exit(1)

    solution_errors = position_errors(world2rig)
    print(f"Solution RMS position error: {rms(solution_errors):.4f} m")

    solution_line_errors = line_errors(lines)
    print(f"Solution lines RMS endpoint distance: {rms(solution_line_errors):.4f} m")

    # The lines' names, in true_lines' order
    line_names = [
        "Left floor",
        "Right floor",
        "Left ceiling",
        "Right ceiling",
        "Left jamb 1",
        "Left jamb 2",
        "Left lintel",
        "Right jamb 1",
        "Right jamb 2",
        "Right lintel",
        "End jamb 1",
        "End jamb 2",
        "End lintel",
    ]

    # The corridor is on top, with each line labeled, and the errors are below
    fig = plt.figure(figsize=(12, 12))
    grid = fig.add_gridspec(2, 2, height_ratios=(3, 2))
    scene_ax = fig.add_subplot(grid[0, :], projection="3d")
    position_ax = fig.add_subplot(grid[1, 0])
    line_ax = fig.add_subplot(grid[1, 1])

    scene_ax.set_title("Corridor Lines (rig walks +x from x = 0 to 3.5 m)")
    scene_ax.set_xlabel("x (m)")
    scene_ax.set_ylabel("y (m)")
    scene_ax.set_zlabel("z (m)")
    # A solved line is infinite, so it's drawn between its closest points to the
    # true segment's endpoints
    solution_segments = []
    for line, segment in zip(lines, true_lines):
        c = line.closest_point_to_origin().value()
        d = line.direction().value()
        solution_segments.append(
            Segment(c + d @ d.T @ (segment.start - c), c + d @ d.T @ (segment.end - c))
        )
    for segments, label, color, linestyle, linewidth in [
        (true_lines, "True", "grey", "-", 4),
        (initial_lines, "Initial guess", "C1", "--", 1),
        (solution_segments, "Solution", "C0", "-", 1),
    ]:
        for i, segment in enumerate(segments):
            points = np.hstack([segment.start, segment.end])
            scene_ax.plot(
                points[0],
                points[1],
                points[2],
                color=color,
                linestyle=linestyle,
                linewidth=linewidth,
                alpha=0.5 if color == "grey" else 1.0,
                label=label if i == 0 else None,
            )
    for segment, name in zip(true_lines, line_names):
        midpoint = (segment.start + segment.end) / 2.0
        scene_ax.text(midpoint[0, 0], midpoint[1, 0], midpoint[2, 0], name, fontsize=8)
    scene_ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    scene_ax.set_aspect("equal")
    scene_ax.set_yticks([-1.0, 0.0, 1.0])
    scene_ax.view_init(elev=20, azim=-150)

    position_ax.set_title("Rig Position Error")
    position_ax.set_xlabel("Keyframe")
    position_ax.set_ylabel("Error (cm)")
    keyframes = np.arange(N)
    position_ax.plot(
        keyframes, 100.0 * odometry_errors, color="C1", marker="o", label="Odometry"
    )
    position_ax.plot(
        keyframes, 100.0 * solution_errors, color="C0", marker="o", label="Solution"
    )
    position_ax.legend()

    line_ax.set_title("Line Error")
    line_ax.set_ylabel("RMS endpoint distance (cm)")
    width = 0.4
    line_ax.bar(
        np.arange(L) - width / 2.0,
        100.0 * initial_line_errors,
        width,
        color="C1",
        label="Initial guess",
    )
    line_ax.bar(
        np.arange(L) + width / 2.0,
        100.0 * solution_line_errors,
        width,
        color="C0",
        label="Solution",
    )
    line_ax.set_xticks(np.arange(L), line_names, rotation=45, ha="right")
    line_ax.legend()

    fig.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
