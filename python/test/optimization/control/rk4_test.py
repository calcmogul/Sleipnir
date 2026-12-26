import math
from collections.abc import Callable
from typing import Any

import numpy as np
from sleipnir import autodiff
from sleipnir.autodiff import Pose2, Pose3, Real, RealMatrix, Rotation3, Twist2, Twist3
from sleipnir.optimization import rk4


def order(
    f: Callable[[Any, float], Any], x_0: Any, error: Callable[[Any, Any], float]
) -> float:
    """
    Returns the order of accuracy of rk4() over 1 s from x₀. The state is a
    tuple of the time and a rotation or pose. error(a, b) returns the distance
    between two rotations or poses.
    """

    def integrate(steps: int) -> Any:
        x = (Real(0.0), x_0)
        for _ in range(steps):
            x = rk4(f, x, 0.0, 1.0 / steps)
        return x[1]

    expected = integrate(100)
    return math.log2(error(integrate(5), expected) / error(integrate(10), expected))


def test_rotation3() -> None:
    # The rotation axis changes over time
    def f(x: tuple[Real, Rotation3], u: float) -> tuple[Real, RealMatrix]:
        t = x[0]
        return Real(1.0), RealMatrix([[4.0 * autodiff.cos(3.0 * t)], [4.0 * t], [2.0]])

    def error(a: Rotation3, b: Rotation3) -> float:
        return float(np.linalg.norm(a.relative_to(b).to_vector().value()))

    assert order(f, Rotation3(1.0, 0.0, 0.0, 0.0), error) > 3.5


def test_pose2() -> None:
    # The arc's curvature changes over time
    def f(x: tuple[Real, Pose2], u: float) -> tuple[Real, Twist2]:
        t = x[0]
        linear = RealMatrix([[4.0 * autodiff.cos(3.0 * t)], [4.0 * t]])
        return Real(1.0), Twist2(linear, 4.0 * autodiff.sin(3.0 * t))

    def error(a: Pose2, b: Pose2) -> float:
        return float(np.linalg.norm(a.relative_to(b).translation().value()))

    assert order(f, Pose2(np.array([[1.0], [2.0]]), 0.5), error) > 3.5


def test_pose3() -> None:
    # The screw axis changes over time
    def f(x: tuple[Real, Pose3], u: float) -> tuple[Real, Twist3]:
        t = x[0]
        linear = RealMatrix([[4.0 * autodiff.cos(3.0 * t)], [4.0 * t], [2.0]])
        angular = RealMatrix([[4.0 * t], [2.0], [4.0 * autodiff.sin(3.0 * t)]])
        return Real(1.0), Twist3(linear, angular)

    def error(a: Pose3, b: Pose3) -> float:
        return float(np.linalg.norm(a.relative_to(b).translation().value()))

    x_0 = Pose3(np.array([[1.0], [2.0], [3.0]]), Rotation3(1.0, 0.0, 0.0, 0.0))
    assert order(f, x_0, error) > 3.5
