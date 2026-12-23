import math
from collections.abc import Callable
from typing import Any

import numpy as np
from sleipnir import autodiff
from sleipnir.autodiff import Pose2, Real, RealMatrix, Rotation3, Twist2
from sleipnir.optimization import rk4


def order(
    f: Callable[[Any, float], Any], x_0: Any, error: Callable[[Any, Any], float]
) -> float:
    """
    Returns the order of accuracy of rk4() over 1 s from x₀. The state is a
    tuple of a rotation or pose and the time. error(a, b) returns the distance
    between two rotations or poses.
    """

    def integrate(steps: int) -> Any:
        x = (x_0, Real(0.0))
        for _ in range(steps):
            x = rk4(f, x, 0.0, 1.0 / steps)
        return x[0]

    expected = integrate(100)
    return math.log2(error(integrate(5), expected) / error(integrate(10), expected))


def test_rotation3() -> None:
    # The rotation axis changes over time
    def f(x: tuple[Rotation3, Real], u: float) -> tuple[RealMatrix, Real]:
        t = x[1]
        return RealMatrix([[4.0 * autodiff.cos(3.0 * t)], [4.0 * t], [2.0]]), Real(1.0)

    def error(a: Rotation3, b: Rotation3) -> float:
        return float(np.linalg.norm(a.relative_to(b).to_vector().value()))

    assert order(f, Rotation3(1.0, 0.0, 0.0, 0.0), error) > 3.5


def test_pose2() -> None:
    # The arc's curvature changes over time
    def f(x: tuple[Pose2, Real], u: float) -> tuple[Twist2, Real]:
        t = x[1]
        linear = RealMatrix([[4.0 * autodiff.cos(3.0 * t)], [4.0 * t]])
        return Twist2(linear, 4.0 * autodiff.sin(3.0 * t)), Real(1.0)

    def error(a: Pose2, b: Pose2) -> float:
        return float(np.linalg.norm(a.relative_to(b).translation().value()))

    assert order(f, Pose2(np.array([[1.0], [2.0]]), 0.5), error) > 3.5
