import numpy as np
import pytest
from sleipnir.autodiff import Gradient, Translation2
from sleipnir.optimization import Problem


def test_translation2_norm_and_squared_norm() -> None:
    problem = Problem()
    p = problem.translation2_decision_variable()
    p.set_value(np.array([3.0, -4.0]))

    norm = p.norm()
    assert norm.value() == pytest.approx(5.0)
    # ∂/∂p ‖p‖ = p/‖p‖
    assert Gradient(norm, p.x()).value()[0, 0] == pytest.approx(0.6)
    assert Gradient(norm, p.y()).value()[0, 0] == pytest.approx(-0.8)

    squared_norm = p.squared_norm()
    assert squared_norm.value() == 25.0
    # ∂/∂p ‖p‖² = 2p
    assert Gradient(squared_norm, p.x()).value()[0, 0] == 6.0
    assert Gradient(squared_norm, p.y()).value()[0, 0] == -8.0


def test_translation2_dot_and_cross() -> None:
    problem = Problem()
    a = problem.translation2_decision_variable()
    a.set_value(np.array([2.0, 1.0]))
    b = Translation2(np.array([-1.0, 3.0]))

    dot = a.dot(b)
    assert dot.value() == 1.0
    # ∂/∂a (a ⋅ b) = b
    assert Gradient(dot, a.x()).value()[0, 0] == -1.0
    assert Gradient(dot, a.y()).value()[0, 0] == 3.0

    cross = a.cross(b)
    assert cross.value() == 7.0
    # ∂/∂a (a_x b_y − a_y b_x) = (b_y, −b_x)
    assert Gradient(cross, a.x()).value()[0, 0] == 3.0
    assert Gradient(cross, a.y()).value()[0, 0] == 1.0

    # b is counterclockwise from a, so swapping the operands flips the sign
    assert b.cross(a).value() == -7.0

    # Unit x cross unit y is +1
    x_hat = Translation2(np.array([1.0, 0.0]))
    y_hat = Translation2(np.array([0.0, 1.0]))
    assert x_hat.cross(y_hat).value() == 1.0
