import numpy as np
import pytest
from sleipnir.autodiff import Gradient, Translation3
from sleipnir.optimization import Problem


def test_translation3_norm_and_squared_norm() -> None:
    problem = Problem()
    p = problem.translation3_decision_variable()
    p.set_value(np.array([2.0, -3.0, 6.0]))

    norm = p.norm()
    assert norm.value() == pytest.approx(7.0)
    # ∂/∂p ‖p‖ = p/‖p‖
    assert Gradient(norm, p.x()).value()[0, 0] == pytest.approx(2.0 / 7.0)
    assert Gradient(norm, p.y()).value()[0, 0] == pytest.approx(-3.0 / 7.0)
    assert Gradient(norm, p.z()).value()[0, 0] == pytest.approx(6.0 / 7.0)

    squared_norm = p.squared_norm()
    assert squared_norm.value() == 49.0
    # ∂/∂p ‖p‖² = 2p
    assert Gradient(squared_norm, p.x()).value()[0, 0] == 4.0
    assert Gradient(squared_norm, p.y()).value()[0, 0] == -6.0
    assert Gradient(squared_norm, p.z()).value()[0, 0] == 12.0


def test_translation3_dot_and_cross() -> None:
    problem = Problem()
    a = problem.translation3_decision_variable()
    a.set_value(np.array([2.0, 1.0, -1.0]))
    b = Translation3(np.array([-1.0, 3.0, 2.0]))

    dot = a.dot(b)
    assert dot.value() == -1.0
    # ∂/∂a (a ⋅ b) = b
    assert Gradient(dot, a.x()).value()[0, 0] == -1.0
    assert Gradient(dot, a.y()).value()[0, 0] == 3.0
    assert Gradient(dot, a.z()).value()[0, 0] == 2.0

    cross = a.cross(b)
    assert np.array_equal(cross.value(), [5.0, -3.0, 7.0])
    # ∂/∂a (a × b)_x = ∂/∂a (a_y b_z − a_z b_y) = (0, b_z, −b_y)
    assert Gradient(cross.x(), a.x()).value()[0, 0] == 0.0
    assert Gradient(cross.x(), a.y()).value()[0, 0] == 2.0
    assert Gradient(cross.x(), a.z()).value()[0, 0] == -3.0

    # Swapping the operands flips the sign
    assert np.array_equal(b.cross(a).value(), [-5.0, 3.0, -7.0])

    # Unit x cross unit y is unit z
    x_hat = Translation3(np.array([1.0, 0.0, 0.0]))
    y_hat = Translation3(np.array([0.0, 1.0, 0.0]))
    assert np.array_equal(x_hat.cross(y_hat).value(), [0.0, 0.0, 1.0])
