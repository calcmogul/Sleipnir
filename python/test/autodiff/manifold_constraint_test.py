import math
import operator
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from sleipnir.autodiff import (
    ExpressionType,
    Line2,
    Line3,
    Pose3,
    RealMatrix,
    Rotation2,
    Rotation3,
)
from sleipnir.optimization import (
    ExitStatus,
    Problem,
    bounds,
)
from tolerance import solution_tolerance


def test_heading_equality_from_the_opposite_heading() -> None:
    problem = Problem()
    pose = problem.pose2_decision_variable()

    # The initial heading is 0, opposite the constrained heading
    problem.minimize((pose.translation() - np.array([[1.0], [2.0]])).squared_norm())
    problem.subject_to(pose.rotation() == Rotation2(math.pi))

    assert problem.equality_constraint_type() == ExpressionType.NONLINEAR
    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert abs(pose.rotation().value()) == pytest.approx(
        math.pi, abs=solution_tolerance(1)
    )
    assert pose.translation()[0].value() == pytest.approx(
        1.0, abs=solution_tolerance(1)
    )


def test_pose3_equality() -> None:
    q_target_axis = np.array([1.0, -2.0, 0.5])
    q_target = Rotation.from_rotvec(
        2.9 * q_target_axis / np.linalg.norm(q_target_axis)
    ).as_quat(scalar_first=True)
    target = Pose3(np.array([1.0, -0.5, 2.0]), Rotation3(*q_target))

    problem = Problem()
    pose = problem.pose3_decision_variable()
    problem.subject_to(pose == target)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert pose.translation().value().ravel() == pytest.approx(
        np.array([1.0, -0.5, 2.0]), abs=solution_tolerance(1)
    )
    assert abs(pose.rotation().value() @ q_target) == pytest.approx(
        1.0, abs=solution_tolerance(1)
    )


def test_line2_equality_from_the_opposite_direction() -> None:
    # The target's direction is opposite the initial direction, the x-axis
    point = np.array([1.0, 2.0])
    direction = np.array([-1.0, 0.2])
    target = Line2(point, direction)

    problem = Problem()
    line = problem.line2_decision_variable()
    problem.subject_to(line == target)

    assert problem.equality_constraint_type() == ExpressionType.NONLINEAR
    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    d = direction / np.linalg.norm(direction)
    assert abs(line.direction().value().ravel() @ d) == pytest.approx(
        1.0, abs=solution_tolerance(1)
    )
    assert line.closest_point_to_origin().value().ravel() == pytest.approx(
        target.closest_point_to_origin().value().ravel(), abs=solution_tolerance(1)
    )


def test_line3_equality() -> None:
    point = np.array([1.0, -0.5, 2.0])
    direction = np.array([-1.0, 0.5, -0.3])
    target = Line3(point, direction)

    problem = Problem()
    line = problem.line3_decision_variable()
    problem.subject_to(line == target)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    d = direction / np.linalg.norm(direction)
    assert abs(line.direction().value().ravel() @ d) == pytest.approx(
        1.0, abs=solution_tolerance(1)
    )
    assert line.closest_point_to_origin().value().ravel() == pytest.approx(
        target.closest_point_to_origin().value().ravel(), abs=solution_tolerance(1)
    )


A = np.array([[2.0, -1.0, 0.5], [-1.0, 3.0, 0.25], [0.5, 0.25, 1.0]])


def test_unit_vector_equality_constant_direction() -> None:
    # The direction is nearly opposite the initial value e₁
    d = np.array([-1.0, 0.2, -0.1])

    problem = Problem()
    n = problem.unit_vector_decision_variable(3)
    problem.minimize(n.T @ A @ n)
    problem.subject_to(n == d)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert n.value() == pytest.approx(d / np.linalg.norm(d), abs=solution_tolerance(1))


def test_unit_vector_equality_with_matrix() -> None:
    # A unit vector equals only another unit vector or a constant direction
    problem = Problem()
    n = problem.unit_vector_decision_variable(3)
    x = problem.real_decision_variable(3)
    for compare in [lambda: n == x, lambda: x == n, lambda: n == 0]:
        with pytest.raises(TypeError):
            compare()

    # Directions that need a conversion to a vector still work
    problem.subject_to(n == np.array([0, 0, 1]))

    # Inequalities are componentwise bounds
    problem.subject_to(n >= x)
    problem.subject_to(x <= n)


def test_unit_vector_numpy_operands() -> None:
    problem = Problem()
    n = problem.unit_vector_decision_variable(3)

    # Arrays and scalars of other real dtypes convert. The bindings' stubs only
    # accept float64 arrays and Python scalars.
    e_int: Any = np.array([0, 0, 1])
    M_int: Any = np.eye(3, dtype=np.int64)
    two_int: Any = np.int64(2)
    two_float32: Any = np.float32(2.0)
    n.set_value(e_int.astype(np.float32))
    assert n.value() == pytest.approx([0.0, 0.0, 1.0])
    assert n.dot(e_int).value() == pytest.approx(1.0)
    for result in [
        M_int @ n,
        n.T @ M_int,
        e_int.reshape(3, 1) + n,
        n - e_int.reshape(3, 1),
        two_int * n,
        n / two_float32,
    ]:
        assert isinstance(result, RealMatrix)
    problem.subject_to(n == e_int)
    problem.subject_to(e_int == n)
    problem.subject_to(n <= np.float64(1.0))

    # NumPy ufuncs call the operators and autodiff functions. The ufuncs' stubs
    # don't accept Sleipnir types.
    n_any: Any = n
    assert isinstance(np.add(e_int.reshape(3, 1), n_any), RealMatrix)
    assert isinstance(np.exp(n_any), RealMatrix)
    problem.subject_to(np.less_equal(n_any, 1))

    def call(op: Callable[[Any, Any], object], lhs: object, rhs: object) -> object:
        """
        Applies the operator and checks that it doesn't warn, since NumPy warns
        when it drops an imaginary part.
        """
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                return op(lhs, rhs)
            finally:
                assert not caught

    # Complex numbers raise instead of dropping their imaginary part
    ops: list[Callable[[Any, Any], object]] = [
        operator.mul,
        operator.truediv,
        operator.add,
        operator.sub,
        operator.lt,
        operator.eq,
    ]
    for a in [2 + 1j, np.complex128(2 + 1j), np.complex64(2 + 1j), np.array(2 + 1j)]:
        for op in ops:
            with pytest.raises(TypeError):
                call(op, n, a)
            if op is not operator.eq:
                with pytest.raises(TypeError):
                    call(op, a, n)
    for op in [operator.add, operator.eq]:
        with pytest.raises(TypeError):
            call(op, n, 1j * np.ones((3, 1)))


def test_unit_vector_equality_two_decision_variables() -> None:
    problem = Problem()
    a = problem.unit_vector_decision_variable(3)
    b = problem.unit_vector_decision_variable(3)
    a.set_value(np.array([1.0, 0.3, 0.0]))
    b.set_value(np.array([0.2, 1.0, 0.4]))
    problem.minimize(a.T @ A @ a + b.T @ A @ b)
    problem.subject_to(a == b)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    eigenvalues = np.linalg.eigvalsh(A)
    a_value = a.value()
    b_value = b.value()
    assert a_value @ b_value == pytest.approx(1.0, abs=solution_tolerance(1))
    assert a_value @ A @ a_value == pytest.approx(
        eigenvalues[0], abs=solution_tolerance(1)
    )


def test_heading_tolerance_wrapping_past_pi() -> None:
    # The allowed headings are 3 ± 0.3 rad, which wraps past π. The cost pulls
    # the heading toward −2.5 rad, past the upper end at 3.3 rad.
    problem = Problem()
    z = problem.rotation2_decision_variable()
    z.set_value(3.0)
    problem.minimize(-(z.cos() * math.cos(-2.5) + z.sin() * math.sin(-2.5)))
    error = z.relative_to(Rotation2(3.0)).angle()
    problem.subject_to(bounds(-0.3, error, 0.3))

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # The active bound's multiplier is |sin(3.3 + 2.5)| ≈ 0.46, so the
    # interior-point slack at convergence is about tolerance/0.46
    assert z.value() == pytest.approx(3.3 - 2 * math.pi, abs=solution_tolerance(5))


def test_rotation3_and_unit_vector_tolerances() -> None:
    # The cost pulls the rotation toward 2 rad about an axis, and the constraint
    # keeps it within 0.4 rad of the identity
    q_target_axis = np.array([1.0, 1.0, 0.0])
    q_target = Rotation.from_rotvec(2.0 * q_target_axis / np.linalg.norm(q_target_axis))
    target = Rotation3(*q_target.as_quat(scalar_first=True))

    problem = Problem()
    q = problem.rotation3_decision_variable()
    n = problem.unit_vector_decision_variable(3)

    q_dot = (
        q.w() * target.w()
        + q.x() * target.x()
        + q.y() * target.y()
        + q.z() * target.z()
    )
    problem.minimize(-q_dot * q_dot - n[2])
    error = q.relative_to(Rotation3(1.0, 0.0, 0.0, 0.0)).to_vector()
    problem.subject_to(error.squared_norm() <= 0.4 * 0.4)

    # The cost pulls the vector toward e₃, and the constraint keeps it within
    # 0.3 rad of e₁
    problem.subject_to(n.dot(RealMatrix([[1.0], [0.0], [0.0]])) >= math.cos(0.3))

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert 2 * math.acos(abs(q.value()[0])) == pytest.approx(
        0.4, abs=solution_tolerance(1)
    )
    assert n.value(0) == pytest.approx(math.cos(0.3), abs=solution_tolerance(1))
