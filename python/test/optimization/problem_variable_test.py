import sys

import numpy as np
import pytest
from sleipnir import autodiff
from sleipnir.autodiff import ExpressionType
from sleipnir.optimization import ExitStatus, IterationInfo, Problem
from tolerance import solution_tolerance

# Machine epsilon for the binding's scalar type (double)
ε = sys.float_info.epsilon


def test_scalar_init_assign() -> None:
    problem = Problem()

    # Scalar zero init
    x = problem.real_decision_variable()
    assert x.value() == 0.0

    # Scalar assignment
    x.set_value(1.0)
    assert x.value() == 1.0
    x.set_value(2.0)
    assert x.value() == 2.0


def test_complex_init_assign() -> None:
    problem = Problem()

    # Complex zero init
    x = problem.complex_decision_variable()
    assert x.value() == 0j

    # Complex assignment
    x.set_value(1 + 2j)
    assert x.value() == 1 + 2j
    x.set_value(3 - 4j)
    assert x.value() == 3 - 4j


def test_vector_init_assign() -> None:
    problem = Problem()

    # Vector zero init
    y = problem.real_decision_variable(2)
    assert y.value(0) == 0.0
    assert y.value(1) == 0.0

    # Vector assignment
    y[0].set_value(1.0)
    y[1].set_value(2.0)
    assert y.value(0) == 1.0
    assert y.value(1) == 2.0
    y[0].set_value(3.0)
    y[1].set_value(4.0)
    assert y.value(0) == 3.0
    assert y.value(1) == 4.0


def test_complex_vector_init_assign() -> None:
    problem = Problem()

    # Vector zero init
    y = problem.complex_decision_variable(2)
    assert y.value(0) == 0j
    assert y.value(1) == 0j

    # Vector assignment
    y[0].set_value(1 - 1j)
    y[1].set_value(2 + 1j)
    assert y.value(0) == 1 - 1j
    assert y.value(1) == 2 + 1j
    y[0].set_value(3 + 0j)
    y[1].set_value(4j)
    assert y.value(0) == 3 + 0j
    assert y.value(1) == 4j


def test_matrix_init_assign() -> None:
    problem = Problem()

    # RealMatrix zero init
    z = problem.real_decision_variable(3, 2)
    assert z.value(0, 0) == 0.0
    assert z.value(0, 1) == 0.0
    assert z.value(1, 0) == 0.0
    assert z.value(1, 1) == 0.0
    assert z.value(2, 0) == 0.0
    assert z.value(2, 1) == 0.0

    # RealMatrix assignment; element comparison
    z.set_value(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
    assert z.value(0, 0) == 1.0
    assert z.value(0, 1) == 2.0
    assert z.value(1, 0) == 3.0
    assert z.value(1, 1) == 4.0
    assert z.value(2, 0) == 5.0
    assert z.value(2, 1) == 6.0

    # RealMatrix assignment; matrix comparison
    expected = np.array([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])
    z.set_value(expected)
    assert (z.value() == expected).all()

    # Block assignment
    z[:2, :1].set_value(np.array([[1.0], [1.0]]))
    assert (z.value() == np.array([[1.0, 8.0], [1.0, 10.0], [11.0, 12.0]])).all()

    # Segment assignment
    z[:3, :1][:2, :].set_value(np.array([[2.0], [2.0]]))
    assert (z.value() == np.array([[2.0, 8.0], [2.0, 10.0], [11.0, 12.0]])).all()


def test_complex_matrix_init_assign() -> None:
    problem = Problem()

    # ComplexMatrix zero init
    z = problem.complex_decision_variable(3, 2)
    assert z.value(0, 0) == 0j
    assert z.value(0, 1) == 0j
    assert z.value(1, 0) == 0j
    assert z.value(1, 1) == 0j
    assert z.value(2, 0) == 0j
    assert z.value(2, 1) == 0j

    # ComplexMatrix assignment; element comparison
    z.set_value(np.array([[1 - 1j, 2], [3 + 1j, 4j], [5 + 5j, 6 - 6j]]))
    assert z.value(0, 0) == 1 - 1j
    assert z.value(0, 1) == 2 + 0j
    assert z.value(1, 0) == 3 + 1j
    assert z.value(1, 1) == 4j
    assert z.value(2, 0) == 5 + 5j
    assert z.value(2, 1) == 6 - 6j

    # ComplexMatrix assignment; matrix comparison
    expected = np.array([[7, 8 + 1j], [9 - 2j, 10], [11 + 3j, 12]])
    z.set_value(expected)
    assert np.array_equal(z.value(), expected)

    # Block assignment
    z[:2, :1].set_value(np.array([[1 + 1j], [1 + 1j]]))
    assert np.array_equal(
        z.value(), np.array([[1 + 1j, 8 + 1j], [1 + 1j, 10], [11 + 3j, 12]])
    )

    # Segment assignment
    z[:3, :1][:2, :].set_value(np.array([[2 - 2j], [2 - 2j]]))
    assert np.array_equal(
        z.value(), np.array([[2 - 2j, 8 + 1j], [2 - 2j, 10], [11 + 3j, 12]])
    )


def test_parameter_init_assign() -> None:
    problem = Problem()

    p = problem.parameter()
    assert p.type() == ExpressionType.PARAMETER
    assert p.value() == 0.0
    p.set_value(2.0)
    assert p.value() == 2.0

    P = problem.parameter(2, 3)
    assert P.shape == (2, 3)
    for elem in P:
        assert elem.type() == ExpressionType.PARAMETER


def test_complex_parameter_init_assign() -> None:
    problem = Problem()

    p = problem.complex_parameter()
    assert p.type() == ExpressionType.PARAMETER
    assert p.value() == 0j
    p.set_value(2 - 1j)
    assert p.value() == 2 - 1j

    P = problem.complex_parameter(2, 3)
    assert P.shape == (2, 3)
    for elem in P:
        assert elem.type() == ExpressionType.PARAMETER
    P.set_value(np.array([[1, 2, 3], [4, 5, 6 - 6j]]))
    assert P.value(1, 2) == 6 - 6j


def test_parameter_not_folded() -> None:
    problem = Problem()

    # Parameters start at zero and one here, which constants would fold
    p = problem.parameter()
    q = problem.parameter()
    q.set_value(1.0)
    x = problem.real_decision_variable()

    product = p * x
    quotient = x / q

    assert product.type() == ExpressionType.LINEAR
    assert quotient.type() == ExpressionType.LINEAR

    p.set_value(2.0)
    q.set_value(4.0)
    x.set_value(3.0)

    assert product.value() == 6.0
    assert quotient.value() == 0.75


def test_complex_parameter_not_folded() -> None:
    problem = Problem()

    # Parameters start at zero and one here, which constants would fold
    p = problem.complex_parameter()
    q = problem.complex_parameter()
    q.set_value(1 + 0j)
    x = problem.complex_decision_variable()

    product = p * x
    quotient = x / q
    total = p + 3.0 * q
    function = autodiff.sqrt(p) * x

    p.set_value(2j)
    q.set_value(4 + 0j)
    x.set_value(3 + 0j)

    assert product.value() == 6j
    assert quotient.value() == 0.75 + 0j
    assert total.value() == 12 + 2j
    # √(2i) = 1 + i
    assert function.value() == pytest.approx(3 + 3j, rel=4 * ε, abs=0)


def test_parameter_resolve_with_new_values() -> None:
    problem = Problem()

    target = problem.parameter()
    upper_bound = problem.parameter()
    x = problem.real_decision_variable()

    problem.minimize((x - target) * (x - target))
    problem.subject_to(x <= upper_bound)

    assert problem.cost_function_type() == ExpressionType.QUADRATIC
    assert problem.equality_constraint_type() == ExpressionType.NONE
    assert problem.inequality_constraint_type() == ExpressionType.LINEAR

    # Unconstrained minimum is feasible
    target.set_value(1.0)
    upper_bound.set_value(5.0)
    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS
    assert x.value() == pytest.approx(1.0, abs=solution_tolerance(1))

    # Unconstrained minimum is infeasible, so the bound is active
    target.set_value(10.0)
    upper_bound.set_value(3.0)
    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS
    assert x.value() == pytest.approx(3.0, abs=solution_tolerance(1))


def test_complex_parameter_resolve_with_new_values() -> None:
    problem = Problem()

    target = problem.complex_parameter()
    upper_bound = problem.parameter()
    x = problem.complex_decision_variable()

    error = x - target
    problem.minimize(error.real() * error.real() + error.imag() * error.imag())
    problem.subject_to(autodiff.real(x) <= upper_bound)

    assert problem.cost_function_type() == ExpressionType.QUADRATIC
    assert problem.equality_constraint_type() == ExpressionType.NONE
    assert problem.inequality_constraint_type() == ExpressionType.LINEAR

    # Unconstrained minimum is feasible
    target.set_value(1 + 2j)
    upper_bound.set_value(5.0)
    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS
    assert x.value() == pytest.approx(1 + 2j, abs=solution_tolerance(1))

    # Unconstrained minimum is infeasible, so the bound is active
    target.set_value(10 - 1j)
    upper_bound.set_value(3.0)
    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS
    assert x.value() == pytest.approx(3 - 1j, abs=solution_tolerance(1))


def test_parameter_manifold_types() -> None:
    problem = Problem()

    n = problem.unit_vector_parameter(3)
    pose = problem.pose3_parameter()
    similarity = problem.similarity2_parameter()
    P = problem.spd_parameter(2)
    x = problem.real_decision_variable()

    r = x - n[1] - pose.translation().x() - similarity.rotation().sin() - P[1, 0]
    problem.minimize(r * r)

    # The iterate has only x
    def callback(info: IterationInfo) -> None:
        assert info.x.size == 1

    problem.add_callback(callback)

    n.set_value(np.array([0.0, 1.0, 0.0]))
    pose.translation().set_value(np.array([2.0, 0.0, 0.0]))
    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS
    assert x.value() == pytest.approx(3.0, abs=solution_tolerance(1))
