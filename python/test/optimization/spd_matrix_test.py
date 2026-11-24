import operator
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from sleipnir import autodiff
from sleipnir.autodiff import ExpressionType, RealMatrix, SPDMatrix
from sleipnir.optimization import Problem


def test_spd_matrix_equality_constrains_lower_triangle() -> None:
    problem = Problem()
    P = problem.spd_decision_variable(3)
    Q = problem.spd_decision_variable(3)
    A = problem.real_decision_variable(3, 3)
    G = A.T @ A
    S = np.eye(3)

    assert isinstance(P, SPDMatrix)
    assert isinstance(P + Q, SPDMatrix)
    assert isinstance(P - Q, RealMatrix)

    # One equation per lower-triangle element, whichever side P is on
    for constraint in [
        P == G,
        G == P,
        P == S,
        S == P,
        P == Q,
        P == G.symmetric_view(),
        G.symmetric_view() == P,
        G.symmetric_view() == 0,
        0 == G.symmetric_view(),
        G == G.symmetric_view(),
    ]:
        problem.subject_to(constraint)
    assert problem.equality_constraint_type() != ExpressionType.NONE


def test_spd_matrix_rejects_ambiguous_comparisons() -> None:
    problem = Problem()
    P = problem.spd_decision_variable(2)
    G = problem.real_decision_variable(2, 2)

    # Inequalities are ambiguous between elementwise bounds and the
    # semidefinite ordering
    for compare in [
        lambda: P <= G,  # type: ignore[operator]
        lambda: G <= P,  # type: ignore[operator]
        lambda: P >= np.eye(2),  # type: ignore[operator]
        lambda: np.eye(2) <= P,  # type: ignore[operator]
        lambda: P >= 0,  # type: ignore[operator]
        lambda: 0 <= P,  # type: ignore[operator]
        lambda: G[0, 0] <= P,  # type: ignore[operator]
    ]:
        with pytest.raises(TypeError):
            compare()

    # An SPD matrix can't equal a scalar
    for compare_scalar in [lambda: P == 0, lambda: 0 == P, lambda: P == G[0, 0]]:
        with pytest.raises(TypeError):
            compare_scalar()

    # Operands that need a conversion to a matrix still work
    problem.subject_to(P == np.eye(2, dtype=int))

    # Element constraints are fine
    problem.subject_to(P[0, 0] <= 3)
    problem.subject_to(P[1, 0] == 0)


def test_spd_matrix_elements() -> None:
    problem = Problem()
    P = problem.spd_decision_variable(2)
    assert P.shape == (2, 2)
    assert (P.value() == np.eye(2)).all()

    P.set_value(np.array([[2.0, 1.0], [1.0, 3.0]]))
    assert P.value(0, 1) == P.value(1, 0) == 1.0
    assert P[-1, -1].value() == 3.0
    assert P.T.value(0, 1) == 1.0
    assert P.trace().value() == 5.0

    # Constant
    C = SPDMatrix(np.array([[2.0, 1.0], [1.0, 3.0]]))
    assert ((np.eye(2) @ C).value() == C.value()).all()

    # The conversion to RealMatrix is explicit
    assert (RealMatrix(C).value() == C.value()).all()
    assert (autodiff.solve(RealMatrix(C), np.eye(2)).value() @ C.value()).round(
        12
    ).tolist() == np.eye(2).tolist()


def test_spd_matrix_numpy_operands() -> None:
    problem = Problem()
    P = problem.spd_decision_variable(2)
    G = problem.real_decision_variable(2, 2)
    S = G.symmetric_view()

    # Arrays and scalars of other real dtypes convert. The bindings' stubs only
    # accept float64 arrays and Python scalars.
    I_int: Any = np.eye(2, dtype=np.int64)
    I_float32: Any = np.eye(2, dtype=np.float32)
    two_int: Any = np.int64(2)
    two_float32: Any = np.float32(2.0)
    assert (SPDMatrix(I_int).value() == np.eye(2)).all()
    P.set_value(2 * I_float32)
    assert (P.value() == 2 * np.eye(2)).all()
    for result in [
        P + I_int,
        I_int + P,
        I_int - P,
        P @ I_float32,
        I_float32 @ P,
        np.float64(2.0) * P,
        two_int * P,
        P / two_float32,
    ]:
        assert isinstance(result, RealMatrix)
    problem.subject_to(S == I_int)
    problem.subject_to(I_int == S)
    problem.subject_to(S == np.float64(0.0))

    # NumPy ufuncs call the operators. The ufuncs' stubs don't accept
    # Sleipnir types.
    P_any: Any = P
    S_any: Any = S
    assert isinstance(np.add(I_int, P_any), RealMatrix)
    assert isinstance(np.negative(P_any), RealMatrix)
    problem.subject_to(np.equal(I_int, S_any))

    # Ufuncs without an operator or autodiff function that takes the operand
    # raise
    with pytest.raises(TypeError):
        np.exp(P_any)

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
    ]
    for a in [2 + 1j, np.complex128(2 + 1j), np.complex64(2 + 1j), np.array(2 + 1j)]:
        for op in ops:
            with pytest.raises(TypeError):
                call(op, P, a)
            with pytest.raises(TypeError):
                call(op, a, P)

        # Python falls back to identity comparison for Python complex numbers,
        # and np.equal() raises for NumPy ones
        if isinstance(a, complex) and not isinstance(a, np.generic):
            assert call(operator.eq, S, a) is False
        else:
            with pytest.raises(TypeError):
                call(operator.eq, S, a)
            with pytest.raises(TypeError):
                call(operator.eq, a, S)
    for op in [operator.add, operator.eq]:
        with pytest.raises(TypeError):
            call(op, P, 1j * np.eye(2))
