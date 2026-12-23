from collections.abc import Callable

import numpy as np
import pytest
from sleipnir.autodiff import Real, RealMatrix, Rotation3
from sleipnir.optimization import (
    OCP,
    DynamicsType,
    ExitStatus,
    Problem,
    TimestepMethod,
    TranscriptionMethod,
)
from tolerance import solution_tolerance

N = 10
dt = 0.1


def ode(x: Rotation3, u: RealMatrix) -> RealMatrix:
    return u


def discrete(x: Rotation3, u: RealMatrix) -> Rotation3:
    return x * Rotation3(u * dt)


@pytest.mark.parametrize(
    "dynamics, dynamics_type",
    [(ode, DynamicsType.EXPLICIT_ODE), (discrete, DynamicsType.DISCRETE)],
)
@pytest.mark.parametrize(
    "transcription_method",
    [TranscriptionMethod.DIRECT_TRANSCRIPTION, TranscriptionMethod.SINGLE_SHOOTING],
)
def test_rotation3_ocp(
    dynamics: Callable[[Rotation3, RealMatrix], RealMatrix | Rotation3],
    dynamics_type: DynamicsType,
    transcription_method: TranscriptionMethod,
) -> None:
    # Rotate from the identity to a target in N steps with the least angular
    # velocity effort, which is a constant angular velocity
    rvec = np.array([[0.5], [2.0], [-1.0]])

    problem = OCP(
        lambda problem: problem.rotation3_decision_variable(),
        3,
        dt,
        N,
        dynamics,
        dynamics_type,
        TimestepMethod.FIXED,
        transcription_method,
    )
    problem.constrain_initial_state(Rotation3(1.0, 0.0, 0.0, 0.0))
    problem.constrain_final_state(Rotation3(rvec))

    J = Real(0.0)

    def add_cost(x: Rotation3, u: RealMatrix) -> None:
        nonlocal J
        J += u.squared_norm()

    problem.for_each_step(add_cost)
    problem.minimize(J)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert len(problem.X()) == N + 1
    for k in range(N):
        assert problem.U()[:, k : k + 1].value() == pytest.approx(
            rvec / (N * dt), abs=solution_tolerance(10)
        )


def test_ocp_errors() -> None:
    def make_state(problem: Problem) -> Rotation3:
        return problem.rotation3_decision_variable()

    # Direct collocation needs a vector state
    with pytest.raises(TypeError, match=r"Expected a .*RealMatrix, got a .*Rotation3"):
        OCP(
            make_state,
            3,
            dt,
            N,
            ode,
            transcription_method=TranscriptionMethod.DIRECT_COLLOCATION,
        )

    # Derivative doesn't match the state
    with pytest.raises(TypeError, match=r"Expected a .*RealMatrix, got a tuple"):
        OCP(make_state, 3, dt, N, lambda x, u: (u, u))

    # Exceptions in the callback propagate
    def fail(problem: Problem) -> Rotation3:
        raise RuntimeError("make_state failed")

    with pytest.raises(RuntimeError, match="make_state failed"):
        OCP(fail, 3, dt, N, ode)
