import numpy as np
import pytest
from differential_drive_util import (
    differential_drive_dynamics_double,
    differential_drive_dynamics_variable,
)
from rk4 import rk4
from sleipnir.autodiff import ExpressionType
from sleipnir.optimization import (
    OCP,
    DynamicsType,
    ExitStatus,
    TimestepMethod,
    TranscriptionMethod,
)
from tolerance import solution_tolerance


def test_differential_drive_ocp() -> None:
    N = 50

    min_timestep = 0.05  # s
    x_initial = np.zeros((5, 1))
    x_final = np.array([[1.0], [1.0], [0.0], [0.0], [0.0]])
    u_min = np.array([[-12.0], [-12.0]])
    u_max = np.array([[12.0], [12.0]])

    problem = OCP(
        5,
        2,
        min_timestep,
        N,
        differential_drive_dynamics_variable,
        DynamicsType.EXPLICIT_ODE,
        TimestepMethod.VARIABLE_SINGLE,
        TranscriptionMethod.DIRECT_TRANSCRIPTION,
    )

    # Seed the min time formulation with lerp between waypoints
    for i in range(N + 1):
        problem.X()[i][0].set_value(i / (N + 1))
        problem.X()[i][1].set_value(i / (N + 1))

    problem.constrain_initial_state(x_initial)
    problem.constrain_final_state(x_final)

    problem.set_lower_input_bound(u_min)
    problem.set_upper_input_bound(u_max)

    problem.set_min_timestep(min_timestep)
    problem.set_max_timestep(3.0)

    # Set up cost
    problem.minimize(problem.dt() @ np.ones((N + 1, 1)))

    assert problem.cost_function_type() == ExpressionType.LINEAR
    assert problem.equality_constraint_type() == ExpressionType.NONLINEAR
    assert problem.inequality_constraint_type() == ExpressionType.LINEAR

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    X = problem.X()
    U = problem.U()

    # Verify initial state
    assert X[0].value(0) == pytest.approx(x_initial[0, 0], abs=solution_tolerance(1))
    assert X[0].value(1) == pytest.approx(x_initial[1, 0], abs=solution_tolerance(1))
    assert X[0].value(2) == pytest.approx(x_initial[2, 0], abs=solution_tolerance(1))
    assert X[0].value(3) == pytest.approx(x_initial[3, 0], abs=solution_tolerance(1))
    assert X[0].value(4) == pytest.approx(x_initial[4, 0], abs=solution_tolerance(1))

    # Verify solution
    for k in range(N):
        # Input constraints
        assert U.value(0, k) >= -u_max[0, 0]
        assert U.value(0, k) <= u_max[0, 0]
        assert U.value(1, k) >= -u_max[1, 0]
        assert U.value(1, k) <= u_max[1, 0]

        # Dynamics constraints
        expected_x_k1 = rk4(
            differential_drive_dynamics_double,
            X[k].value(),
            U[:, k : k + 1].value(),
            problem.dt().value(0, k),
        )
        actual_x_k1 = X[k + 1].value()
        for row in range(actual_x_k1.shape[0]):
            assert actual_x_k1[row, 0] == pytest.approx(
                expected_x_k1[row, 0], abs=solution_tolerance(1)
            )

    # Verify final state
    assert X[N].value(0) == pytest.approx(x_final[0, 0], abs=solution_tolerance(1))
    assert X[N].value(1) == pytest.approx(x_final[1, 0], abs=solution_tolerance(1))
    assert X[N].value(2) == pytest.approx(x_final[2, 0], abs=solution_tolerance(1))
    assert X[N].value(3) == pytest.approx(x_final[3, 0], abs=solution_tolerance(1))
    assert X[N].value(4) == pytest.approx(x_final[4, 0], abs=solution_tolerance(1))

    # Log states for offline viewing
    with open("Differential drive states.csv", "w") as f:
        f.write(
            "Time (s),X position (m),Y position (m),Heading (rad),Left velocity (m/s),Right velocity (m/s)\n"
        )

        time = 0.0
        for k in range(N + 1):
            f.write(
                f"{time},{X[k].value(0)},{X[k].value(1)},{X[k].value(2)},{X[k].value(3)},{X[k].value(4)}\n"
            )

            time += problem.dt().value(0, k)

    # Log inputs for offline viewing
    with open("Differential drive inputs.csv", "w") as f:
        f.write("Time (s),Left voltage (V),Right voltage (V)\n")

        time = 0.0
        for k in range(N + 1):
            if k < N:
                f.write(f"{time},{U.value(0, k)},{U.value(1, k)}\n")
            else:
                f.write(f"{time},0.0,0.0\n")

            time += problem.dt().value(0, k)
