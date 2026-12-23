import numpy as np
from quadrotor_util import (
    QuadrotorState,
    hover_thrust,
    quadrotor_distance,
    quadrotor_dynamics,
    simulate_quadrotor,
)
from scipy.spatial.transform import Rotation
from sleipnir.autodiff import ExpressionType, Pose3, Real, Twist3
from sleipnir.optimization import OCP, ExitStatus, Problem
from tolerance import solution_tolerance


def test_quadrotor_ocp() -> None:
    N = 80
    dt = 0.025  # s
    u_max = 3.0  # N

    at_rest = Twist3(np.zeros((3, 1)), np.zeros((3, 1)))

    # Recover from being nearly upside down and move to a new position and
    # heading
    p_initial = np.array([[0.0], [0.0], [0.0]])
    q_initial = Rotation.from_rotvec([2.5, 0.0, 0.0])
    p_final = np.array([[1.0], [1.0], [1.0]])
    q_final = Rotation.from_rotvec([0.0, 0.0, 1.5])

    def make_state(problem: Problem) -> QuadrotorState:
        return (
            problem.pose3_decision_variable(),
            Twist3(
                problem.real_decision_variable(3), problem.real_decision_variable(3)
            ),
        )

    problem = OCP(make_state, 4, dt, N, quadrotor_dynamics)

    X = problem.X()
    U = problem.U()

    # Interpolate between the initial and final poses
    q_delta = (q_initial.inv() * q_final).as_rotvec()
    for k in range(N + 1):
        pose = X[k][0]
        t = k / N
        pose.translation().set_value(p_initial + t * (p_final - p_initial))
        q = q_initial * Rotation.from_rotvec(t * q_delta)
        pose.rotation().set_value(*q.as_quat(scalar_first=True))
    U.set_value(np.full((4, N + 1), hover_thrust))

    x_initial = (Pose3(p_initial, q_initial.as_quat(scalar_first=True)), at_rest)
    x_final = (Pose3(p_final, q_final.as_quat(scalar_first=True)), at_rest)
    problem.constrain_initial_state(x_initial)
    problem.constrain_final_state(x_final)

    problem.set_lower_input_bound(0.0)
    problem.set_upper_input_bound(u_max)

    # Minimize thrust effort relative to hovering
    cost = Real(0.0)
    for k in range(N + 1):
        for row in range(4):
            cost += (U[row, k] - hover_thrust) ** 2
    problem.minimize(cost)

    assert problem.cost_function_type() == ExpressionType.QUADRATIC
    assert problem.equality_constraint_type() == ExpressionType.NONLINEAR
    assert problem.inequality_constraint_type() == ExpressionType.LINEAR

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # Verify initial and final states
    assert quadrotor_distance(X[0], x_initial) <= solution_tolerance(1)
    assert quadrotor_distance(X[N], x_final) <= solution_tolerance(1)

    # Verify solution
    for k in range(N):
        # Input constraints
        u = U[:, k : k + 1].value()
        assert np.all(u >= 0.0)
        assert np.all(u <= u_max)

        # Dynamics constraints
        assert quadrotor_distance(X[k + 1], simulate_quadrotor(X[k], u, dt, 10)) <= 1e-4
