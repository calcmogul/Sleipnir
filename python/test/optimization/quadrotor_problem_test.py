import math

import numpy as np
from quadrotor_util import (
    hover_thrust,
    quadrotor_distance,
    quadrotor_dynamics,
    simulate_quadrotor,
)
from scipy.spatial.transform import Rotation
from sleipnir.autodiff import ExpressionType, Pose3, Real, RealMatrix, Twist3
from sleipnir.optimization import ExitStatus, Problem, bounds, rk4
from tolerance import solution_tolerance


def test_quadrotor_rk4_convergence() -> None:
    # Tumble so the pose's rotation axis changes over time
    x_0 = (
        Pose3(
            np.array([[1.0], [2.0], [3.0]]),
            Rotation.from_rotvec(np.array([1.0, 2.0, 2.0]) / 3.0).as_quat(
                scalar_first=True
            ),
        ),
        Twist3(np.array([[1.0], [-2.0], [0.5]]), np.array([[2.0], [-1.0], [3.0]])),
    )
    u = np.array([[1.3], [1.2], [1.25], [1.2]])
    duration = 1.0

    expected = simulate_quadrotor(x_0, u, duration, 200)

    def error(steps: int) -> float:
        x = x_0
        for _ in range(steps):
            x = rk4(quadrotor_dynamics, x, RealMatrix(u), duration / steps)
        return quadrotor_distance(x, expected)

    # Halving the timestep divides a 4th-order method's error by about 2⁴
    assert math.log2(error(5) / error(10)) > 3.5


def test_quadrotor_problem() -> None:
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

    problem = Problem()

    x = [
        (
            problem.pose3_decision_variable(),
            Twist3(
                problem.real_decision_variable(3), problem.real_decision_variable(3)
            ),
        )
        for _ in range(N + 1)
    ]

    # Interpolate between the initial and final poses
    q_delta = (q_initial.inv() * q_final).as_rotvec()
    for k in range(N + 1):
        pose = x[k][0]
        t = k / N
        pose.translation().set_value(p_initial + t * (p_final - p_initial))
        q = q_initial * Rotation.from_rotvec(t * q_delta)
        pose.rotation().set_value(*q.as_quat(scalar_first=True))
    U = problem.real_decision_variable(4, N)
    U.set_value(np.full((4, N), hover_thrust))

    # Initial and final states
    x_initial = (Pose3(p_initial, q_initial.as_quat(scalar_first=True)), at_rest)
    x_final = (Pose3(p_final, q_final.as_quat(scalar_first=True)), at_rest)
    problem.subject_to(x[0][0] == x_initial[0])
    problem.subject_to(x[0][1] == x_initial[1])
    problem.subject_to(x[N][0] == x_final[0])
    problem.subject_to(x[N][1] == x_final[1])

    # Dynamics
    for k in range(N):
        pose, velocity = rk4(quadrotor_dynamics, x[k], RealMatrix(U[:, k : k + 1]), dt)
        problem.subject_to(x[k + 1][0] == pose)
        problem.subject_to(x[k + 1][1] == velocity)

    # Rotor limits
    problem.subject_to(bounds(0.0, U, u_max))

    # Minimize thrust effort relative to hovering
    cost = Real(0.0)
    for k in range(N):
        for row in range(4):
            cost += (U[row, k] - hover_thrust) ** 2
    problem.minimize(cost)

    assert problem.cost_function_type() == ExpressionType.QUADRATIC
    assert problem.equality_constraint_type() == ExpressionType.NONLINEAR
    assert problem.inequality_constraint_type() == ExpressionType.LINEAR

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # Verify initial and final states
    assert quadrotor_distance(x[0], x_initial) <= solution_tolerance(1)
    assert quadrotor_distance(x[N], x_final) <= solution_tolerance(1)

    # Verify solution
    for k in range(N):
        # Input constraints
        u = U[:, k : k + 1].value()
        assert np.all(u >= 0.0)
        assert np.all(u <= u_max)

        # Dynamics constraints
        assert quadrotor_distance(x[k + 1], simulate_quadrotor(x[k], u, dt, 10)) <= 1e-4
