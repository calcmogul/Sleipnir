import math
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest
from cart_pole_util import (
    cart_pole_dynamics_double,
    cart_pole_dynamics_variable,
)
from sleipnir.autodiff import ExpressionType, Jacobian, RealMatrix, RealSubmatrix
from sleipnir.optimization import (
    OCP,
    DynamicsType,
    ExitStatus,
    TimestepMethod,
    TranscriptionMethod,
    bounds,
)
from tolerance import SolutionType, solution_tolerance


def lerp(a: float, b: float, t: float) -> float:
    return a + t * (b - a)


def radau_iia_step(
    f: Callable[[RealMatrix | RealSubmatrix, RealMatrix | RealSubmatrix], RealMatrix],
    x: npt.NDArray[np.float64],
    u: npt.NDArray[np.float64],
    h: float,
) -> npt.NDArray[np.float64]:
    """
    Returns the state after one step of the three-stage Radau IIA method.

    Args:
        f: The dynamics dx/dt = f(x, u).
        x: The initial state.
        u: The input held constant over the step.
        h: The step duration.
    """
    s6 = math.sqrt(6.0)

    # Butcher tableau coefficients
    A = np.array(
        [
            [
                (88.0 - 7.0 * s6) / 360.0,
                (296.0 - 169.0 * s6) / 1800.0,
                (-2.0 + 3.0 * s6) / 225.0,
            ],
            [
                (296.0 + 169.0 * s6) / 1800.0,
                (88.0 + 7.0 * s6) / 360.0,
                (-2.0 - 3.0 * s6) / 225.0,
            ],
            [(16.0 - s6) / 36.0, (16.0 + s6) / 36.0, 1.0 / 9.0],
        ]
    )
    n = x.shape[0]

    # Solve the stage equations Yᵢ = x + h Σⱼ aᵢⱼ f(Yⱼ) with Newton's method
    Y = RealMatrix(3 * n)
    Y.set_value(np.tile(x, (3, 1)))

    r = RealMatrix(3 * n)
    for i in range(3):
        r_i = Y[n * i : n * (i + 1), :] - x
        for j in range(3):
            r_i -= h * A[i, j] * f(Y[n * j : n * (j + 1), :], RealMatrix(u))
        r[n * i : n * (i + 1), :] = r_i

    J = Jacobian(r, Y)

    for _ in range(50):
        r_value = r.value()
        if np.max(np.abs(r_value)) < 100.0 * np.finfo(np.float64).eps:
            break

        Y.set_value(Y.value() - np.linalg.solve(J.value().todense(), r_value))

    return Y[2 * n : 3 * n, :].value()


def cart_pole_test(test_name: str, transcription_method: TranscriptionMethod) -> None:
    TOTAL_TIME = 5  # s
    dt = 0.05  # s
    N = int(TOTAL_TIME / dt)

    u_max = 20.0  # N
    d_max = 2.0  # m

    x_initial = np.zeros((4, 1))
    x_final = np.array([[1.0], [math.pi], [0.0], [0.0]])

    problem = OCP(
        4,
        1,
        dt,
        N,
        cart_pole_dynamics_variable,
        DynamicsType.EXPLICIT_ODE,
        TimestepMethod.VARIABLE_SINGLE,
        transcription_method,
    )

    # x = [q, q̇]ᵀ = [x, θ, ẋ, θ̇]ᵀ
    X = problem.X()

    # Initial guess
    for k in range(N + 1):
        X[0, k].set_value(lerp(x_initial[0, 0], x_final[0, 0], k / N))
        X[1, k].set_value(lerp(x_initial[1, 0], x_final[1, 0], k / N))

    # Initial conditions
    problem.constrain_initial_state(x_initial)

    # Final conditions
    problem.constrain_final_state(x_final)

    # Cart position constraints
    def each(x: RealMatrix, u: RealMatrix) -> None:
        problem.subject_to(bounds(0.0, x[0], d_max))

    problem.for_each_step(each)

    # Input constraints
    problem.set_lower_input_bound(-u_max)
    problem.set_upper_input_bound(u_max)

    # u = f_x
    U = problem.U()

    # Minimize sum squared inputs
    problem.minimize(sum(U[:, k : k + 1].T @ U[:, k : k + 1] for k in range(N)))

    assert problem.cost_function_type() == ExpressionType.QUADRATIC
    assert problem.equality_constraint_type() == ExpressionType.NONLINEAR
    assert problem.inequality_constraint_type() == ExpressionType.LINEAR

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # Verify initial state
    assert X.value(0, 0) == pytest.approx(x_initial[0, 0], abs=solution_tolerance(1))
    assert X.value(1, 0) == pytest.approx(x_initial[1, 0], abs=solution_tolerance(1))
    assert X.value(2, 0) == pytest.approx(x_initial[2, 0], abs=solution_tolerance(1))
    assert X.value(3, 0) == pytest.approx(x_initial[3, 0], abs=solution_tolerance(1))

    # Verify solution
    for k in range(N):
        # Cart position constraints
        assert X.value(0, k) >= -solution_tolerance(1)
        assert X.value(0, k) <= d_max + solution_tolerance(1)

        # Input constraints
        assert U.value(0, k) >= -u_max - solution_tolerance(1)
        assert U.value(0, k) <= u_max + solution_tolerance(1)

        f = cart_pole_dynamics_double
        h = problem.dt().value(0, k)
        x_begin = X[:, k : k + 1].value()
        x_end = X[:, k + 1 : k + 2].value()

        if transcription_method == TranscriptionMethod.RADAU_COLLOCATION:
            # Dynamics constraints
            #
            # Radau collocation's state at the end of a step equals one step of
            # the three-stage Radau IIA method with the step's input held
            # constant.
            expected_x_end = radau_iia_step(
                cart_pole_dynamics_variable, x_begin, U[:, k : k + 1].value(), h
            )
            for row in range(x_end.shape[0]):
                assert x_end[row, 0] == pytest.approx(
                    expected_x_end[row, 0], abs=solution_tolerance(1)
                )
            continue

        # Dynamics constraints
        #
        # Direct collocation constrains the system dynamics at the midpoint of a
        # cubic Hermite spline through each pair of adjacent states.
        u_begin = U[:, k : k + 1].value()
        u_end = U[:, k + 1 : k + 2].value()

        xdot_begin = f(x_begin, u_begin)
        xdot_end = f(x_end, u_end)
        xdot_c = -3.0 / (2.0 * h) * (x_begin - x_end) - 0.25 * (xdot_begin + xdot_end)

        x_c = 0.5 * (x_begin + x_end) + h / 8.0 * (xdot_begin - xdot_end)
        u_c = 0.5 * (u_begin + u_end)

        expected_xdot_c = f(x_c, u_c)
        for row in range(xdot_c.shape[0]):
            assert xdot_c[row, 0] == pytest.approx(
                expected_xdot_c[row, 0], abs=solution_tolerance(1)
            )

    # Verify final state
    assert X.value(0, N) == pytest.approx(
        x_final[0, 0], abs=solution_tolerance(1, SolutionType.DEGENERATE)
    )
    assert X.value(1, N) == pytest.approx(x_final[1, 0], abs=solution_tolerance(1))
    assert X.value(2, N) == pytest.approx(x_final[2, 0], abs=solution_tolerance(1))
    assert X.value(3, N) == pytest.approx(x_final[3, 0], abs=solution_tolerance(1))

    # Log states for offline viewing
    with open(f"{test_name} states.csv", "w") as f:
        f.write(
            "Time (s),Cart position (m),Pole angle (rad),Cart velocity (m/s),Pole angular velocity (rad/s)\n"
        )

        time = 0.0
        for k in range(N + 1):
            f.write(
                f"{time},{X.value(0, k)},{X.value(1, k)},{X.value(2, k)},{X.value(3, k)}\n"
            )

            time += problem.dt().value(0, k)

    # Log inputs for offline viewing
    with open(f"{test_name} inputs.csv", "w") as f:
        f.write("Time (s),Cart force (N)\n")

        time = 0.0
        for k in range(N + 1):
            f.write(f"{time},{U.value(0, k)}\n")

            time += problem.dt().value(0, k)


def test_cart_pole_ocp_direct_collocation() -> None:
    cart_pole_test(
        "Cart-pole Direct Collocation", TranscriptionMethod.DIRECT_COLLOCATION
    )


def test_cart_pole_ocp_radau_collocation() -> None:
    cart_pole_test("Cart-pole Radau Collocation", TranscriptionMethod.RADAU_COLLOCATION)
