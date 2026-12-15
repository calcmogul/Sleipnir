import math

import numpy as np
import pytest
from sleipnir.autodiff import Pose3, Real, RealMatrix, Rotation3, block, cos, sin
from sleipnir.optimization import ExitStatus, Problem
from tolerance import solution_tolerance


def pose_entries(matrix: RealMatrix) -> RealMatrix:
    """Returns the entries of a pose's homogeneous matrix above its last row."""
    return RealMatrix(
        [
            [matrix[row, col]]
            for row in range(matrix.rows() - 1)
            for col in range(matrix.cols())
        ]
    )


def finite_difference_sensitivity(
    problem: Problem, outputs: RealMatrix, parameters: RealMatrix, h: float
) -> np.ndarray:
    """
    Returns the outputs' sensitivity to the parameters from central
    differences, re-solving the problem at each perturbed parameter value. The
    problem is re-solved at the original parameter values afterward.
    """
    p = parameters.value()
    S = np.zeros((outputs.rows(), parameters.rows()))
    for j in range(parameters.rows()):
        p_plus = p.copy()
        p_plus[j, 0] += h
        parameters.set_value(p_plus)
        assert problem.solve() == ExitStatus.SUCCESS
        o_plus = outputs.value()

        p_minus = p.copy()
        p_minus[j, 0] -= h
        parameters.set_value(p_minus)
        assert problem.solve() == ExitStatus.SUCCESS
        o_minus = outputs.value()

        S[:, j] = ((o_plus - o_minus) / (2.0 * h))[:, 0]
    parameters.set_value(p)
    assert problem.solve() == ExitStatus.SUCCESS
    return S


def test_unconstrained() -> None:
    problem = Problem()

    x, y = problem.real_decision_variable(2)
    p = problem.real_parameter()
    p.set_value(1.5)

    # x = p and y = 2p
    problem.minimize((x - p) * (x - p) + (y - 2.0 * p) * (y - 2.0 * p))

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    S = problem.sensitivity(RealMatrix([[x], [y], [x - p]]), p)
    assert S is not None
    assert S.shape == (3, 1)
    assert S[0, 0] == pytest.approx(1.0, abs=solution_tolerance(1))
    assert S[1, 0] == pytest.approx(2.0, abs=solution_tolerance(1))
    assert S[2, 0] == pytest.approx(0.0, abs=solution_tolerance(1))


def test_linear_equality_constraint() -> None:
    problem = Problem()

    x, y = problem.real_decision_variable(2)
    p = problem.real_parameter()
    p.set_value(2.0)

    # x = y = p/2
    problem.minimize(x * x + y * y)
    problem.subject_to(x + y == p)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    S = problem.sensitivity(RealMatrix([[x], [y]]), p)
    assert S is not None
    assert S[0, 0] == pytest.approx(0.5, abs=solution_tolerance(1))
    assert S[1, 0] == pytest.approx(0.5, abs=solution_tolerance(1))


def test_nonlinear_equality_constraint() -> None:
    problem = Problem()

    x, y = problem.real_decision_variable(2)
    x.set_value(1.0)
    y.set_value(1.0)
    p = problem.real_parameter()
    p.set_value(4.0)

    # x = y = √p
    problem.minimize(x * x + y * y)
    problem.subject_to(x * y == p)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # d√p/dp = 1/(2√p)
    S = problem.sensitivity(RealMatrix([[x], [y], [x + y]]), p)
    assert S is not None
    assert S[0, 0] == pytest.approx(0.25, abs=solution_tolerance(1))
    assert S[1, 0] == pytest.approx(0.25, abs=solution_tolerance(1))
    assert S[2, 0] == pytest.approx(0.5, abs=solution_tolerance(1))


def test_active_inequality_constraint() -> None:
    problem = Problem()

    x = problem.real_decision_variable()
    p = problem.real_parameter()
    p.set_value(1.0)

    # The bound is active, so x = p
    problem.minimize((x - 2.0) * (x - 2.0))
    problem.subject_to(x <= p)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    S = problem.sensitivity(RealMatrix([[x]]), p)
    assert S is not None
    assert S[0, 0] == pytest.approx(1.0, abs=solution_tolerance(1))


def test_inactive_inequality_constraint() -> None:
    problem = Problem()

    x = problem.real_decision_variable()
    p = problem.real_parameter()
    p.set_value(3.0)

    # The bound is inactive, so x = 2 regardless of p
    problem.minimize((x - 2.0) * (x - 2.0))
    problem.subject_to(x <= p)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    S = problem.sensitivity(RealMatrix([[x]]), p)
    assert S is not None
    assert S[0, 0] == pytest.approx(0.0, abs=solution_tolerance(1))


def test_nonlinear_inequality_constraint() -> None:
    problem = Problem()

    x = problem.real_decision_variable(2)
    p = problem.real_parameter(2)
    p_value = np.array([[2.0], [1.0]])
    p.set_value(p_value)

    # The closest point to p in the unit disk is p/‖p‖ when ‖p‖ > 1
    problem.minimize((x - p).squared_norm())
    problem.subject_to(x.squared_norm() <= 1.0)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # d(p/‖p‖)/dp = (I − uuᵀ)/‖p‖ where u = p/‖p‖
    u = p_value / np.linalg.norm(p_value)
    expected = (np.identity(2) - u @ u.T) / np.linalg.norm(p_value)

    S = problem.sensitivity(x, p)
    assert S is not None
    assert S == pytest.approx(expected, abs=solution_tolerance(1))


def test_least_squares() -> None:
    problem = Problem()

    # Fit the line y = at + b to measurements
    a, b = problem.real_decision_variable(2)
    y = problem.real_parameter(4)
    y.set_value(np.array([[1.0], [3.0], [4.0], [7.0]]))

    A = np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0]])

    J = Real(0.0)
    for i in range(4):
        r = A[i, 0] * a + A[i, 1] * b - y[i, 0]
        J += r * r
    problem.minimize(J)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # The least squares solution is (AᵀA)⁻¹Aᵀy, so its sensitivity to the
    # measurements is (AᵀA)⁻¹Aᵀ. A measurement covariance Σ propagates to the
    # solution as SΣSᵀ.
    expected = np.linalg.inv(A.T @ A) @ A.T

    S = problem.sensitivity(RealMatrix([[a], [b]]), y)
    assert S is not None
    assert S == pytest.approx(expected, abs=solution_tolerance(1))


def test_rotation2() -> None:
    problem = Problem()

    R = problem.rotation2_decision_variable()
    p = problem.real_parameter()
    p.set_value(0.5)

    # R is the rotation by p
    problem.minimize(
        (R.cos() - cos(p)) * (R.cos() - cos(p))
        + (R.sin() - sin(p)) * (R.sin() - sin(p))
    )

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    S = problem.sensitivity(RealMatrix([[R.cos()], [R.sin()]]), p)
    assert S is not None
    assert S[0, 0] == pytest.approx(-math.sin(0.5), abs=solution_tolerance(1))
    assert S[1, 0] == pytest.approx(math.cos(0.5), abs=solution_tolerance(1))


def test_pose2() -> None:
    problem = Problem()

    pose = problem.pose2_decision_variable()

    # Landmarks in the body frame, and noisy measurements of them in the world
    # frame from the pose with translation (1, −0.5) and rotation 0.3 rad
    landmarks = np.array([[1.0, 0.0, -1.0], [0.0, 2.0, 1.0]])
    measurements = problem.real_parameter(6)
    measurements.set_value(np.array([[1.96], [-0.19], [0.39], [1.42], [-0.24], [0.15]]))

    J = Real(0.0)
    for i in range(3):
        measurement = RealMatrix(
            [[measurements[2 * i, 0]], [measurements[2 * i + 1, 0]]]
        )
        J += (pose @ landmarks[:, i : i + 1] - measurement).squared_norm()
    problem.minimize(J)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    outputs = pose_entries(pose.to_matrix())
    S = problem.sensitivity(outputs, measurements)
    assert S is not None

    # Central differences have the solver's error divided by h, plus O(h²)
    # truncation error
    h = 1e-3
    expected = finite_difference_sensitivity(problem, outputs, measurements, h)
    assert S == pytest.approx(expected, abs=solution_tolerance(1) / h + h * h)


def test_pose3() -> None:
    problem = Problem()

    pose = problem.pose3_decision_variable()

    # Landmarks in the body frame, and noisy measurements of them in the world
    # frame
    landmarks = np.array(
        [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]]
    )
    measurements = problem.real_parameter(12)
    measurements.set_value(
        np.array(
            [
                [1.48],
                [0.62],
                [-0.31],
                [0.83],
                [1.29],
                [-0.18],
                [0.71],
                [0.44],
                [0.68],
                [1.39],
                [1.08],
                [0.52],
            ]
        )
    )

    J = Real(0.0)
    for i in range(4):
        measurement = RealMatrix(
            [
                [measurements[3 * i, 0]],
                [measurements[3 * i + 1, 0]],
                [measurements[3 * i + 2, 0]],
            ]
        )
        J += (pose @ landmarks[:, i : i + 1] - measurement).squared_norm()
    problem.minimize(J)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    outputs = pose_entries(pose.to_matrix())
    S = problem.sensitivity(outputs, measurements)
    assert S is not None

    # Central differences have the solver's error divided by h, plus O(h²)
    # truncation error
    h = 1e-3
    tolerance = solution_tolerance(1) / h + h * h
    expected = finite_difference_sensitivity(problem, outputs, measurements, h)
    assert S == pytest.approx(expected, abs=tolerance)

    # The pose's tangent coordinates are its translation, then its rotation
    # vector relative to the solution in its own frame. A measurement covariance
    # Σ propagates to the pose as SΣSᵀ in these coordinates.
    S_pose = problem.sensitivity(pose, measurements)
    assert S_pose is not None
    assert S_pose.shape[0] == 6

    solution = Rotation3(pose.rotation().value())
    tangent_outputs = block(
        [
            [pose.translation()],
            [pose.rotation().relative_to(solution).to_vector()],
        ]
    )
    expected_pose = finite_difference_sensitivity(
        problem, tangent_outputs, measurements, h
    )
    assert S_pose == pytest.approx(expected_pose, abs=tolerance)

    # A pose computed from the solution, like a camera mounted on the body, has
    # the same coordinates relative to its value
    camera_to_body = Pose3(
        np.array([[0.2], [0.0], [0.5]]),
        Rotation3(math.cos(0.15), 0.0, math.sin(0.15), 0.0),
    )
    camera = pose * camera_to_body
    S_camera = problem.sensitivity(camera, measurements)
    assert S_camera is not None
    assert S_camera.shape[0] == 6

    camera_solution = Rotation3(camera.rotation().value())
    camera_outputs = block(
        [
            [camera.translation()],
            [camera.rotation().relative_to(camera_solution).to_vector()],
        ]
    )
    expected_camera = finite_difference_sensitivity(
        problem, camera_outputs, measurements, h
    )
    assert S_camera == pytest.approx(expected_camera, abs=tolerance)


def test_rotation3_parameter() -> None:
    problem = Problem()

    R = problem.rotation3_decision_variable()
    Q = problem.rotation3_parameter()
    axis = np.array([1.0, 2.0, 3.0]) / math.sqrt(14.0)
    Q.set_value(math.cos(0.25), *(math.sin(0.25) * axis))

    # R = Q
    problem.minimize(
        (R.w() - Q.w()) ** 2
        + (R.x() - Q.x()) ** 2
        + (R.y() - Q.y()) ** 2
        + (R.z() - Q.z()) ** 2
    )

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # R follows Q, so R's tangent coordinates move with Q's
    S = problem.sensitivity(R, Q)
    assert S is not None
    assert S == pytest.approx(np.identity(3), abs=solution_tolerance(1))


def test_unit_vector_parameter() -> None:
    problem = Problem()

    u = problem.unit_vector_decision_variable(3)
    v = problem.unit_vector_parameter(3)
    v_value = np.array([[0.0], [0.6], [0.8]])
    v.set_value(v_value)

    # u = v
    problem.minimize(-u.dot(v))

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # u follows v along the sphere, so the sensitivity's columns are v's tangent
    # basis: orthonormal and orthogonal to v
    S = problem.sensitivity(RealMatrix(u), v)
    assert S is not None
    assert S.shape == (3, 2)
    assert S.T @ S == pytest.approx(np.identity(2), abs=solution_tolerance(1))
    assert v_value.T @ S == pytest.approx(np.zeros((1, 2)), abs=solution_tolerance(1))

    # In tangent coordinates, u's tangent basis and v's are both orthonormal, so
    # the sensitivity is orthogonal
    S_local = problem.sensitivity(u, v)
    assert S_local is not None
    assert S_local.shape == (2, 2)
    assert S_local.T @ S_local == pytest.approx(
        np.identity(2), abs=solution_tolerance(1)
    )


def test_output_of_only_parameters() -> None:
    problem = Problem()

    x = problem.real_decision_variable()
    p = problem.real_parameter()
    p.set_value(2.0)

    problem.minimize((x - p) ** 2)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # d(p³)/dp = 3p²
    S = problem.sensitivity(RealMatrix([[p * p * p]]), RealMatrix([[p]]))
    assert S is not None
    assert S[0, 0] == 12.0


def test_line2_parameter() -> None:
    problem = Problem()

    x = problem.line2_decision_variable()
    y = problem.line2_parameter()
    y.set_value(np.array([[0.5], [1.0]]), np.array([[2.0], [1.0]]))

    # x = y
    problem.minimize(
        (RealMatrix(x.direction()) - RealMatrix(y.direction())).squared_norm()
        + (x.closest_point_to_origin() - y.closest_point_to_origin()).squared_norm()
    )

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # x follows y, so x's tangent coordinates move with y's
    S = problem.sensitivity(x, y)
    assert S is not None
    assert S == pytest.approx(np.identity(2), abs=solution_tolerance(1))


def test_line3_parameter() -> None:
    problem = Problem()

    x = problem.line3_decision_variable()
    y = problem.line3_parameter()
    x.set_value(np.zeros((3, 1)), np.array([[-1.0], [2.0], [1.0]]))
    y.set_value(np.array([[0.5], [-1.0], [0.3]]), np.array([[1.0], [1.0], [2.0]]))

    # x = y
    problem.minimize(
        (RealMatrix(x.direction()) - RealMatrix(y.direction())).squared_norm()
        + (x.closest_point_to_origin() - y.closest_point_to_origin()).squared_norm()
    )

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # x follows y. Their tangent coordinates are in different orthonormal bases
    # of the same plane, so the sensitivity is orthogonal.
    S = problem.sensitivity(x, y)
    assert S is not None
    assert S.shape == (4, 4)
    assert S.T @ S == pytest.approx(np.identity(4), abs=solution_tolerance(1))


def test_decision_variable_parameter() -> None:
    problem = Problem()

    x = problem.real_decision_variable()
    y = problem.real_decision_variable()
    p = problem.real_parameter()

    problem.minimize((x - p) * (x - p) + (y - x) * (y - x))

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    with pytest.raises(ValueError):
        problem.sensitivity(y, x)

    with pytest.raises(ValueError):
        problem.sensitivity(y, 2 * p)


def test_no_solution() -> None:
    problem = Problem()

    x = problem.real_decision_variable()
    p = problem.real_parameter()

    problem.minimize((x - p) * (x - p))

    assert problem.sensitivity(RealMatrix([[x]]), p) is None


def test_dependent_constraints() -> None:
    problem = Problem()

    x, y = problem.real_decision_variable(2)
    p = problem.real_parameter()
    p.set_value(2.0)

    # The constraint gradients are linearly dependent, so the duals and the
    # derivative aren't unique
    problem.minimize(x * x + y * y)
    problem.subject_to(x + y == p)
    problem.subject_to(2.0 * x + 2.0 * y == 2.0 * p)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert problem.sensitivity(RealMatrix([[x], [y]]), p) is None


def test_flat_cost() -> None:
    problem = Problem()

    x, y = problem.real_decision_variable(2)
    p = problem.real_parameter()
    p.set_value(2.0)

    # The cost only depends on x + y, so the second-order sufficient conditions
    # fail and the derivative isn't unique
    problem.minimize((x + y - p) * (x + y - p))

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert problem.sensitivity(RealMatrix([[x], [y]]), p) is None
