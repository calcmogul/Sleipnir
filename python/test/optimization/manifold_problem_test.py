import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from sleipnir.autodiff import (
    ExpressionType,
    Pose2,
    Real,
    RealMatrix,
    Rotation3,
    Similarity2,
    UnitVector,
    cross,
)
from sleipnir.optimization import (
    ExitStatus,
    IterationInfo,
    Problem,
)
from tolerance import rounding_tolerance, solution_tolerance

RAYLEIGH_MATRIX = np.array([[2.0, -1.0, 0.5], [-1.0, 3.0, 0.25], [0.5, 0.25, 1.0]])
"""Symmetric with distinct eigenvalues."""


def check_iterates_on_manifold(problem: Problem, offset: int, size: int) -> None:
    """
    Adds an iteration callback that checks a non-Euclidean segment of each
    iterate stays unit-length.

    Args:
        problem: The problem to add the callback to.
        offset: The index of the segment's first decision variable.
        size: The number of decision variables in the segment.
    """

    def callback(info: IterationInfo) -> None:
        norm = np.linalg.norm(info.x[offset : offset + size])
        assert norm == pytest.approx(1.0, abs=rounding_tolerance(10))

    problem.add_callback(callback)


@pytest.mark.parametrize(
    "x0",
    [[1.0, 0.0, 0.0], [-1.0, 0.2, 0.1], [0.1, 1.0, -0.3], [0.5, -0.5, 0.7]],
)
def test_sphere_rayleigh_quotient(x0: list[float]) -> None:
    A = RAYLEIGH_MATRIX
    eigenvalues, eigenvectors = np.linalg.eigh(A)

    problem = Problem()
    n = problem.unit_vector_decision_variable(3)
    n.set_value(np.array(x0))

    problem.minimize(n.T @ A @ n)
    check_iterates_on_manifold(problem, 0, 3)

    assert problem.equality_constraint_type() == ExpressionType.NONE
    assert problem.inequality_constraint_type() == ExpressionType.NONE

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    n_value = n.value()
    assert np.linalg.norm(n_value) == pytest.approx(1.0, abs=rounding_tolerance(10))
    assert n_value @ A @ n_value == pytest.approx(
        eigenvalues[0], abs=solution_tolerance(1)
    )
    assert abs(n_value @ eigenvectors[:, 0]) == pytest.approx(
        1.0, abs=solution_tolerance(1)
    )


# Equality constraint (SQP) or inequality constraint (IPM)
@pytest.mark.parametrize("use_inequality", [False, True])
def test_sphere_with_constraints_matches_unit_norm_equality_constraint(
    use_inequality: bool,
) -> None:
    A = RAYLEIGH_MATRIX
    x0 = np.ones((3, 1)) / math.sqrt(3)

    def add_constraint(problem: Problem, n: RealMatrix | UnitVector) -> None:
        if use_inequality:
            problem.subject_to(n[2] >= 0.6)
        else:
            problem.subject_to(n[0] == 0.5)

    # Manifold formulation
    manifold_problem = Problem()
    n = manifold_problem.unit_vector_decision_variable(3)
    n.set_value(x0.ravel())
    manifold_problem.minimize(n.T @ A @ n)
    add_constraint(manifold_problem, n)
    check_iterates_on_manifold(manifold_problem, 0, 3)

    assert manifold_problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # Unit-norm equality constraint formulation
    constrained_problem = Problem()
    m = constrained_problem.real_decision_variable(3)
    m.set_value(x0)
    constrained_problem.minimize(m.T @ A @ m)
    constrained_problem.subject_to(m.squared_norm() == 1.0)
    add_constraint(constrained_problem, m)

    assert constrained_problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert n.value() == pytest.approx(m.value().ravel(), abs=solution_tolerance(10))


@pytest.mark.parametrize("initial_angle", [0.0, 1.0, 3.0])
def test_wahba(initial_angle: float) -> None:
    q_true_axis = np.array([1.0, -2.0, 0.5])
    q_true = Rotation.from_rotvec(2.5 * q_true_axis / np.linalg.norm(q_true_axis))

    body_vectors = [
        np.array([[1.0], [0.0], [0.0]]),
        np.array([[0.0], [1.0], [0.0]]),
        np.array([[0.5], [0.5], [0.7]]),
    ]

    problem = Problem()
    q = problem.rotation3_decision_variable()
    initial_axis = np.array([0.3, 1.0, 0.0])
    q.set_value(
        *Rotation.from_rotvec(
            initial_angle * initial_axis / np.linalg.norm(initial_axis)
        ).as_quat(scalar_first=True)
    )

    cost = Real(0.0)
    for v in body_vectors:
        w = q_true.as_matrix() @ v
        cost += (q * v - w).squared_norm()
    problem.minimize(cost)
    check_iterates_on_manifold(problem, 0, 4)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # q and −q are the same rotation
    assert abs(q.value() @ q_true.as_quat(scalar_first=True)) == pytest.approx(
        1.0, abs=solution_tolerance(1)
    )


def test_rotation_averaging() -> None:
    rotations = [
        Rotation.from_rotvec(angle * np.array(axis) / np.linalg.norm(axis))
        for angle, axis in [
            (0.3, [1.0, 0.0, 0.0]),
            (0.5, [0.0, 1.0, 0.2]),
            (-0.4, [0.3, 0.3, 1.0]),
            (0.2, [-1.0, 0.5, 0.5]),
        ]
    ]

    problem = Problem()
    q = problem.rotation3_decision_variable()

    residuals = []
    cost = Real(0.0)
    for rotation in rotations:
        r = (Rotation3(*rotation.as_quat(scalar_first=True)).inverse() * q).to_vector()
        cost += r.squared_norm()
        residuals.append(r)
    problem.minimize(cost)
    check_iterates_on_manifold(problem, 0, 4)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # The minimizer of Σᵢ ‖log(qᵢ⁻¹q)‖² is the Karcher mean, where
    # Σᵢ log(qᵢ⁻¹q) = 0
    assert sum(r.value() for r in residuals) == pytest.approx(
        np.zeros((3, 1)), abs=solution_tolerance(10)
    )


def test_2d_point_set_registration() -> None:
    # The true angle is near π, and the initial guess is on the other side of
    # ±π, where an angle decision variable would have to wrap
    θ_true = 2.8
    R_true = np.array(
        [[math.cos(θ_true), -math.sin(θ_true)], [math.sin(θ_true), math.cos(θ_true)]]
    )
    t_true = np.array([1.0, -0.5])

    points = [
        np.array([[1.0], [0.0]]),
        np.array([[0.0], [2.0]]),
        np.array([[-1.0], [-1.0]]),
        np.array([[2.0], [1.0]]),
    ]

    problem = Problem()
    z = problem.rotation2_decision_variable()
    t = problem.real_decision_variable(2)
    z.set_value(-2.8)

    cost = Real(0.0)
    for p in points:
        measured = R_true @ p + t_true.reshape(2, 1)
        cost += (z * p + t - measured).squared_norm()
    problem.minimize(cost)
    check_iterates_on_manifold(problem, 0, 2)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert z.value() == pytest.approx(θ_true, abs=solution_tolerance(1))
    assert t.value().ravel() == pytest.approx(t_true, abs=solution_tolerance(1))


def test_se2_point_set_registration() -> None:
    pose_true = Pose2(np.array([1.0, -0.5]), 2.8)

    points = [
        np.array([[1.0], [0.0]]),
        np.array([[0.0], [2.0]]),
        np.array([[-1.0], [-1.0]]),
        np.array([[2.0], [1.0]]),
    ]

    problem = Problem()
    pose = problem.pose2_decision_variable()
    pose.rotation().set_value(-2.8)

    cost = Real(0.0)
    for p in points:
        measured = (pose_true * p).value()
        cost += (pose * p - measured).squared_norm()
    problem.minimize(cost)
    check_iterates_on_manifold(problem, 2, 2)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert pose.rotation().value() == pytest.approx(2.8, abs=solution_tolerance(1))
    assert pose.translation().value().ravel() == pytest.approx(
        np.array([1.0, -0.5]), abs=solution_tolerance(1)
    )


def test_se3_point_set_registration() -> None:
    q_true_axis = np.array([0.2, 1.0, -0.4])
    q_true = Rotation.from_rotvec(2.5 * q_true_axis / np.linalg.norm(q_true_axis))
    t_true = np.array([1.0, -0.5, 2.0])

    points = [
        np.array([[1.0], [0.0], [0.0]]),
        np.array([[0.0], [2.0], [0.0]]),
        np.array([[0.0], [0.0], [-1.0]]),
        np.array([[1.0], [1.0], [1.0]]),
    ]

    problem = Problem()
    pose = problem.pose3_decision_variable()

    # The measurements are of the points in the pose's frame
    cost = Real(0.0)
    for p in points:
        measured = q_true.inv().apply(p.ravel() - t_true).reshape(3, 1)
        cost += (pose.inverse() * p - measured).squared_norm()
    problem.minimize(cost)
    check_iterates_on_manifold(problem, 3, 4)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert pose.translation().value().ravel() == pytest.approx(
        t_true, abs=solution_tolerance(1)
    )
    assert abs(
        pose.rotation().value() @ q_true.as_quat(scalar_first=True)
    ) == pytest.approx(1.0, abs=solution_tolerance(1))


def test_sim2_point_set_registration() -> None:
    similarity_true = Similarity2(np.array([1.0, -0.5]), 2.8, 2.5)

    points = [
        np.array([[1.0], [0.0]]),
        np.array([[0.0], [2.0]]),
        np.array([[-1.0], [-1.0]]),
        np.array([[2.0], [1.0]]),
    ]

    problem = Problem()
    similarity = problem.similarity2_decision_variable()
    similarity.rotation().set_value(-2.8)

    cost = Real(0.0)
    for p in points:
        measured = (similarity_true * p).value()
        cost += (similarity * p - measured).squared_norm()
    problem.minimize(cost)
    check_iterates_on_manifold(problem, 2, 2)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert similarity.rotation().value() == pytest.approx(
        2.8, abs=solution_tolerance(1)
    )
    assert similarity.translation().value().ravel() == pytest.approx(
        np.array([1.0, -0.5]), abs=solution_tolerance(1)
    )
    assert similarity.scale().value() == pytest.approx(2.5, abs=solution_tolerance(1))


def test_sim3_point_set_registration() -> None:
    q_true_axis = np.array([0.2, 1.0, -0.4])
    q_true = Rotation.from_rotvec(2.5 * q_true_axis / np.linalg.norm(q_true_axis))
    t_true = np.array([1.0, -0.5, 2.0])
    s_true = 0.3

    points = [
        np.array([[1.0], [0.0], [0.0]]),
        np.array([[0.0], [2.0], [0.0]]),
        np.array([[0.0], [0.0], [-1.0]]),
        np.array([[1.0], [1.0], [1.0]]),
    ]

    problem = Problem()
    similarity = problem.similarity3_decision_variable()

    cost = Real(0.0)
    for p in points:
        measured = (s_true * q_true.apply(p.ravel()) + t_true).reshape(3, 1)
        cost += (similarity * p - measured).squared_norm()
    problem.minimize(cost)
    check_iterates_on_manifold(problem, 3, 4)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert similarity.translation().value().ravel() == pytest.approx(
        t_true, abs=solution_tolerance(1)
    )
    assert abs(
        similarity.rotation().value() @ q_true.as_quat(scalar_first=True)
    ) == pytest.approx(1.0, abs=solution_tolerance(1))
    assert similarity.scale().value() == pytest.approx(
        s_true, abs=solution_tolerance(1)
    )


def test_2d_line_fitting() -> None:
    # Points on the line y = x/2 + 1
    point_true = np.array([0.0, 1.0])
    direction_true = np.array([2.0, 1.0]) / math.sqrt(5.0)

    problem = Problem()
    line = problem.line2_decision_variable()

    # The squared distance from a point p to the line is (d × (o − p))², where d
    # is the line's direction and o is its closest point to the origin
    cost = Real(0.0)
    for s in [-3.0, -1.0, 0.5, 2.0, 4.0]:
        p = (point_true + s * direction_true).reshape(2, 1)
        distance = cross(line.direction(), line.closest_point_to_origin() - p)[0]
        cost += distance * distance
    problem.minimize(cost)
    check_iterates_on_manifold(problem, 0, 2)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert abs(line.direction().value().ravel() @ direction_true) == pytest.approx(
        1.0, abs=solution_tolerance(1)
    )
    closest_true = point_true - (point_true @ direction_true) * direction_true
    assert line.closest_point_to_origin().value().ravel() == pytest.approx(
        closest_true, abs=solution_tolerance(1)
    )


def test_3d_line_fitting_through_the_origin() -> None:
    # Points on a line through the origin, where the line's closest point to the
    # origin is zero
    direction_true = np.array([1.0, -2.0, 0.5]) / math.sqrt(5.25)

    problem = Problem()
    line = problem.line3_decision_variable()
    line.set_value(np.array([0.5, 0.2, -0.3]), np.array([1.0, -1.0, 1.0]))

    # The squared distance from a point p to the line is ‖(o − p) × d‖², where d
    # is the line's direction and o is its closest point to the origin
    cost = Real(0.0)
    for s in [-3.0, -1.0, 0.5, 2.0, 4.0]:
        p = (s * direction_true).reshape(3, 1)
        cost += cross(
            line.closest_point_to_origin() - p, line.direction()
        ).squared_norm()
    problem.minimize(cost)
    check_iterates_on_manifold(problem, 0, 4)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert abs(line.direction().value().ravel() @ direction_true) == pytest.approx(
        1.0, abs=solution_tolerance(1)
    )
    assert line.closest_point_to_origin().value().ravel() == pytest.approx(
        np.zeros(3), abs=solution_tolerance(1)
    )


def test_pose_estimation_with_inequality_constraints() -> None:
    q_true_axis = np.array([0.2, 1.0, -0.4])
    q_true = Rotation.from_rotvec(1.2 * q_true_axis / np.linalg.norm(q_true_axis))
    t_true = np.array([1.0, -0.5, 2.0])

    points = [
        np.array([[1.0], [0.0], [0.0]]),
        np.array([[0.0], [2.0], [0.0]]),
        np.array([[0.0], [0.0], [-1.0]]),
        np.array([[1.0], [1.0], [1.0]]),
    ]

    problem = Problem()
    q = problem.rotation3_decision_variable()
    t = problem.real_decision_variable(3)

    cost = Real(0.0)
    for p in points:
        measured = q_true.as_matrix() @ p + t_true.reshape(3, 1)
        cost += (q * p + t - measured).squared_norm()
    problem.minimize(cost)

    # The translation bound is active, so the solution moves off the
    # unconstrained optimum
    problem.subject_to(t[2] <= 1.5)
    problem.subject_to(t[0] >= -5.0)
    check_iterates_on_manifold(problem, 0, 4)

    assert problem.inequality_constraint_type() == ExpressionType.LINEAR
    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert t[2].value() == pytest.approx(1.5, abs=solution_tolerance(1))
    assert np.linalg.norm(q.value()) == pytest.approx(1.0, abs=rounding_tolerance(10))
