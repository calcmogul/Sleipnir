import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from sleipnir.autodiff import ExpressionType, Line3, Pose3, Rotation3
from sleipnir.optimization import ExitStatus, Problem
from tolerance import solution_tolerance


def test_line3_default_and_set_value() -> None:
    problem = Problem()
    line = problem.line3_decision_variable()

    # The z-axis
    assert isinstance(line, Line3)
    assert (line.direction().value() == np.array([[0.0], [0.0], [1.0]])).all()
    assert (line.closest_point_to_origin().value() == np.zeros((3, 1))).all()

    # The line x = 1, z = 0
    line.set_value(np.array([[1.0], [-3.0], [0.0]]), np.array([[0.0], [2.0], [0.0]]))

    assert line.direction().value() == pytest.approx(np.array([[0.0], [1.0], [0.0]]))
    assert line.closest_point_to_origin().value() == pytest.approx(
        np.array([[1.0], [0.0], [0.0]])
    )


def test_line3_parameter() -> None:
    problem = Problem()
    line = problem.line3_decision_variable()
    target = problem.line3_parameter()

    assert isinstance(target, Line3)
    assert (target.direction().value() == np.array([[0.0], [0.0], [1.0]])).all()
    assert (target.closest_point_to_origin().value() == np.zeros((3, 1))).all()
    assert target.direction()[0].type() == ExpressionType.PARAMETER

    problem.subject_to(line == target)

    for point, direction in [
        (np.array([[1.0], [-0.5], [2.0]]), np.array([[0.6], [0.8], [0.5]])),
        (np.array([[-2.0], [3.0], [0.5]]), np.array([[-1.0], [0.1], [-0.3]])),
    ]:
        target.set_value(point, direction)

        assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

        d = direction / np.linalg.norm(direction)
        assert abs(line.direction().value().T @ d) == pytest.approx(
            1.0, abs=solution_tolerance(1)
        )
        assert line.closest_point_to_origin().value() == pytest.approx(
            target.closest_point_to_origin().value(), abs=solution_tolerance(1)
        )


def test_line3_operations() -> None:
    point = np.array([[1.0], [2.0], [-0.5]])
    direction = np.array([[3.0], [-1.0], [2.0]])
    d = direction / np.linalg.norm(direction)

    problem = Problem()
    line = problem.line3_decision_variable()
    line.set_value(point, direction)

    # The closest point is on the line and orthogonal to the direction, and the
    # moment is p × d for any point p on the line
    closest = point - (point.T @ d) * d
    assert line.direction().value() == pytest.approx(d)
    assert line.closest_point_to_origin().value() == pytest.approx(closest)
    assert line.moment().value() == pytest.approx(np.cross(point, d, axis=0))

    # A point's distance is the norm of its offset orthogonal to the direction
    normal = np.cross(d, np.array([[1.0], [0.0], [0.0]]), axis=0)
    normal /= np.linalg.norm(normal)
    assert line.distance(point + 3.0 * d + 2.0 * normal).value() == pytest.approx(2.0)
    assert line.distance(point - 0.5 * normal).value() == pytest.approx(0.5)

    # A transformed line has the transformed point and direction
    axis = np.array([1.0, 2.0, -1.0])
    q = Rotation.from_rotvec(0.7 * axis / np.linalg.norm(axis))
    translation = np.array([[-0.5], [0.25], [1.5]])
    pose = Pose3(translation, Rotation3(*q.as_quat(scalar_first=True)))
    R = q.as_matrix()
    expected = Line3(R @ point + translation, R @ d)

    transformed = pose * line
    assert transformed.direction().value() == pytest.approx(
        expected.direction().value()
    )
    assert transformed.closest_point_to_origin().value() == pytest.approx(
        expected.closest_point_to_origin().value()
    )

    # A line constructed with the negated direction is the same line
    negated = Line3(point, -direction)
    assert negated.direction().value() == pytest.approx(-d)
    assert negated.closest_point_to_origin().value() == pytest.approx(closest)


def test_line3_equality_constraint() -> None:
    point = np.array([[1.0], [-0.5], [2.0]])
    direction = np.array([[-1.0], [0.5], [-0.3]])
    target = Line3(point, direction)

    problem = Problem()
    line = problem.line3_decision_variable()
    problem.subject_to(line == target)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    d = direction / np.linalg.norm(direction)
    assert abs(line.direction().value().T @ d) == pytest.approx(
        1.0, abs=solution_tolerance(1)
    )
    assert line.closest_point_to_origin().value() == pytest.approx(
        target.closest_point_to_origin().value(), abs=solution_tolerance(1)
    )


def test_line3_fit_to_points() -> None:
    # Points at equal distances in four directions around a line, so it
    # minimizes their squared distances
    point = np.array([[1.0], [0.0], [-1.0]])
    d = np.array([[1.0], [2.0], [2.0]]) / 3.0
    n1 = np.cross(d, np.array([[1.0], [0.0], [0.0]]), axis=0)
    n1 /= np.linalg.norm(n1)
    n2 = np.cross(d, n1, axis=0)
    expected = Line3(point, d)

    problem = Problem()
    line = problem.line3_decision_variable()

    J = 0.0
    for i in range(-2, 3):
        for offset in (0.1 * n1, -0.1 * n1, 0.1 * n2, -0.1 * n2):
            r = line.distance(point + i * d + offset)
            J += r * r
    problem.minimize(J)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert abs(line.direction().value().T @ d) == pytest.approx(
        1.0, abs=solution_tolerance(1)
    )
    assert line.closest_point_to_origin().value() == pytest.approx(
        expected.closest_point_to_origin().value(), abs=solution_tolerance(1)
    )
