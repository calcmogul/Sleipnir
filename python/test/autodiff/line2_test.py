import math

import numpy as np
import pytest
from sleipnir.autodiff import ExpressionType, Line2, Pose2
from sleipnir.optimization import ExitStatus, Problem
from tolerance import solution_tolerance


def test_line2_default_and_set_value() -> None:
    problem = Problem()
    line = problem.line2_decision_variable()

    # The x-axis
    assert isinstance(line, Line2)
    assert (line.direction().value().ravel() == np.array([1.0, 0.0])).all()
    assert (line.closest_point_to_origin().value().ravel() == np.zeros(2)).all()

    # The line x = 1
    line.set_value(np.array([1.0, 2.0]), np.array([0.0, -3.0]))

    assert line.direction().value().ravel() == pytest.approx(np.array([0.0, -1.0]))
    assert line.closest_point_to_origin().value().ravel() == pytest.approx(
        np.array([1.0, 0.0])
    )


def test_line2_parameter() -> None:
    problem = Problem()
    line = problem.line2_decision_variable()
    target = problem.line2_parameter()

    assert isinstance(target, Line2)
    assert (target.direction().value().ravel() == np.array([1.0, 0.0])).all()
    assert (target.closest_point_to_origin().value().ravel() == np.zeros(2)).all()
    assert target.direction()[0].type() == ExpressionType.PARAMETER

    problem.subject_to(line == target)

    for point, direction in [
        (np.array([1.0, -0.5]), np.array([0.6, 0.8])),
        (np.array([-2.0, 3.0]), np.array([-1.0, 0.1])),
    ]:
        target.set_value(point, direction)

        assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

        d = direction / np.linalg.norm(direction)
        assert abs(line.direction().value().ravel() @ d) == pytest.approx(
            1.0, abs=solution_tolerance(1)
        )
        assert line.closest_point_to_origin().value().ravel() == pytest.approx(
            target.closest_point_to_origin().value().ravel(), abs=solution_tolerance(1)
        )


def test_line2_operations() -> None:
    point = np.array([1.0, 2.0])
    direction = np.array([3.0, -1.0])
    d = direction / np.linalg.norm(direction)

    problem = Problem()
    line = problem.line2_decision_variable()
    line.set_value(point, direction)

    # The closest point is on the line and orthogonal to the direction
    closest = point - (point @ d) * d
    assert line.direction().value().ravel() == pytest.approx(d)
    assert line.closest_point_to_origin().value().ravel() == pytest.approx(closest)

    # A transformed line has the transformed point and direction
    angle = 0.7
    translation = np.array([-0.5, 0.25])
    pose = Pose2(translation, angle)
    R = np.array(
        [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
    )
    expected = Line2(R @ point + translation, R @ d)

    transformed = pose * line
    assert transformed.direction().value().ravel() == pytest.approx(
        expected.direction().value().ravel()
    )
    assert transformed.closest_point_to_origin().value().ravel() == pytest.approx(
        expected.closest_point_to_origin().value().ravel()
    )

    # A line constructed with the negated direction is the same line
    negated = Line2(point, -direction)
    assert negated.direction().value().ravel() == pytest.approx(-d)
    assert negated.closest_point_to_origin().value().ravel() == pytest.approx(closest)
