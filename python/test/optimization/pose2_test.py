import math

import numpy as np
import pytest
from sleipnir.autodiff import ExpressionType, Pose2, Real, RealMatrix, Rotation2
from sleipnir.optimization import ExitStatus, Problem
from tolerance import solution_tolerance


def test_pose2_default_and_set_value() -> None:
    problem = Problem()
    pose = problem.pose2_decision_variable()

    assert isinstance(pose, Pose2)
    assert isinstance(pose.rotation(), Rotation2)
    assert (pose.translation().value().ravel() == np.zeros(2)).all()
    assert pose.rotation().value() == 0.0

    pose.translation().set_value(np.array([[1.0], [-2.0]]))
    pose.rotation().set_value(0.5)

    assert pose.translation()[0].value() == 1.0
    assert pose.translation()[1].value() == -2.0
    assert pose.rotation().value() == pytest.approx(0.5)


def test_pose2_parameter() -> None:
    points = [
        np.array([[1.0], [0.0]]),
        np.array([[0.0], [2.0]]),
        np.array([[-1.0], [-1.0]]),
    ]

    problem = Problem()
    pose = problem.pose2_decision_variable()
    target = problem.pose2_parameter()

    assert isinstance(target, Pose2)
    assert (target.translation().value().ravel() == np.zeros(2)).all()
    assert target.rotation().value() == 0.0
    assert target.translation()[0].type() == ExpressionType.PARAMETER
    assert target.rotation().cos().type() == ExpressionType.PARAMETER

    cost = Real(0.0)
    for p in points:
        cost += (pose * p - target * p).squared_norm()
    problem.minimize(cost)

    for xy, angle in [([1.0, -0.5], 0.4), ([-2.0, 3.0], 2.8)]:
        target.translation().set_value(np.array(xy).reshape(2, 1))
        target.rotation().set_value(angle)

        assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

        assert pose.translation().value().ravel() == pytest.approx(
            np.array(xy), abs=solution_tolerance(1)
        )
        assert pose.rotation().value() == pytest.approx(
            angle, abs=solution_tolerance(1)
        )


def test_pose2_operations() -> None:
    problem = Problem()
    pose1 = problem.pose2_decision_variable()
    pose1.translation().set_value(np.array([[1.0], [2.0]]))
    pose1.rotation().set_value(0.7)
    pose2 = Pose2(np.array([-0.5, 0.25]), -2.1)

    def to_numpy(x: float, y: float, θ: float) -> np.ndarray:
        return np.array(
            [
                [math.cos(θ), -math.sin(θ), x],
                [math.sin(θ), math.cos(θ), y],
                [0.0, 0.0, 1.0],
            ]
        )

    T1 = to_numpy(1.0, 2.0, 0.7)
    T2 = to_numpy(-0.5, 0.25, -2.1)

    assert pose1.to_matrix().value() == pytest.approx(T1)
    assert (pose1 * pose2).to_matrix().value() == pytest.approx(T1 @ T2)
    assert pose1.inverse().to_matrix().value() == pytest.approx(np.linalg.inv(T1))
    assert (pose1 * pose1.inverse()).to_matrix().value() == pytest.approx(
        np.identity(3)
    )

    # Poses can also be made from a translation and a Rotation2
    pose2_from_parts = Pose2(RealMatrix([[-0.5], [0.25]]), Rotation2(-2.1))
    assert pose2_from_parts.to_matrix().value() == pytest.approx(T2)

    p = np.array([0.3, -1.2])
    expected = (T1 @ np.append(p, 1.0))[:2]
    assert (pose1 * p.reshape(2, 1)).value().ravel() == pytest.approx(expected)
