import numpy as np
import pytest
from sleipnir.autodiff import (
    Line2,
    Line3,
    ManifoldPoint,
    Pose2,
    Pose3,
    Real,
    RealMatrix,
    Rotation2,
    Rotation3,
    Similarity2,
    Similarity3,
    UnitVector,
)
from tolerance import rounding_tolerance


def test_manifold_point_tangent_displacement_is_zero_at_current_value() -> None:
    t2 = np.array([[1.0], [-2.0]])
    t3 = np.array([[1.0], [-2.0], [3.0]])
    q = np.array([0.5, -0.5, 0.5, 0.5])

    def check(point: ManifoldPoint, size: int) -> None:
        displacement = point.tangent_displacement()
        assert displacement.rows() == size
        for element in displacement:
            assert element.value() == pytest.approx(0.0, abs=rounding_tolerance(4))

    check(UnitVector(t3), 2)
    check(Rotation2(0.5), 1)
    check(Rotation3(q), 3)
    check(Pose2(t2, 0.5), 3)
    check(Pose3(t3, q), 6)
    check(Similarity2(t2, 0.5, 2.0), 4)
    check(Similarity3(t3, q, 2.0), 7)
    check(Line2(t2, np.array([[2.0], [1.0]])), 2)
    check(Line3(t3, np.array([[1.0], [2.0], [-2.0]])), 4)


def test_manifold_point_tangent_displacement_is_relative_to_value_at_call() -> None:
    t = RealMatrix(2)
    log_scale = Real()
    t.set_value(np.array([[1.0], [-2.0]]))
    log_scale.set_value(0.5)

    displacement = Similarity2(t, Rotation2(0.5), log_scale).tangent_displacement()
    t.set_value(np.array([[1.5], [-3.0]]))
    log_scale.set_value(0.75)

    assert displacement[0].value() == 0.5
    assert displacement[1].value() == -1.0
    assert displacement[2].value() == pytest.approx(0.0, abs=rounding_tolerance(4))
    assert displacement[3].value() == 0.25
