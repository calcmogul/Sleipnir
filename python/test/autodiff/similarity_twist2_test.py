import sys

import numpy as np
import pytest
import scipy.linalg
from sleipnir.autodiff import (
    Hessian,
    Jacobian,
    RealMatrix,
    Similarity2,
    SimilarityTwist2,
    block,
)
from sleipnir.optimization import ExitStatus, Problem
from tolerance import rounding_tolerance, solution_tolerance


@pytest.mark.parametrize(
    "σ, θ", [(0.0, 0.0), (1e-9, -1e-9), (0.3, 0.0), (0.0, 2.0), (0.6, -0.8), (2.0, 3.0)]
)
def test_similarity_twist2_exp_and_log(σ: float, θ: float) -> None:
    v = np.array([1.0, -2.0])
    twist = SimilarityTwist2(v, θ, σ)

    # exp() is the matrix exponential of the generator. scipy.linalg.expm()'s
    # error is up to a few hundred ε times the result's largest entry.
    G = np.array([[σ, -θ, v[0]], [θ, σ, v[1]], [0.0, 0.0, 0.0]])
    expected = scipy.linalg.expm(G)
    assert twist.exp().to_matrix().value() == pytest.approx(
        expected, abs=rounding_tolerance(1000) * np.abs(expected).max()
    )

    log = twist.exp().log()
    assert log.linear().value().ravel() == pytest.approx(v, abs=rounding_tolerance(100))
    assert log.angular().value() == pytest.approx(θ, abs=rounding_tolerance(10))
    assert log.log_scale().value() == pytest.approx(σ, abs=rounding_tolerance(10))


def test_similarity_twist2_group_properties() -> None:
    ξ = SimilarityTwist2(np.array([1.0, -2.0]), 2.5, 0.7)
    half = (ξ * 0.5).exp()
    assert (half * half).to_matrix().value() == pytest.approx(
        ξ.exp().to_matrix().value()
    )

    similarity = Similarity2(np.array([3.0, 1.0]), -2.9, 0.2)
    assert similarity.log().exp().to_matrix().value() == pytest.approx(
        similarity.to_matrix().value()
    )

    total = ξ + ξ - (-ξ)
    assert total.log_scale().value() == pytest.approx(2.1)


def test_similarity_twist2_derivatives_at_zero_and_across_the_series_switches() -> None:
    ε = sys.float_info.epsilon

    problem = Problem()
    linear = problem.real_decision_variable(2)
    angular = problem.real_decision_variable()
    log_scale = problem.real_decision_variable()
    wrt = RealMatrix([[linear[0]], [linear[1]], [angular], [log_scale]])

    ξ = SimilarityTwist2(linear, angular, log_scale)
    similarity = ξ.exp()
    twist = similarity.log()

    # A function that depends on every series
    out = block(
        [
            [similarity.translation()],
            [twist.linear()],
            [RealMatrix([[twist.angular()], [twist.log_scale()]])],
        ]
    )
    f = similarity.translation().squared_norm() + twist.linear().squared_norm()

    J = Jacobian(out, wrt)
    H = Hessian(f, wrt)

    # At zero, exp() is the identity to first order, so the translation's
    # Jacobian is [I 0], and log(exp(ξ)) = ξ has Jacobian I
    linear.set_value(np.zeros((2, 1)))
    angular.set_value(0.0)
    log_scale.set_value(0.0)
    J_expected = np.zeros((6, 4))
    J_expected[:2, :2] = np.identity(2)
    J_expected[2:, :] = np.identity(4)
    assert J.value().todense() == pytest.approx(J_expected, abs=rounding_tolerance(1))
    assert np.isfinite(H.value().todense()).all()

    # The series and closed forms agree on either side of each switch:
    # σ² + θ² = 1, θ² = σ², and σ² = 1
    linear.set_value(np.array([[0.3], [-1.0]]))
    for σ, θ, vary_θ in [
        (0.6, -0.8, True),
        (1.0, 1.0, True),
        (-1.0, 0.5, False),
        (1.0, 0.5, False),
    ]:
        J_values = []
        H_values = []
        for factor in [1 - 4 * ε, 1 + 4 * ε]:
            angular.set_value(θ * factor if vary_θ else θ)
            log_scale.set_value(σ if vary_θ else σ * factor)
            J_values.append(J.value().todense())
            H_values.append(H.value().todense())

        J_below, J_above = J_values
        H_below, H_above = H_values
        assert J_below == pytest.approx(J_above, abs=rounding_tolerance(100))
        assert H_below == pytest.approx(H_above, abs=rounding_tolerance(500))


def test_similarity_twist2_between_two_similarity_transforms() -> None:
    v_true = np.array([1.0, -2.0])
    θ_true = 2.0
    σ_true = -0.4

    start = Similarity2(np.array([-1.0, 0.5]), 1.0, 1.5)
    end = start * SimilarityTwist2(v_true, θ_true, σ_true).exp()

    problem = Problem()
    twist = SimilarityTwist2(
        problem.real_decision_variable(2),
        problem.real_decision_variable(),
        problem.real_decision_variable(),
    )
    problem.subject_to(start * twist.exp() == end)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert twist.linear().value().ravel() == pytest.approx(
        v_true, abs=solution_tolerance(1)
    )
    assert twist.angular().value() == pytest.approx(θ_true, abs=solution_tolerance(1))
    assert twist.log_scale().value() == pytest.approx(σ_true, abs=solution_tolerance(1))
