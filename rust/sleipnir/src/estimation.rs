// Copyright (c) Sleipnir contributors

//! Estimate covariance and robust losses.

use nalgebra::DMatrix;

use crate::geometry::c;
use crate::{ManifoldPoint, Problem, Real, Scalar};

/// Returns an estimate's covariance at the last solve's solution, or `None` if
/// [`Problem::sensitivity`] returns `None`.
///
/// `estimate` is an expression of the decision variables and parameters,
/// `measurements` are parameters, and `measurement_covariance` is the
/// measurements' noise covariance matrix. [`ManifoldPoint`] documents the order
/// of the estimate's and measurements' coordinates.
///
/// The covariance is SΣSᵀ, where S is the sensitivity of the estimate to the
/// measurements and Σ is their covariance. It's exact to first order in the
/// measurement noise.
///
/// Call this after solving and before changing the problem or its parameters'
/// values.
///
/// ```
/// use nalgebra::DMatrix;
/// use sleipnir::{Options, Problem, covariance};
///
/// // Mean of two measurements, whose standard deviations are 0.1
/// let problem: Problem = Problem::new();
/// let x = problem.real_decision_variable();
/// let y = problem.real_parameter_matrix(2, 1, 0.0);
/// problem.set_value_matrix(&y, [[1.0], [3.0]]);
/// problem.minimize(y.iter().map(|&y| (x - y) * (x - y)).sum());
/// problem.solve(&Options::default()).unwrap();
///
/// let measurement_covariance = DMatrix::identity(2, 2) * 0.1 * 0.1;
/// let variance = covariance(&problem, &x, &y, &measurement_covariance).unwrap();
/// assert!((variance[(0, 0)] - 0.005).abs() < 1e-9);
/// ```
///
/// # Panics
///
/// Panics if `measurement_covariance` isn't square with one row per measurement
/// coordinate, or for the same reasons as [`Problem::sensitivity`].
#[track_caller]
pub fn covariance<'p, S: Scalar>(
    problem: &'p Problem<S>,
    estimate: &impl ManifoldPoint<'p, S>,
    measurements: &impl ManifoldPoint<'p, S>,
    measurement_covariance: &DMatrix<S>,
) -> Option<DMatrix<S>> {
    let n = measurements.tangent_variables().len();
    assert!(
        measurement_covariance.shape() == (n, n),
        "measurement covariance must be {n}×{n}, got {}×{}",
        measurement_covariance.nrows(),
        measurement_covariance.ncols()
    );

    let s = problem.sensitivity(estimate, measurements)?;
    Some(product(
        &product(&s, measurement_covariance),
        &s.transpose(),
    ))
}

fn product<S: Scalar>(a: &DMatrix<S>, b: &DMatrix<S>) -> DMatrix<S> {
    DMatrix::from_fn(a.nrows(), b.ncols(), |row, col| {
        (0..a.ncols()).fold(S::ZERO, |sum, k| sum + a[(row, k)] * b[(k, col)])
    })
}

#[track_caller]
fn assert_positive<S: Scalar>(scale: S) {
    assert!(
        scale > S::ZERO,
        "a loss's scale must be positive, got {scale}"
    );
}

/// Returns the Cauchy loss of a squared residual, c² ln(1 + r²/c²), where c is
/// `scale`.
///
/// `r_sq` is the squared residual r², such as a vector residual's squared norm.
///
/// The loss is r² for r ≪ c, and residuals much larger than c barely affect the
/// solution. The loss isn't convex in r for r > c.
///
/// # Panics
///
/// Panics if `scale` isn't positive.
#[track_caller]
pub fn cauchy_loss<S: Scalar>(r_sq: Real<'_, S>, scale: S) -> Real<'_, S> {
    assert_positive(scale);
    let c_sq = scale * scale;
    (r_sq / c_sq + S::ONE).ln() * c_sq
}

/// Returns the Geman–McClure loss of a squared residual, c²r²/(c² + r²), where c
/// is `scale`.
///
/// `r_sq` is the squared residual r², such as a vector residual's squared norm.
///
/// The loss is r² for r ≪ c, and residuals much larger than c have almost no
/// effect on the solution. The loss isn't convex in r for r > c/√3.
///
/// # Panics
///
/// Panics if `scale` isn't positive.
#[track_caller]
pub fn geman_mcclure_loss<S: Scalar>(r_sq: Real<'_, S>, scale: S) -> Real<'_, S> {
    assert_positive(scale);
    let c_sq = scale * scale;
    r_sq * c_sq / (r_sq + c_sq)
}

/// Returns the pseudo-Huber loss of a squared residual, 2δ²(√(1 + r²/δ²) − 1),
/// where δ is `scale`.
///
/// `r_sq` is the squared residual r², such as a vector residual's squared norm.
///
/// The loss is r² for r ≪ δ, and a large residual's pull on the solution, the
/// loss's derivative with respect to r, approaches 2δ. The loss is convex in r.
///
/// # Panics
///
/// Panics if `scale` isn't positive.
#[track_caller]
pub fn pseudo_huber_loss<S: Scalar>(r_sq: Real<'_, S>, scale: S) -> Real<'_, S> {
    assert_positive(scale);
    let δ_sq = scale * scale;
    ((r_sq / δ_sq + S::ONE).sqrt() - S::ONE) * c(2.0) * δ_sq
}
