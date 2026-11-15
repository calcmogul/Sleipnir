// Copyright (c) Sleipnir contributors

//! Functions of an angle θ, like sin θ/θ, that are 0/0 at θ = 0 and whose
//! derivatives through √(θ²) are infinite there.
//!
//! The exponential and logarithm maps of rotations and poses use them. They're
//! evaluated as power series in s = θ² for s < 1 and in closed form otherwise,
//! so their values and derivatives are accurate everywhere. With 11 terms, each
//! series' truncation error is below ε for s < 1.

use crate::geometry::c;
use crate::{Condition, Real, Scalar, if_else};

const TERMS: usize = 11;

/// Returns the power series Σₖ coeffs\[k\]xᵏ for x² < 1, or the closed form
/// otherwise.
fn power_series_or_closed_form<'p, S: Scalar>(
    x: Real<'p, S>,
    coeffs: &[f64],
    closed_form: impl Fn(Real<'p, S>) -> Real<'p, S>,
) -> Real<'p, S> {
    // Both branches are evaluated, and an unselected branch's infinite partial
    // derivatives would turn its zero adjoint into NaN, so each branch gets a
    // safe constant input when it's not selected
    let x_sq = x * x;
    let select = |series_value, closed_form_value| {
        if_else(
            Condition::Less,
            x_sq,
            S::ONE,
            series_value,
            closed_form_value,
        )
    };

    let series_x = select(x, c(0.0));
    let series = coeffs
        .iter()
        .rev()
        .map(|&coeff| c(coeff))
        .reduce(|series, coeff| coeff + series_x * series)
        .unwrap();

    select(series, closed_form(select(c(1.0), x)))
}

/// Like [`power_series_or_closed_form`] with x = θ², where the closed form is a
/// function of θ.
fn series_or_closed_form<'p, S: Scalar>(
    s: Real<'p, S>,
    coeffs: &[f64],
    closed_form: impl Fn(Real<'p, S>) -> Real<'p, S>,
) -> Real<'p, S> {
    power_series_or_closed_form(s, coeffs, |s| closed_form(s.sqrt()))
}

/// Returns (−1)ᵏ.
fn sign(k: usize) -> f64 {
    if k % 2 == 0 { 1.0 } else { -1.0 }
}

/// Returns the coefficients (−1)ᵏ/(2k + m)!.
fn alternating_factorial_coeffs(m: usize) -> [f64; TERMS] {
    let mut factorial: f64 = (2..=m).map(|i| i as f64).product();
    std::array::from_fn(|k| {
        let coeff = sign(k) / factorial;
        factorial *= ((2 * k + m + 1) * (2 * k + m + 2)) as f64;
        coeff
    })
}

/// Returns the coefficients (−1)ᵏB₂ₖ/(2k)! of (θ/2) cot(θ/2), where Bₙ are the
/// Bernoulli numbers.
fn half_cot_coeffs() -> [f64; TERMS + 1] {
    const BERNOULLI: [(f64, f64); TERMS + 1] = [
        (1.0, 1.0),
        (1.0, 6.0),
        (-1.0, 30.0),
        (1.0, 42.0),
        (-1.0, 30.0),
        (5.0, 66.0),
        (-691.0, 2730.0),
        (7.0, 6.0),
        (-3617.0, 510.0),
        (43867.0, 798.0),
        (-174611.0, 330.0),
        (854513.0, 138.0),
    ];

    let mut factorial = 1.0;
    std::array::from_fn(|k| {
        if k > 0 {
            factorial *= ((2 * k - 1) * 2 * k) as f64;
        }
        let (numerator, denominator) = BERNOULLI[k];
        sign(k) * numerator / denominator / factorial
    })
}

/// Returns cos √s.
pub(crate) fn cos_of_sqrt<S: Scalar>(s: Real<'_, S>) -> Real<'_, S> {
    series_or_closed_form(s, &alternating_factorial_coeffs(0), |θ| θ.cos())
}

/// Returns sin θ/θ for s = θ².
pub(crate) fn sin_over_theta<S: Scalar>(s: Real<'_, S>) -> Real<'_, S> {
    series_or_closed_form(s, &alternating_factorial_coeffs(1), |θ| θ.sin() / θ)
}

/// Returns (1 − cos θ)/θ² for s = θ².
pub(crate) fn one_minus_cos_over_theta_sq<S: Scalar>(s: Real<'_, S>) -> Real<'_, S> {
    series_or_closed_form(s, &alternating_factorial_coeffs(2), |θ| {
        (c(1.0) - θ.cos()) / (θ * θ)
    })
}

/// Returns (θ − sin θ)/θ³ for s = θ².
pub(crate) fn theta_minus_sin_over_theta_cubed<S: Scalar>(s: Real<'_, S>) -> Real<'_, S> {
    series_or_closed_form(s, &alternating_factorial_coeffs(3), |θ| {
        (θ - θ.sin()) / (θ * θ * θ)
    })
}

/// Returns (θ/2) cot(θ/2) for s = θ².
pub(crate) fn half_theta_cot_half_theta<S: Scalar>(s: Real<'_, S>) -> Real<'_, S> {
    series_or_closed_form(s, &half_cot_coeffs()[..TERMS], |θ| {
        θ * θ.sin() / (c::<S>(2.0) * (c(1.0) - θ.cos()))
    })
}

/// Returns (1 − (θ/2) cot(θ/2))/θ² for s = θ².
pub(crate) fn one_minus_half_theta_cot_half_theta_over_theta_sq<S: Scalar>(
    s: Real<'_, S>,
) -> Real<'_, S> {
    // The series is (1 − Σₖ cₖsᵏ)/s = −Σₖ cₖ₊₁sᵏ
    let coeffs = half_cot_coeffs().map(|coeff| -coeff);
    series_or_closed_form(s, &coeffs[1..], |θ| {
        (c::<S>(1.0) - θ * θ.sin() / (c::<S>(2.0) * (c(1.0) - θ.cos()))) / (θ * θ)
    })
}

/// Returns the coefficients 1/(n + 1)! of (eˣ − 1)/x.
fn expm1_over_x_coeffs() -> [f64; 20] {
    let mut factorial = 1.0;
    std::array::from_fn(|n| {
        factorial *= (n + 1) as f64;
        1.0 / factorial
    })
}

/// Returns (eˣ − 1)/x.
pub(crate) fn expm1_over_x<S: Scalar>(x: Real<'_, S>) -> Real<'_, S> {
    power_series_or_closed_form(x, &expm1_over_x_coeffs(), |x| (x.exp() - c(1.0)) / x)
}

/// Returns the real and imaginary parts of (eᶻ − 1)/z for z = a + ib.
pub(crate) fn complex_expm1_over_x<'p, S: Scalar>(
    a: Real<'p, S>,
    b: Real<'p, S>,
) -> (Real<'p, S>, Real<'p, S>) {
    // Both branches are evaluated, and an unselected branch's infinite partial
    // derivatives would turn its zero adjoint into NaN, so each branch gets a
    // safe constant input when it's not selected
    let z_sq = a * a + b * b;
    let select = |series_value, closed_form_value| {
        if_else(
            Condition::Less,
            z_sq,
            S::ONE,
            series_value,
            closed_form_value,
        )
    };

    // Horner's method with complex multiplication
    let series_a = select(a, c(0.0));
    let series_b = select(b, c(0.0));
    let (series_re, series_im) = expm1_over_x_coeffs()
        .iter()
        .rev()
        .map(|&coeff| (c(coeff), c(0.0)))
        .reduce(|(re, im), (coeff, _)| {
            (
                coeff + series_a * re - series_b * im,
                series_a * im + series_b * re,
            )
        })
        .unwrap();

    // (eᶻ − 1)/z = (d + if)(a − ib)/|z|² with d + if = eᶻ − 1
    let closed_a = select(c(1.0), a);
    let closed_b = select(c(0.0), b);
    let exp_a = closed_a.exp();
    let d = exp_a * closed_b.cos() - c(1.0);
    let f = exp_a * closed_b.sin();
    let closed_z_sq = closed_a * closed_a + closed_b * closed_b;

    (
        select(series_re, (d * closed_a + f * closed_b) / closed_z_sq),
        select(series_im, (f * closed_a - d * closed_b) / closed_z_sq),
    )
}

/// Returns atan2(n, w)/n, where n = √n².
///
/// Near n = 0, atan2(n, w)/n loses precision, and its derivatives are infinite
/// at n = 0. Where w > 0 and n is small relative to w, this uses
///
/// ```text
///   atan2(n, w)/n = 1/w atan(√t)/√t
///                 = 1/w (1 − t/3 + t²/5 − t³/7 + …)
/// ```
///
/// with t = n²/w², a series in n² that's smooth at n = 0. Truncating it after t⁷
/// makes its Hessian error grow like n¹⁴, and the atan2 form's Hessian roundoff
/// grows like ε/n³, so they cross at t ≈ ε^(2/17).
///
/// The result is infinite at n = 0 with w < 0.
pub(crate) fn atan2_over_norm<'p, S: Scalar>(n_sq: Real<'p, S>, w: Real<'p, S>) -> Real<'p, S> {
    let t_max = S::EPSILON.powf(S::from_f64(2.0 / 17.0));

    // Both branches are evaluated, and an unselected branch's infinite partial
    // derivatives would turn its zero adjoint into NaN, so each branch gets a
    // safe constant input when it's not selected. The series branch needs w > 0,
    // where t_max w|w| = t_max w².
    let t_max_w_abs_w = w * t_max * w.abs();
    let select = |series_value, atan2_value| {
        if_else(
            Condition::Less,
            n_sq,
            t_max_w_abs_w,
            series_value,
            atan2_value,
        )
    };

    // Series branch
    let series_w = select(w, c(1.0));
    let t = select(n_sq, c(0.0)) / (series_w * series_w);
    let series = (0..8)
        .rev()
        .map(|m| c(sign(m) / (2 * m + 1) as f64))
        .reduce(|series, coeff| coeff + t * series)
        .unwrap();

    // atan2 branch
    let n = select(c(1.0), n_sq).sqrt();

    select(series / series_w, n.atan2(w) / n)
}
