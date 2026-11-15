// Copyright (c) Sleipnir contributors

//! 2D and 3D similarity transforms.

use std::ops::Mul;

use nalgebra::UnitQuaternion;

use crate::constraints::Residuals;
use crate::geometry::{
    Vector, add, c, displacement, elements, homogeneous, scale, squared_norm, sub,
};
use crate::trig_series::{
    complex_expm1_over_x, expm1_over_x, one_minus_cos_over_theta_sq, sin_over_theta,
};
use crate::twist::axis_polynomial;
use crate::{
    Condition, ManifoldPoint, Real, RealMatrix, Rotation2, Rotation3, Scalar, SimilarityTwist2,
    SimilarityTwist3, if_else,
};

/// Implements everything about a similarity transform that doesn't depend on its
/// dimension.
macro_rules! similarity {
    ($Similarity:ident, $Rotation:ident, $N:literal, $RotationValue:ty) => {
        impl<'p, S: Scalar> $Similarity<'p, S> {
            /// Creates a similarity transform from a translation, which is a
            /// column vector, a rotation, and the natural logarithm of the
            /// scale.
            ///
            /// # Panics
            ///
            /// Panics if `translation` has the wrong shape.
            #[track_caller]
            pub fn new(
                translation: impl Into<RealMatrix<'p, S>>,
                rotation: $Rotation<'p, S>,
                log_scale: impl Into<Real<'p, S>>,
            ) -> Self {
                Self::from_parts(
                    elements(translation, "translation"),
                    rotation,
                    log_scale.into(),
                )
            }

            pub(crate) fn from_parts(
                translation: Vector<'p, S, $N>,
                rotation: $Rotation<'p, S>,
                log_scale: Real<'p, S>,
            ) -> Self {
                Self {
                    translation,
                    rotation,
                    log_scale,
                }
            }

            /// Creates the identity similarity transform.
            pub fn identity() -> Self {
                Self::from_parts([c(0.0); $N], $Rotation::identity(), c(0.0))
            }

            /// Translation as a column vector.
            pub fn translation(self) -> RealMatrix<'p, S> {
                self.translation.into_iter().collect()
            }

            /// Rotation.
            pub fn rotation(self) -> $Rotation<'p, S> {
                self.rotation
            }

            /// Natural logarithm of the scale.
            pub fn log_scale(self) -> Real<'p, S> {
                self.log_scale
            }

            /// Scale.
            pub fn scale(self) -> Real<'p, S> {
                self.log_scale.exp()
            }

            /// Sets the similarity transform's value.
            ///
            /// # Panics
            ///
            /// Panics if `translation` has the wrong shape, `scale` isn't
            /// positive, or this isn't a decision variable or parameter.
            #[track_caller]
            pub fn set_value<'q>(
                self,
                translation: impl Into<RealMatrix<'q, S>>,
                rotation: $RotationValue,
                scale: S,
            ) {
                assert!(scale > S::ZERO, "scale must be positive, got {scale}");
                let values: Vector<'q, S, $N> = elements(translation, "translation");
                for (x, value) in self.translation.into_iter().zip(values) {
                    x.set_leaf_value(value.value());
                }
                self.rotation.set_value(rotation);
                self.log_scale.set_leaf_value(scale.ln());
            }

            /// Returns the inverse similarity transform, which maps points in the
            /// parent frame to this transform's frame.
            pub fn inverse(self) -> Self {
                let rotation = self.rotation.inverse();
                let log_scale = -self.log_scale;
                Self::from_parts(
                    scale(rotation.rotate(self.translation), -log_scale.exp()),
                    rotation,
                    log_scale,
                )
            }

            /// Returns `other⁻¹ * self`, this similarity transform in `other`'s
            /// frame.
            ///
            /// It's often used as the error between a similarity transform and a
            /// reference.
            pub fn relative_to(self, other: Self) -> Self {
                other.inverse() * self
            }

            /// Homogeneous transformation matrix.
            pub fn to_matrix(self) -> RealMatrix<'p, S> {
                homogeneous(
                    &(self.rotation.to_matrix() * self.scale()),
                    &self.translation,
                )
            }

            fn transform(self, p: Vector<'p, S, $N>) -> Vector<'p, S, $N> {
                add(
                    scale(self.rotation.rotate(p), self.scale()),
                    self.translation,
                )
            }
        }

        impl<'p, S: Scalar, V: Into<RealMatrix<'p, S>>> Mul<V> for $Similarity<'p, S> {
            type Output = RealMatrix<'p, S>;

            /// Transforms a point, which is a column vector.
            ///
            /// # Panics
            ///
            /// Panics if the point has the wrong shape.
            #[track_caller]
            fn mul(self, rhs: V) -> RealMatrix<'p, S> {
                self.transform(elements(rhs, "point")).into_iter().collect()
            }
        }

        impl<'p, S: Scalar> Mul for $Similarity<'p, S> {
            type Output = Self;

            /// Composes two similarity transforms.
            #[track_caller]
            fn mul(self, rhs: Self) -> Self {
                Self::from_parts(
                    self.transform(rhs.translation),
                    self.rotation * rhs.rotation,
                    self.log_scale + rhs.log_scale,
                )
            }
        }

        impl<'p, S: Scalar> ManifoldPoint<'p, S> for $Similarity<'p, S> {
            fn tangent_displacement(&self) -> RealMatrix<'p, S> {
                displacement(&self.translation)
                    .chain(self.rotation.tangent_displacement())
                    .chain(displacement(&[self.log_scale]))
                    .collect()
            }

            fn tangent_variables(&self) -> RealMatrix<'p, S> {
                self.translation
                    .into_iter()
                    .chain(self.rotation.tangent_variables())
                    .chain([self.log_scale])
                    .collect()
            }
        }

        impl<'p, S: Scalar> Residuals<'p, S> for $Similarity<'p, S> {
            #[track_caller]
            fn residuals(&self, rhs: &Self) -> Vec<Real<'p, S>> {
                let mut residuals = sub(self.translation, rhs.translation).to_vec();
                residuals.extend(self.rotation.residuals(&rhs.rotation));
                residuals.push(self.log_scale - rhs.log_scale);
                residuals
            }
        }
    };
}

/// 2D similarity transform in Sim(2).
///
/// A similarity transform is a translation t, a rotation R, and a scale s > 0. It
/// maps a point p in its own frame to sRp + t in the parent frame.
///
/// The scale is stored as its logarithm σ = ln s, so s = exp(σ) is positive for
/// every value of σ.
///
/// Similarity transforms are created by
/// [`Problem::similarity2_decision_variable`](crate::Problem::similarity2_decision_variable)
/// and from a translation, a [`Rotation2`], and a log scale with
/// [`new`](Self::new).
///
/// `similarity * p` transforms a 2×1 point, and `a * b` transforms by `b`, then
/// by `a`.
#[derive(Clone, Copy, Debug)]
pub struct Similarity2<'p, S: Scalar> {
    translation: Vector<'p, S, 2>,
    rotation: Rotation2<'p, S>,
    log_scale: Real<'p, S>,
}

similarity!(Similarity2, Rotation2, 2, S);

impl<'p, S: Scalar> Similarity2<'p, S> {
    /// Returns the similarity twist that moves from the identity to this
    /// similarity transform.
    ///
    /// This is the inverse of [`SimilarityTwist2::exp`], and the logarithm map of
    /// Sim(2). The twist's angular part is in (−π, π].
    pub fn log(self) -> SimilarityTwist2<'p, S> {
        // With λ = σ + iθ, the translation is f(λ)ρ as complex numbers, where
        // f(λ) = (e^λ − 1)/λ, so the linear part is ρ = t/f
        let θ = self.rotation.angle();
        let (f_re, f_im) = complex_expm1_over_x(self.log_scale, θ);
        let [x, y] = self.translation;
        let f_sq = f_re * f_re + f_im * f_im;
        SimilarityTwist2([
            (x * f_re + y * f_im) / f_sq,
            (y * f_re - x * f_im) / f_sq,
            θ,
            self.log_scale,
        ])
    }
}

/// 3D similarity transform in Sim(3).
///
/// A similarity transform is a translation t, a rotation R, and a scale s > 0. It
/// maps a point p in its own frame to sRp + t in the parent frame.
///
/// The scale is stored as its logarithm σ = ln s, so s = exp(σ) is positive for
/// every value of σ.
///
/// Similarity transforms are created by
/// [`Problem::similarity3_decision_variable`](crate::Problem::similarity3_decision_variable)
/// and from a translation, a [`Rotation3`], and a log scale with
/// [`new`](Self::new).
///
/// `similarity * p` transforms a 3×1 point, and `a * b` transforms by `b`, then
/// by `a`.
#[derive(Clone, Copy, Debug)]
pub struct Similarity3<'p, S: Scalar> {
    translation: Vector<'p, S, 3>,
    rotation: Rotation3<'p, S>,
    log_scale: Real<'p, S>,
}

similarity!(Similarity3, Rotation3, 3, UnitQuaternion<S>);

impl<'p, S: Scalar> Similarity3<'p, S> {
    /// Returns the similarity twist that moves from the identity to this
    /// similarity transform.
    ///
    /// This is the inverse of [`SimilarityTwist3::exp`], and the logarithm map of
    /// Sim(3). The twist's angular part is [`Rotation3::to_vector`] of the
    /// rotation, whose angle is in [0, π].
    pub fn log(self) -> SimilarityTwist3<'p, S> {
        // The translation is Wρ, where W = A I + BΦ + CΦ² and Φ is the cross
        // product matrix of the rotation vector φ. W scales the axis φ by A and
        // multiplies the plane perpendicular to it by f = A − θ²C + iθB as a
        // complex number, so
        //
        //   W⁻¹ = I/A − B/|f|² Φ + (B² − Re(f) C)/(A|f|²) Φ²
        let φ = self.rotation.log();
        let s = squared_norm(&φ);
        let [a, b, k] = w_coeffs(self.log_scale, s);
        let re_f = a - s * k;
        let f_sq = re_f * re_f + s * b * b;
        SimilarityTwist3::from_parts(
            axis_polynomial(
                φ,
                c::<S>(1.0) / a,
                -b / f_sq,
                (b * b - re_f * k) / (a * f_sq),
                self.translation,
            ),
            φ,
            self.log_scale,
        )
    }
}

/// Returns the coefficients A, B, and C of W = A I + BΦ + CΦ², which maps the
/// linear part of a 3D similarity twist to its translation.
///
/// Φ is the cross product matrix of the rotation vector φ, σ is the log scale,
/// and s = θ² = ‖φ‖².
pub(crate) fn w_coeffs<'p, S: Scalar>(σ: Real<'p, S>, s: Real<'p, S>) -> [Real<'p, S>; 3] {
    let zero = c(0.0);
    let one = c(1.0);

    let a = expm1_over_x(σ);

    // Both branches are evaluated, and an unselected branch's infinite partial
    // derivatives would turn its zero adjoint into NaN, so each branch gets a
    // safe constant input when it's not selected
    let λ_sq = σ * σ + s;
    let select = |series_value, closed_form_value| {
        if_else(
            Condition::Less,
            λ_sq,
            S::ONE,
            series_value,
            closed_form_value,
        )
    };

    // With λ = σ + iθ and λⁿ = pₙ + iqₙ, the series are
    //
    //   B = Σₙ Qₙ/(n + 1)!, Qₙ = qₙ/θ
    //   C = Σₙ Pₙ/(n + 1)!, Pₙ = (σⁿ − pₙ)/θ²
    //
    // λⁿ⁺¹ = λλⁿ gives Qₙ₊₁ = σQₙ + pₙ and Pₙ₊₁ = σPₙ + Qₙ, with
    // pₙ = σⁿ − θ²Pₙ, so no term divides by θ.
    let series_σ = select(σ, zero);
    let series_s = select(s, zero);
    let (mut series_b, mut series_c) = (zero, zero);
    let (mut σ_n, mut q_n, mut p_n) = (one, zero, zero);
    let mut factorial = 1.0;
    for n in 0..20 {
        factorial *= (n + 1) as f64;
        series_b += q_n / c(factorial);
        series_c += p_n / c(factorial);

        let re = σ_n - series_s * p_n;
        p_n = series_σ * p_n + q_n;
        q_n = series_σ * q_n + re;
        σ_n *= series_σ;
    }

    // The closed forms use C = (A − Re f)/θ² for θ² ≥ σ² and
    //
    //   C = (e^σσ²(1 − cos θ)/θ² + e^σ − 1 − σe^σ sin θ/θ)/(σ(σ² + θ²))
    //
    // otherwise, where f = (e^λ − 1)/λ, so neither divides by a small θ² or σ.
    let closed_σ = select(one, σ);
    let closed_s = select(one, s);
    let e = closed_σ.exp();
    let σ_sq = closed_σ * closed_σ;
    let l = σ_sq + closed_s;
    let sin_θ_over_θ = sin_over_theta(closed_s);
    let c_2 = one_minus_cos_over_theta_sq(closed_s);
    let cos_θ = one - closed_s * c_2;
    let closed_b = (e * sin_θ_over_θ * closed_σ - e * cos_θ + one) / l;

    let select_c = |σ_form, θ_form| if_else(Condition::Less, closed_s, σ_sq, σ_form, θ_form);
    let re_f = ((e * cos_θ - one) * closed_σ + e * closed_s * sin_θ_over_θ) / l;
    let θ_form_c = (a - re_f) / select_c(one, closed_s);
    let σ_form_c =
        (e * σ_sq * c_2 + e - one - closed_σ * e * sin_θ_over_θ) / (select_c(closed_σ, one) * l);

    [
        a,
        select(series_b, closed_b),
        select(series_c, select_c(σ_form_c, θ_form_c)),
    ]
}
