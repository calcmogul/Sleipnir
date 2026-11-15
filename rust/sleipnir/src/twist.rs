// Copyright (c) Sleipnir contributors

//! Twists and similarity twists.

use std::ops::{Add, Mul, Neg, Sub};

use crate::constraints::Residuals;
use crate::geometry::{Vector, add, c, cross3, elements, scale, squared_norm, sub};
use crate::similarity::w_coeffs;
use crate::trig_series::{
    complex_expm1_over_x, one_minus_cos_over_theta_sq, sin_over_theta,
    theta_minus_sin_over_theta_cubed,
};
use crate::{
    Pose2, Pose3, Real, RealMatrix, Rotation2, Rotation3, Scalar, Similarity2, Similarity3,
};

/// Implements a twist's vector space operations and equality.
macro_rules! twist_ops {
    ($Twist:ident) => {
        impl<'p, S: Scalar> Add for $Twist<'p, S> {
            type Output = Self;

            #[track_caller]
            fn add(self, rhs: Self) -> Self {
                Self(add(self.0, rhs.0))
            }
        }

        impl<'p, S: Scalar> Sub for $Twist<'p, S> {
            type Output = Self;

            #[track_caller]
            fn sub(self, rhs: Self) -> Self {
                Self(sub(self.0, rhs.0))
            }
        }

        impl<S: Scalar> Neg for $Twist<'_, S> {
            type Output = Self;

            fn neg(self) -> Self {
                Self(self.0.map(|x| -x))
            }
        }

        impl<'p, S: Scalar> Mul<Real<'p, S>> for $Twist<'p, S> {
            type Output = Self;

            #[track_caller]
            fn mul(self, rhs: Real<'p, S>) -> Self {
                Self(scale(self.0, rhs))
            }
        }

        impl<S: Scalar> Mul<S> for $Twist<'_, S> {
            type Output = Self;

            fn mul(self, rhs: S) -> Self {
                Self(scale(self.0, rhs.into()))
            }
        }

        impl<'p, S: Scalar> Mul<$Twist<'p, S>> for Real<'p, S> {
            type Output = $Twist<'p, S>;

            #[track_caller]
            fn mul(self, rhs: $Twist<'p, S>) -> $Twist<'p, S> {
                rhs * self
            }
        }

        impl<'p> Mul<$Twist<'p, f32>> for f32 {
            type Output = $Twist<'p, f32>;

            fn mul(self, rhs: $Twist<'p, f32>) -> $Twist<'p, f32> {
                rhs * self
            }
        }

        impl<'p> Mul<$Twist<'p, f64>> for f64 {
            type Output = $Twist<'p, f64>;

            fn mul(self, rhs: $Twist<'p, f64>) -> $Twist<'p, f64> {
                rhs * self
            }
        }

        impl<'p, S: Scalar> Residuals<'p, S> for $Twist<'p, S> {
            #[track_caller]
            fn residuals(&self, rhs: &Self) -> Vec<Real<'p, S>> {
                sub(self.0, rhs.0).to_vec()
            }
        }
    };
}

/// 2D twist.
///
/// A twist is a velocity, or the change in pose from moving at a constant
/// velocity for some time. It has a linear part (dx, dy) and an angular part dθ.
///
/// [`exp`](Self::exp) treats the twist as a change in pose with dθ in radians. It
/// returns the pose reached by moving from the identity along an arc of constant
/// curvature. [`Pose2::log`] is its inverse.
///
/// `pose * twist.exp()` applies the twist intrinsically, in the pose's own frame.
/// `twist.exp() * pose` applies it extrinsically, in the world frame.
///
/// To integrate a constant velocity, with its angular part in rad/s, multiply it
/// by a duration first: `pose * (velocity * dt).exp()`.
#[derive(Clone, Copy, Debug)]
pub struct Twist2<'p, S: Scalar>(pub(crate) Vector<'p, S, 3>);

twist_ops!(Twist2);

impl<'p, S: Scalar> Twist2<'p, S> {
    /// Creates a twist from its 2×1 linear part (dx, dy) and angular part dθ.
    ///
    /// # Panics
    ///
    /// Panics if `linear` isn't 2×1.
    #[track_caller]
    pub fn new(linear: impl Into<RealMatrix<'p, S>>, angular: impl Into<Real<'p, S>>) -> Self {
        let [x, y] = elements(linear, "linear part");
        Self([x, y, angular.into()])
    }

    /// 2×1 linear part (dx, dy).
    pub fn linear(self) -> RealMatrix<'p, S> {
        self.0[..2].iter().copied().collect()
    }

    /// Angular part dθ.
    pub fn angular(self) -> Real<'p, S> {
        self.0[2]
    }

    /// Returns the pose reached by moving along this twist from the identity.
    ///
    /// This is the exponential map of SE(2). Its value and derivatives are
    /// accurate for all twists, including those with zero angular part.
    pub fn exp(self) -> Pose2<'p, S> {
        // With ρ = the linear part and θ = the angular part, the translation is
        // Vρ, where
        //
        //   V = [A  −B]
        //       [B   A]
        //
        // A = sin θ/θ, and B = (1 − cos θ)/θ
        let [x, y, θ] = self.0;
        let θ_sq = θ * θ;
        let a = sin_over_theta(θ_sq);
        let b = θ * one_minus_cos_over_theta_sq(θ_sq);
        Pose2::from_parts([a * x - b * y, b * x + a * y], Rotation2::new(θ))
    }
}

/// 3D twist.
///
/// A twist is a velocity, or the change in pose from moving at a constant
/// velocity for some time. It has a linear part (dx, dy, dz) and an angular part
/// (rx, ry, rz). The angular part is a rotation vector.
///
/// [`exp`](Self::exp) treats the twist as a change in pose with its angular part
/// in radians. It returns the pose reached by moving from the identity along a
/// screw motion. [`Pose3::log`] is its inverse.
///
/// `pose * twist.exp()` applies the twist intrinsically, in the pose's own frame.
/// `twist.exp() * pose` applies it extrinsically, in the world frame.
///
/// To integrate a constant velocity, with its angular part in rad/s, multiply it
/// by a duration first: `pose * (velocity * dt).exp()`.
#[derive(Clone, Copy, Debug)]
pub struct Twist3<'p, S: Scalar>(pub(crate) Vector<'p, S, 6>);

twist_ops!(Twist3);

impl<'p, S: Scalar> Twist3<'p, S> {
    /// Creates a twist from its 3×1 linear part (dx, dy, dz) and 3×1 angular
    /// part (rx, ry, rz).
    ///
    /// # Panics
    ///
    /// Panics if `linear` or `angular` isn't 3×1.
    #[track_caller]
    pub fn new(
        linear: impl Into<RealMatrix<'p, S>>,
        angular: impl Into<RealMatrix<'p, S>>,
    ) -> Self {
        Self::from_parts(
            elements(linear, "linear part"),
            elements(angular, "angular part"),
        )
    }

    pub(crate) fn from_parts([x, y, z]: Vector<'p, S, 3>, [rx, ry, rz]: Vector<'p, S, 3>) -> Self {
        Self([x, y, z, rx, ry, rz])
    }

    /// Linear and angular parts.
    pub(crate) fn parts(self) -> (Vector<'p, S, 3>, Vector<'p, S, 3>) {
        let [x, y, z, rx, ry, rz] = self.0;
        ([x, y, z], [rx, ry, rz])
    }

    /// 3×1 linear part (dx, dy, dz).
    pub fn linear(self) -> RealMatrix<'p, S> {
        self.parts().0.into_iter().collect()
    }

    /// 3×1 angular part (rx, ry, rz).
    pub fn angular(self) -> RealMatrix<'p, S> {
        self.parts().1.into_iter().collect()
    }

    /// Returns the pose reached by moving along this twist from the identity.
    ///
    /// This is the exponential map of SE(3). Its value and derivatives are
    /// accurate for all twists, including those with zero angular part.
    pub fn exp(self) -> Pose3<'p, S> {
        // With ρ = the linear part, φ = the angular part, θ = ‖φ‖, and Φ = the
        // cross product matrix of φ, the translation is Vρ, where
        //
        //   V = I + (1 − cos θ)/θ² Φ + (θ − sin θ)/θ³ Φ²
        let (ρ, φ) = self.parts();
        let θ_sq = squared_norm(&φ);
        let translation = axis_polynomial(
            φ,
            c(1.0),
            one_minus_cos_over_theta_sq(θ_sq),
            theta_minus_sin_over_theta_cubed(θ_sq),
            ρ,
        );
        Pose3::from_parts(translation, Rotation3::exp(φ))
    }
}

/// Returns (k₀I + k₁Φ + k₂Φ²)v, where Φ is the cross product matrix of φ.
pub(crate) fn axis_polynomial<'p, S: Scalar>(
    φ: Vector<'p, S, 3>,
    k_0: Real<'p, S>,
    k_1: Real<'p, S>,
    k_2: Real<'p, S>,
    v: Vector<'p, S, 3>,
) -> Vector<'p, S, 3> {
    let φ_v = cross3(φ, v);
    let φ_φ_v = cross3(φ, φ_v);
    add(add(scale(v, k_0), scale(φ_v, k_1)), scale(φ_φ_v, k_2))
}

/// 2D similarity twist.
///
/// A similarity twist is a velocity and log-scale rate, or the change in
/// similarity transform from moving at constant rates for some time. It has a
/// linear part (dx, dy), an angular part dθ, and a log-scale part dσ.
///
/// [`exp`](Self::exp) treats the similarity twist as a change in similarity
/// transform with dθ in radians. It returns the similarity transform reached by
/// moving along the twist from the identity. [`Similarity2::log`] is its inverse.
///
/// `similarity * twist.exp()` applies the twist intrinsically, in the transform's
/// own frame. `twist.exp() * similarity` applies it extrinsically, in the world
/// frame.
///
/// To integrate a constant velocity and log-scale rate, with the angular part in
/// rad/s, multiply them by a duration first:
/// `similarity * (velocity * dt).exp()`.
#[derive(Clone, Copy, Debug)]
pub struct SimilarityTwist2<'p, S: Scalar>(pub(crate) Vector<'p, S, 4>);

twist_ops!(SimilarityTwist2);

impl<'p, S: Scalar> SimilarityTwist2<'p, S> {
    /// Creates a similarity twist from its 2×1 linear part (dx, dy), angular
    /// part dθ, and log-scale part dσ.
    ///
    /// # Panics
    ///
    /// Panics if `linear` isn't 2×1.
    #[track_caller]
    pub fn new(
        linear: impl Into<RealMatrix<'p, S>>,
        angular: impl Into<Real<'p, S>>,
        log_scale: impl Into<Real<'p, S>>,
    ) -> Self {
        let [x, y] = elements(linear, "linear part");
        Self([x, y, angular.into(), log_scale.into()])
    }

    /// 2×1 linear part (dx, dy).
    pub fn linear(self) -> RealMatrix<'p, S> {
        self.0[..2].iter().copied().collect()
    }

    /// Angular part dθ.
    pub fn angular(self) -> Real<'p, S> {
        self.0[2]
    }

    /// Log-scale part dσ.
    pub fn log_scale(self) -> Real<'p, S> {
        self.0[3]
    }

    /// Returns the similarity transform reached by moving along this twist from
    /// the identity.
    ///
    /// This is the exponential map of Sim(2). Its value and derivatives are
    /// accurate for all twists, including those with zero angular or log-scale
    /// parts.
    pub fn exp(self) -> Similarity2<'p, S> {
        // With λ = σ + iθ, the translation is f(λ)ρ as complex numbers, where
        // f(λ) = (e^λ − 1)/λ
        let [x, y, θ, σ] = self.0;
        let (f_re, f_im) = complex_expm1_over_x(σ, θ);
        Similarity2::from_parts(
            [f_re * x - f_im * y, f_re * y + f_im * x],
            Rotation2::new(θ),
            σ,
        )
    }
}

/// 3D similarity twist.
///
/// A similarity twist is a velocity and log-scale rate, or the change in
/// similarity transform from moving at constant rates for some time. It has a
/// linear part (dx, dy, dz), an angular part (rx, ry, rz), and a log-scale part
/// dσ. The angular part is a rotation vector.
///
/// [`exp`](Self::exp) treats the similarity twist as a change in similarity
/// transform with its angular part in radians. It returns the similarity
/// transform reached by moving along the twist from the identity.
/// [`Similarity3::log`] is its inverse.
///
/// `similarity * twist.exp()` applies the twist intrinsically, in the transform's
/// own frame. `twist.exp() * similarity` applies it extrinsically, in the world
/// frame.
///
/// To integrate a constant velocity and log-scale rate, with the angular part in
/// rad/s, multiply them by a duration first:
/// `similarity * (velocity * dt).exp()`.
#[derive(Clone, Copy, Debug)]
pub struct SimilarityTwist3<'p, S: Scalar>(pub(crate) Vector<'p, S, 7>);

twist_ops!(SimilarityTwist3);

impl<'p, S: Scalar> SimilarityTwist3<'p, S> {
    /// Creates a similarity twist from its 3×1 linear part (dx, dy, dz), 3×1
    /// angular part (rx, ry, rz), and log-scale part dσ.
    ///
    /// # Panics
    ///
    /// Panics if `linear` or `angular` isn't 3×1.
    #[track_caller]
    pub fn new(
        linear: impl Into<RealMatrix<'p, S>>,
        angular: impl Into<RealMatrix<'p, S>>,
        log_scale: impl Into<Real<'p, S>>,
    ) -> Self {
        Self::from_parts(
            elements(linear, "linear part"),
            elements(angular, "angular part"),
            log_scale.into(),
        )
    }

    pub(crate) fn from_parts(
        [x, y, z]: Vector<'p, S, 3>,
        [rx, ry, rz]: Vector<'p, S, 3>,
        σ: Real<'p, S>,
    ) -> Self {
        Self([x, y, z, rx, ry, rz, σ])
    }

    /// 3×1 linear part (dx, dy, dz).
    pub fn linear(self) -> RealMatrix<'p, S> {
        self.0[..3].iter().copied().collect()
    }

    /// 3×1 angular part (rx, ry, rz).
    pub fn angular(self) -> RealMatrix<'p, S> {
        self.0[3..6].iter().copied().collect()
    }

    /// Log-scale part dσ.
    pub fn log_scale(self) -> Real<'p, S> {
        self.0[6]
    }

    /// Returns the similarity transform reached by moving along this twist from
    /// the identity.
    ///
    /// This is the exponential map of Sim(3). Its value and derivatives are
    /// accurate for all twists, including those with zero angular or log-scale
    /// parts.
    pub fn exp(self) -> Similarity3<'p, S> {
        // With ρ = the linear part, φ = the angular part, and Φ = the cross
        // product matrix of φ, the translation is Wρ, where W = A I + BΦ + CΦ²
        let [x, y, z, rx, ry, rz, σ] = self.0;
        let φ = [rx, ry, rz];
        let [a, b, k] = w_coeffs(σ, squared_norm(&φ));
        Similarity3::from_parts(axis_polynomial(φ, a, b, k, [x, y, z]), Rotation3::exp(φ), σ)
    }
}
