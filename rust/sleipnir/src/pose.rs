// Copyright (c) Sleipnir contributors

//! 2D and 3D poses.

use std::ops::Mul;

use nalgebra::UnitQuaternion;

use crate::constraints::Residuals;
use crate::geometry::{Vector, add, c, displacement, elements, homogeneous, squared_norm, sub};
use crate::trig_series::{
    half_theta_cot_half_theta, one_minus_half_theta_cot_half_theta_over_theta_sq,
};
use crate::twist::axis_polynomial;
use crate::{ManifoldPoint, Real, RealMatrix, Rotation2, Rotation3, Scalar, Twist2, Twist3};

/// Implements everything about a pose that doesn't depend on its dimension.
macro_rules! pose {
    ($Pose:ident, $Rotation:ident, $N:literal, $RotationValue:ty) => {
        impl<'p, S: Scalar> $Pose<'p, S> {
            /// Creates a pose from a translation, which is a column vector, and
            /// a rotation.
            ///
            /// # Panics
            ///
            /// Panics if `translation` has the wrong shape.
            #[track_caller]
            pub fn new(
                translation: impl Into<RealMatrix<'p, S>>,
                rotation: $Rotation<'p, S>,
            ) -> Self {
                Self::from_parts(elements(translation, "translation"), rotation)
            }

            pub(crate) fn from_parts(
                translation: Vector<'p, S, $N>,
                rotation: $Rotation<'p, S>,
            ) -> Self {
                Self {
                    translation,
                    rotation,
                }
            }

            /// Creates the identity pose.
            pub fn identity() -> Self {
                Self::from_parts([c(0.0); $N], $Rotation::identity())
            }

            /// Translation as a column vector.
            pub fn translation(self) -> RealMatrix<'p, S> {
                self.translation.into_iter().collect()
            }

            /// Rotation.
            pub fn rotation(self) -> $Rotation<'p, S> {
                self.rotation
            }

            /// Sets the pose's value.
            ///
            /// # Panics
            ///
            /// Panics if `translation` has the wrong shape, or this isn't a
            /// decision variable or parameter.
            #[track_caller]
            pub fn set_value<'q>(
                self,
                translation: impl Into<RealMatrix<'q, S>>,
                rotation: $RotationValue,
            ) {
                let values: Vector<'q, S, $N> = elements(translation, "translation");
                for (x, value) in self.translation.into_iter().zip(values) {
                    x.set_leaf_value(value.value());
                }
                self.rotation.set_value(rotation);
            }

            /// Returns the inverse pose, which maps points in the parent frame
            /// to this pose's frame.
            pub fn inverse(self) -> Self {
                let rotation = self.rotation.inverse();
                Self::from_parts(rotation.rotate(self.translation).map(|x| -x), rotation)
            }

            /// Returns `other⁻¹ * self`, this pose in `other`'s frame.
            ///
            /// It's often used as the error between a pose and a reference.
            pub fn relative_to(self, other: Self) -> Self {
                other.inverse() * self
            }

            /// Homogeneous transformation matrix.
            pub fn to_matrix(self) -> RealMatrix<'p, S> {
                homogeneous(&self.rotation.to_matrix(), &self.translation)
            }

            fn transform(self, p: Vector<'p, S, $N>) -> Vector<'p, S, $N> {
                add(self.rotation.rotate(p), self.translation)
            }
        }

        impl<'p, S: Scalar, V: Into<RealMatrix<'p, S>>> Mul<V> for $Pose<'p, S> {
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

        impl<'p, S: Scalar> Mul for $Pose<'p, S> {
            type Output = Self;

            /// Composes two poses.
            #[track_caller]
            fn mul(self, rhs: Self) -> Self {
                Self::from_parts(
                    self.transform(rhs.translation),
                    self.rotation * rhs.rotation,
                )
            }
        }

        impl<'p, S: Scalar> ManifoldPoint<'p, S> for $Pose<'p, S> {
            fn tangent_displacement(&self) -> RealMatrix<'p, S> {
                displacement(&self.translation)
                    .chain(self.rotation.tangent_displacement())
                    .collect()
            }

            fn tangent_variables(&self) -> RealMatrix<'p, S> {
                self.translation
                    .into_iter()
                    .chain(self.rotation.tangent_variables())
                    .collect()
            }
        }

        impl<'p, S: Scalar> Residuals<'p, S> for $Pose<'p, S> {
            #[track_caller]
            fn residuals(&self, rhs: &Self) -> Vec<Real<'p, S>> {
                let mut residuals = sub(self.translation, rhs.translation).to_vec();
                residuals.extend(self.rotation.residuals(&rhs.rotation));
                residuals
            }
        }
    };
}

/// 2D pose, which represents a rigid transform in SE(2).
///
/// A pose is a translation t and a rotation R. It maps a point p in its own frame
/// to Rp + t in the parent frame.
///
/// Poses are created by
/// [`Problem::pose2_decision_variable`](crate::Problem::pose2_decision_variable)
/// and from a translation and a [`Rotation2`] with [`new`](Self::new).
///
/// `pose * p` transforms a 2×1 point. `a * b` transforms by `b`, then by `a`. If
/// `b` is a pose in `a`'s frame, `a * b` is that pose in `a`'s parent frame.
///
/// ```
/// use sleipnir::{Options, Pose2, Problem, Rotation2};
///
/// // Pose that best maps body-frame points to their measured positions
/// let expected = Pose2::new([[1.0], [2.0]], Rotation2::new(0.5));
///
/// let problem: Problem = Problem::new();
/// let pose = problem.pose2_decision_variable();
/// problem.minimize(
///     [[[1.0], [0.0]], [[0.0], [1.0]]]
///         .into_iter()
///         .map(|p| (pose * p - expected * p).squared_norm())
///         .sum(),
/// );
/// problem.solve(&Options::default()).unwrap();
///
/// assert!((pose.translation()[1].value() - 2.0).abs() < 1e-6);
/// assert!((pose.rotation().value() - 0.5).abs() < 1e-6);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Pose2<'p, S: Scalar> {
    translation: Vector<'p, S, 2>,
    rotation: Rotation2<'p, S>,
}

pose!(Pose2, Rotation2, 2, S);

impl<'p, S: Scalar> Pose2<'p, S> {
    /// Returns the twist that moves from the identity to this pose.
    ///
    /// This is the inverse of [`Twist2::exp`], and the logarithm map of SE(2).
    /// The twist's angular part is in (−π, π].
    pub fn log(self) -> Twist2<'p, S> {
        // With θ = the rotation's angle, the linear part is V⁻¹t, where
        //
        //   V⁻¹ = [ α   θ/2]
        //         [−θ/2  α ]
        //
        // and α = (θ/2) cot(θ/2)
        let θ = self.rotation.angle();
        let half_θ = θ * c(0.5);
        let α = half_theta_cot_half_theta(θ * θ);
        let [x, y] = self.translation;
        Twist2([α * x + half_θ * y, α * y - half_θ * x, θ])
    }
}

/// 3D pose, which represents a rigid transform in SE(3).
///
/// A pose is a translation t and a rotation R. It maps a point p in its own frame
/// to Rp + t in the parent frame.
///
/// Poses are created by
/// [`Problem::pose3_decision_variable`](crate::Problem::pose3_decision_variable)
/// and from a translation and a [`Rotation3`] with [`new`](Self::new).
///
/// `pose * p` transforms a 3×1 point. `a * b` transforms by `b`, then by `a`. If
/// `b` is a pose in `a`'s frame, `a * b` is that pose in `a`'s parent frame.
#[derive(Clone, Copy, Debug)]
pub struct Pose3<'p, S: Scalar> {
    translation: Vector<'p, S, 3>,
    rotation: Rotation3<'p, S>,
}

pose!(Pose3, Rotation3, 3, UnitQuaternion<S>);

impl<'p, S: Scalar> Pose3<'p, S> {
    /// Returns the twist that moves from the identity to this pose.
    ///
    /// This is the inverse of [`Twist3::exp`], and the logarithm map of SE(3).
    /// The twist's angular part is [`Rotation3::to_vector`] of the rotation,
    /// whose angle is in [0, π].
    pub fn log(self) -> Twist3<'p, S> {
        // With φ = the rotation vector, θ = ‖φ‖, and Φ = the cross product
        // matrix of φ, the linear part is V⁻¹t, where
        //
        //   V⁻¹ = I − Φ/2 + (1 − (θ/2) cot(θ/2))/θ² Φ²
        let φ = self.rotation.log();
        let k_2 = one_minus_half_theta_cot_half_theta_over_theta_sq(squared_norm(&φ));
        Twist3::from_parts(
            axis_polynomial(φ, c(1.0), c(-0.5), k_2, self.translation),
            φ,
        )
    }
}
