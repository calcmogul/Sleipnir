// Copyright (c) Sleipnir contributors

//! 2D and 3D rotations.

use std::ops::Mul;

use nalgebra::{Quaternion, UnitQuaternion};

use crate::constraints::Residuals;
use crate::geometry::{Vector, add, c, cross3, elements, scale, squared_norm};
use crate::manifold::{hamilton_product, normalized};
use crate::trig_series::{atan2_over_norm, cos_of_sqrt, sin_over_theta};
use crate::{
    Condition, ManifoldPoint, ManifoldVariable, Real, RealMatrix, Scalar, UnitVector, if_else,
};

/// Leaves of a manifold decision variable or parameter with N elements and D
/// degrees of freedom.
#[derive(Clone, Copy, Debug)]
struct Leaves<'p, S: Scalar, const N: usize, const D: usize> {
    /// Ambient coordinates, which hold the point's value.
    x: Vector<'p, S, N>,
    /// Tangent variables.
    p: Vector<'p, S, D>,
}

impl<'p, S: Scalar, const N: usize, const D: usize> Leaves<'p, S, N, D> {
    fn new(variable: &ManifoldVariable<'p, S>) -> Self {
        let (x, p) = (variable.ambient_coordinates(), variable.tangent_variables());
        Self {
            x: std::array::from_fn(|i| x[i]),
            p: std::array::from_fn(|i| p[i]),
        }
    }
}

/// 2D rotation.
///
/// The rotation by θ is stored as the unit complex number cos θ + i sin θ, so it
/// has no discontinuity at ±π.
///
/// Rotations are created by
/// [`Problem::rotation2_decision_variable`](crate::Problem::rotation2_decision_variable),
/// which keeps them unit-length during the solve, from angles with
/// [`new`](Self::new), and by composition and inversion.
///
/// `a * b` rotates by `b`, then by `a`. `r * v` rotates a 2×1 vector or
/// [`UnitVector`].
///
/// ```
/// use std::f64::consts::FRAC_PI_2;
///
/// use sleipnir::Rotation2;
///
/// let r = Rotation2::new(FRAC_PI_2);
/// let v = r * [[1.0], [0.0]];
/// assert!((v[1].value() - 1.0).abs() < 1e-12);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Rotation2<'p, S: Scalar> {
    cos: Real<'p, S>,
    sin: Real<'p, S>,
    /// Leaves of the decision variable or parameter, if the rotation is one.
    leaves: Option<Leaves<'p, S, 2, 1>>,
}

impl<'p, S: Scalar> Rotation2<'p, S> {
    /// Creates a rotation from an angle in radians.
    pub fn new(angle: impl Into<Real<'p, S>>) -> Self {
        let angle = angle.into();
        Self::from_unit(angle.cos(), angle.sin())
    }

    /// Creates the identity rotation.
    pub fn identity() -> Self {
        Self::from_unit(c(1.0), c(0.0))
    }

    /// Wraps a complex number that's already unit-length.
    fn from_unit(cos: Real<'p, S>, sin: Real<'p, S>) -> Self {
        Self {
            cos,
            sin,
            leaves: None,
        }
    }

    pub(crate) fn from_variable(variable: &ManifoldVariable<'p, S>) -> Self {
        let z = variable.expression();
        Self {
            cos: z[0],
            sin: z[1],
            leaves: Some(Leaves::new(variable)),
        }
    }

    /// Cosine of the rotation's angle.
    pub fn cos(self) -> Real<'p, S> {
        self.cos
    }

    /// Sine of the rotation's angle.
    pub fn sin(self) -> Real<'p, S> {
        self.sin
    }

    /// Angle in radians, in (−π, π].
    ///
    /// It's discontinuous at ±π. For the error between two rotations, use the
    /// angle of one [`relative_to`](Self::relative_to) the other.
    pub fn angle(self) -> Real<'p, S> {
        self.sin.atan2(self.cos)
    }

    /// Returns the value of the angle in radians, in (−π, π].
    pub fn value(self) -> S {
        self.sin.value().atan2(self.cos.value())
    }

    /// Sets the value of the angle in radians.
    ///
    /// # Panics
    ///
    /// Panics if this isn't a decision variable or parameter.
    #[track_caller]
    pub fn set_value(self, angle: S) {
        let [x, y] = self.leaves("set the value of").x;
        x.set_leaf_value(angle.cos());
        y.set_leaf_value(angle.sin());
    }

    #[track_caller]
    fn leaves(self, action: &str) -> Leaves<'p, S, 2, 1> {
        self.leaves.unwrap_or_else(|| {
            panic!("can't {action} a rotation that isn't a decision variable or parameter")
        })
    }

    /// Inverse rotation.
    pub fn inverse(self) -> Self {
        Self::from_unit(self.cos, -self.sin)
    }

    /// Returns `other⁻¹ * self`, the rotation from `other` to this one.
    pub fn relative_to(self, other: Self) -> Self {
        other.inverse() * self
    }

    /// 2×2 rotation matrix.
    pub fn to_matrix(self) -> RealMatrix<'p, S> {
        RealMatrix::from([[self.cos, -self.sin], [self.sin, self.cos]])
    }

    pub(crate) fn rotate(self, v: Vector<'p, S, 2>) -> Vector<'p, S, 2> {
        let Self { cos, sin, .. } = self;
        [cos * v[0] - sin * v[1], sin * v[0] + cos * v[1]]
    }
}

impl<'p, S: Scalar> Mul for Rotation2<'p, S> {
    type Output = Self;

    /// Composes two rotations.
    #[track_caller]
    fn mul(self, rhs: Self) -> Self {
        let [cos, sin] = self.rotate([rhs.cos, rhs.sin]);
        Self::from_unit(cos, sin)
    }
}

impl<'p, S: Scalar> ManifoldPoint<'p, S> for Rotation2<'p, S> {
    fn tangent_displacement(&self) -> RealMatrix<'p, S> {
        // sin(θ − θ̄) matches θ − θ̄ to first order
        self.relative_to(Self::new(self.value())).sin.into()
    }

    fn tangent_variables(&self) -> RealMatrix<'p, S> {
        self.leaves("get the tangent variables of")
            .p
            .into_iter()
            .collect()
    }
}

impl<'p, S: Scalar> Residuals<'p, S> for Rotation2<'p, S> {
    #[track_caller]
    fn residuals(&self, rhs: &Self) -> Vec<Real<'p, S>> {
        vec![self.relative_to(*rhs).angle()]
    }
}

/// 3D rotation.
///
/// The rotation is stored as a unit quaternion with components ordered
/// (w, x, y, z), where w is the scalar part. q and −q represent the same
/// rotation.
///
/// Rotations are created by
/// [`Problem::rotation3_decision_variable`](crate::Problem::rotation3_decision_variable),
/// which keeps them unit-length during the solve, from quaternions and rotation
/// vectors, and by composition and inversion.
///
/// `a * b` rotates by `b`, then by `a`. `r * v` rotates a 3×1 vector or
/// [`UnitVector`].
///
/// A rotation's tangent coordinates are a rotation vector in its own frame.
///
/// ```
/// use nalgebra::{UnitQuaternion, Vector3};
/// use sleipnir::{Options, Problem};
///
/// // Rotation that best aligns two pairs of vectors
/// let expected = UnitQuaternion::from_scaled_axis(Vector3::new(0.1, 0.2, -0.3));
///
/// let problem: Problem = Problem::new();
/// let r = problem.rotation3_decision_variable();
/// problem.minimize(
///     [Vector3::x(), Vector3::y()]
///         .iter()
///         .map(|v| (r * v - &(expected * v)).squared_norm())
///         .sum(),
/// );
/// problem.solve(&Options::default()).unwrap();
///
/// assert!(r.value().angle_to(&expected) < 1e-6);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Rotation3<'p, S: Scalar> {
    /// Quaternion (w, x, y, z).
    q: Vector<'p, S, 4>,
    /// Leaves of the decision variable or parameter, if the rotation is one.
    leaves: Option<Leaves<'p, S, 4, 3>>,
}

/// Returns a quaternion's elements in (w, x, y, z) order.
fn wxyz<S: Scalar>(q: &UnitQuaternion<S>) -> [S; 4] {
    // Users can make UnitQuaternions that aren't exactly unit-length, so
    // normalize to remove the error
    let v = &q.as_ref().coords;
    let q = normalized(&nalgebra::DMatrix::from_column_slice(
        4,
        1,
        &[v[3], v[0], v[1], v[2]],
    ));
    [q[0], q[1], q[2], q[3]]
}

impl<'p, S: Scalar> Rotation3<'p, S> {
    /// Creates the identity rotation.
    pub fn identity() -> Self {
        Self::from_unit([c(1.0), c(0.0), c(0.0), c(0.0)])
    }

    /// Creates a constant rotation from a quaternion.
    pub fn from_quaternion(q: UnitQuaternion<S>) -> Self {
        Self::from_unit(wxyz(&q).map(Into::into))
    }

    /// Creates a rotation from a 3×1 rotation vector (axis times angle in
    /// radians).
    ///
    /// Its value and derivatives are accurate for all rotation vectors,
    /// including zero.
    ///
    /// # Panics
    ///
    /// Panics if `v` isn't 3×1.
    #[track_caller]
    pub fn from_rotation_vector(v: impl Into<RealMatrix<'p, S>>) -> Self {
        Self::exp(elements(v, "rotation vector"))
    }

    pub(crate) fn exp(φ: Vector<'p, S, 3>) -> Self {
        // For θ = ‖φ‖, the quaternion is (cos(θ/2), sin(θ/2)/θ φ). These are
        // functions of (θ/2)² = φᵀφ/4.
        let half_angle_sq = squared_norm(&φ) / c(4.0);
        let k = sin_over_theta(half_angle_sq) * c(0.5);
        let [x, y, z] = scale(φ, k);
        Self::from_unit([cos_of_sqrt(half_angle_sq), x, y, z])
    }

    /// Wraps a quaternion that's already unit-length.
    fn from_unit(q: Vector<'p, S, 4>) -> Self {
        Self { q, leaves: None }
    }

    pub(crate) fn from_variable(variable: &ManifoldVariable<'p, S>) -> Self {
        Self {
            q: std::array::from_fn(|i| variable.expression()[i]),
            leaves: Some(Leaves::new(variable)),
        }
    }

    /// Scalar component w.
    pub fn w(self) -> Real<'p, S> {
        self.q[0]
    }

    /// Vector component x.
    pub fn x(self) -> Real<'p, S> {
        self.q[1]
    }

    /// Vector component y.
    pub fn y(self) -> Real<'p, S> {
        self.q[2]
    }

    /// Vector component z.
    pub fn z(self) -> Real<'p, S> {
        self.q[3]
    }

    /// Returns the rotation's value.
    pub fn value(self) -> UnitQuaternion<S> {
        let [w, x, y, z] = self.q.map(|q| q.value());
        UnitQuaternion::new_unchecked(Quaternion::new(w, x, y, z))
    }

    /// Sets the rotation's value.
    ///
    /// # Panics
    ///
    /// Panics if this isn't a decision variable or parameter.
    #[track_caller]
    pub fn set_value(self, q: UnitQuaternion<S>) {
        let leaves = self.leaves("set the value of").x;
        for (leaf, value) in leaves.into_iter().zip(wxyz(&q)) {
            leaf.set_leaf_value(value);
        }
    }

    #[track_caller]
    fn leaves(self, action: &str) -> Leaves<'p, S, 4, 3> {
        self.leaves.unwrap_or_else(|| {
            panic!("can't {action} a rotation that isn't a decision variable or parameter")
        })
    }

    /// Inverse rotation.
    pub fn inverse(self) -> Self {
        let [w, x, y, z] = self.q;
        Self::from_unit([w, -x, -y, -z])
    }

    /// Returns `other⁻¹ * self`, the rotation that takes `other` to this one in
    /// `other`'s frame.
    ///
    /// Its [`to_vector`](Self::to_vector) is the rotation vector from `other` to
    /// this rotation.
    pub fn relative_to(self, other: Self) -> Self {
        other.inverse() * self
    }

    /// 3×3 rotation matrix.
    pub fn to_matrix(self) -> RealMatrix<'p, S> {
        let [w, x, y, z] = self.q;
        let (one, two) = (c::<S>(1.0), c::<S>(2.0));
        RealMatrix::from([
            [
                one - two * (y * y + z * z),
                two * (x * y - w * z),
                two * (x * z + w * y),
            ],
            [
                two * (x * y + w * z),
                one - two * (x * x + z * z),
                two * (y * z - w * x),
            ],
            [
                two * (x * z - w * y),
                two * (y * z + w * x),
                one - two * (x * x + y * y),
            ],
        ])
    }

    /// 3×1 rotation vector (axis times angle in radians).
    ///
    /// The angle is in [0, π]. The rotation vector is discontinuous at π, where
    /// the axis flips, so it's meant for rotations well below π, like residuals
    /// between nearby rotations. Its value, gradient, and Hessian are accurate
    /// near the identity.
    pub fn to_vector(self) -> RealMatrix<'p, S> {
        self.log().into_iter().collect()
    }

    pub(crate) fn log(self) -> Vector<'p, S, 3> {
        // Use the hemisphere w ≥ 0 so the angle is in [0, π]
        let sign = if_else(Condition::GreaterEqual, self.q[0], S::ZERO, S::ONE, -S::ONE);
        let [w, x, y, z] = scale(self.q, sign);

        // For q = (w, u) with n = ‖u‖, the rotation vector is 2 atan2(n, w)/n u
        let u = [x, y, z];
        scale(u, atan2_over_norm(squared_norm(&u), w) * c(2.0))
    }

    pub(crate) fn rotate(self, v: Vector<'p, S, 3>) -> Vector<'p, S, 3> {
        // For a unit quaternion q = (w, u),
        //
        //   q (0, v) q* = v + w t + u × t
        //
        // where t = 2u × v.
        let [w, x, y, z] = self.q;
        let u = [x, y, z];
        let t = scale(cross3(u, v), c(2.0));
        add(add(v, scale(t, w)), cross3(u, t))
    }
}

impl<'p, S: Scalar> Mul for Rotation3<'p, S> {
    type Output = Self;

    /// Composes two rotations.
    #[track_caller]
    fn mul(self, rhs: Self) -> Self {
        Self::from_unit(hamilton_product(self.q, rhs.q))
    }
}

impl<'p, S: Scalar> ManifoldPoint<'p, S> for Rotation3<'p, S> {
    fn tangent_displacement(&self) -> RealMatrix<'p, S> {
        // Twice the vector part of the quaternion relative to the current value
        // matches the rotation vector to first order
        let relative = self.relative_to(Self::from_quaternion(self.value()));
        relative.q[1..].iter().map(|&q| q * c(2.0)).collect()
    }

    fn tangent_variables(&self) -> RealMatrix<'p, S> {
        self.leaves("get the tangent variables of")
            .p
            .into_iter()
            .collect()
    }
}

impl<'p, S: Scalar> Residuals<'p, S> for Rotation3<'p, S> {
    #[track_caller]
    fn residuals(&self, rhs: &Self) -> Vec<Real<'p, S>> {
        self.relative_to(*rhs).log().to_vec()
    }
}

/// Implements rotating vectors.
macro_rules! rotate_ops {
    ($Rotation:ident) => {
        impl<'p, S: Scalar, V: Into<RealMatrix<'p, S>>> Mul<V> for $Rotation<'p, S> {
            type Output = RealMatrix<'p, S>;

            /// Rotates a column vector.
            ///
            /// # Panics
            ///
            /// Panics if the vector has the wrong shape.
            #[track_caller]
            fn mul(self, rhs: V) -> RealMatrix<'p, S> {
                self.rotate(elements(rhs, "vector to rotate"))
                    .into_iter()
                    .collect()
            }
        }

        impl<'p, S: Scalar> Mul<&UnitVector<'p, S>> for $Rotation<'p, S> {
            type Output = UnitVector<'p, S>;

            /// Rotates a unit vector.
            ///
            /// # Panics
            ///
            /// Panics if the vector has the wrong shape.
            #[track_caller]
            fn mul(self, rhs: &UnitVector<'p, S>) -> UnitVector<'p, S> {
                // Rotating a unit vector keeps it unit-length
                UnitVector::from_unit(self * &**rhs)
            }
        }

        impl<'p, S: Scalar> Mul<UnitVector<'p, S>> for $Rotation<'p, S> {
            type Output = UnitVector<'p, S>;

            /// Rotates a unit vector.
            ///
            /// # Panics
            ///
            /// Panics if the vector has the wrong shape.
            #[track_caller]
            fn mul(self, rhs: UnitVector<'p, S>) -> UnitVector<'p, S> {
                self * &rhs
            }
        }
    };
}

rotate_ops!(Rotation2);
rotate_ops!(Rotation3);
