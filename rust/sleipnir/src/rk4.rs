// Copyright (c) Sleipnir contributors

//! Runge-Kutta integration of states that can be vectors, rotations, poses,
//! twists, or tuples of them.

use crate::constraints::{Operand, Residuals};
use crate::geometry::{add, c, cross3, scale, sub};
use crate::{
    ConstraintOperand, ExpressionType, Pose2, Pose3, Real, RealMatrix, Rotation2, Rotation3,
    Scalar, Twist2, Twist3,
};

/// State of a system: a [`Real`], column vector, rotation, pose, twist, or tuple
/// of them.
pub trait State<'p, S: Scalar>: Clone {
    /// Type of the state's derivative, which is a tuple if the state is:
    ///
    /// * [`Real`], column vector, or twist: the same type
    /// * [`Rotation2`]: the angular velocity in rad/s, as a [`Real`]
    /// * [`Rotation3`]: the angular velocity in rad/s in the rotation's own
    ///   frame, as a 3×1 [`RealMatrix`]
    /// * [`Pose2`]: the velocity in the pose's own frame, as a [`Twist2`]
    /// * [`Pose3`]: the velocity in the pose's own frame, as a [`Twist3`]
    ///
    /// For a position and velocity in the world frame, use a vector and a
    /// rotation instead of a pose.
    type Derivative: StateDerivative<'p, S>;

    /// Moves the state by a displacement in its own frame, which is a derivative
    /// times a duration.
    #[doc(hidden)]
    fn __displace(&self, k: &Self::Derivative) -> Self;

    /// Returns the displacement from this state to another in this one's frame.
    /// This is the inverse of [`__displace`](Self::__displace).
    #[doc(hidden)]
    fn __displacement(&self, to: &Self) -> Self::Derivative;

    /// Returns the commutator \[a, b\] of two derivatives of the state. It's zero
    /// for states whose displacements commute.
    #[doc(hidden)]
    fn __commutator(a: &Self::Derivative, b: &Self::Derivative) -> Self::Derivative;

    /// Returns expressions that are all zero when the states are equal.
    #[doc(hidden)]
    fn __residuals(&self, rhs: &Self) -> Vec<Real<'p, S>>;

    /// If the state is a vector of parameters and `value` is constant, sets the
    /// parameters' values and returns true.
    #[doc(hidden)]
    fn __set_parameters(&self, _value: &Self) -> bool {
        false
    }
}

/// Derivative of a [`State`].
pub trait StateDerivative<'p, S: Scalar>: Clone {
    #[doc(hidden)]
    fn __coordinates(&self) -> Vec<Real<'p, S>>;

    /// Returns a derivative with this one's type and shape from the next of
    /// `coordinates`.
    #[doc(hidden)]
    fn __with_coordinates(&self, coordinates: &mut dyn Iterator<Item = Real<'p, S>>) -> Self;
}

/// Value a [`State`] of type `X` can be constrained to: another state of its
/// type. A vector state also accepts a scalar, which sets every element, and
/// matrices of constants.
pub trait StateValue<'p, S: Scalar, X> {
    /// Returns the value as a state with `like`'s shape.
    #[doc(hidden)]
    #[track_caller]
    fn __to_state(self, like: &X) -> X;
}

/// Result of dynamics for a [`State`] of type `X`: its derivative for an explicit
/// ODE, or the next state for discrete dynamics.
pub trait DynamicsResult<'p, S: Scalar, X: State<'p, S>> {
    #[doc(hidden)]
    fn __into_derivative(self) -> Option<X::Derivative>;

    #[doc(hidden)]
    fn __into_state(self) -> Option<X>;
}

/// Returns Σ factor · k.
#[track_caller]
pub(crate) fn linear_combination<'p, S, K, F>(terms: &[(F, &K)]) -> K
where
    S: Scalar,
    K: StateDerivative<'p, S>,
    F: Copy + Into<Real<'p, S>>,
{
    let mut sum = terms[0].1.__coordinates();
    for x in &mut sum {
        *x *= terms[0].0.into();
    }
    for &(factor, k) in &terms[1..] {
        let k = k.__coordinates();
        assert!(
            k.len() == sum.len(),
            "derivative size mismatch: {} vs {}",
            sum.len(),
            k.len()
        );
        for (x, k) in sum.iter_mut().zip(k) {
            *x += k * factor.into();
        }
    }
    terms[0].1.__with_coordinates(&mut sum.into_iter())
}

/// Returns the rate of change of a displacement k from a state of type `X`, given
/// the derivative ẋ of the displaced state, which is in its own frame.
///
/// The result is 4th-order accurate in k.
pub(crate) fn displacement_rate<'p, S: Scalar, X: State<'p, S>>(
    k: &X::Derivative,
    xdot: &X::Derivative,
) -> X::Derivative {
    // This is the inverse of the right Jacobian of the exponential map
    //
    //   k̇ = ẋ + 1/2 [k, ẋ] + 1/12 [k, [k, ẋ]] + O(‖k‖⁴)
    //
    // The coefficients are |Bₙ|/n!, where Bₙ are the Bernoulli numbers
    let k_xdot = X::__commutator(k, xdot);
    linear_combination(&[
        (S::ONE, xdot),
        (S::from_f64(0.5), &k_xdot),
        (S::from_f64(1.0 / 12.0), &X::__commutator(k, &k_xdot)),
    ])
}

/// Integrates the dynamics dx/dt = f(x, u) over a timestep with 4th-order
/// Runge-Kutta.
///
/// `x` is a [`State`], which can be a [`Real`], column vector, rotation, pose,
/// twist, or tuple of them, and `f` returns its
/// [`Derivative`](State::Derivative). `u` is held constant over the timestep, and
/// `dt` is the timestep in seconds.
///
/// ```
/// use std::f64::consts::PI;
///
/// use sleipnir::{Pose2, Twist2, rk4};
///
/// // Half circle at 1 m/s and 1 rad/s
/// let x = rk4(
///     |_, u: &Twist2<f64>| *u,
///     &Pose2::identity(),
///     &Twist2::new([[1.0], [0.0]], 1.0),
///     PI,
/// );
/// assert!((x.translation()[1].value() - 2.0).abs() < 1e-12);
/// ```
#[track_caller]
pub fn rk4<'p, S: Scalar, X: State<'p, S>, U: ?Sized>(
    mut f: impl FnMut(&X, &U) -> X::Derivative,
    x: &X,
    u: &U,
    dt: impl Into<Real<'p, S>>,
) -> X {
    rk4_with_time(|_, x| f(x, u), x, c(0.0), dt.into())
}

/// Like [`rk4`], but with dynamics f(t, x) for a timestep that starts at time
/// `t`.
#[track_caller]
pub(crate) fn rk4_with_time<'p, S: Scalar, X: State<'p, S>>(
    mut f: impl FnMut(Real<'p, S>, &X) -> X::Derivative,
    x: &X,
    t: Real<'p, S>,
    h: Real<'p, S>,
) -> X {
    // This is a Runge-Kutta-Munthe-Kaas method. The commutators keep it 4th-order
    // for types whose displacements don't commute, like 3D rotations. For other
    // types, they're zero, and it's the classical Runge-Kutta method.
    //
    // Displacements are applied on the right, which sets the commutators' signs.
    let scalar = S::from_f64;
    let half_h = h / scalar(2.0);

    let k1 = f(t, x);
    let k2 = f(
        t + half_h,
        &x.__displace(&linear_combination(&[(half_h, &k1)])),
    );
    let k3 = f(
        t + half_h,
        &x.__displace(&linear_combination(&[
            (half_h, &k2),
            (h * h / scalar(8.0), &X::__commutator(&k1, &k2)),
        ])),
    );
    let k4 = f(t + h, &x.__displace(&linear_combination(&[(h, &k3)])));

    let two = scalar(2.0);
    let sum = linear_combination(&[(S::ONE, &k1), (two, &k2), (two, &k3), (S::ONE, &k4)]);
    x.__displace(&linear_combination(&[
        (h / scalar(6.0), &sum),
        (h * h / scalar(12.0), &X::__commutator(&k1, &k4)),
    ]))
}

impl<'p, S: Scalar> StateDerivative<'p, S> for Real<'p, S> {
    fn __coordinates(&self) -> Vec<Real<'p, S>> {
        vec![*self]
    }

    fn __with_coordinates(&self, coordinates: &mut dyn Iterator<Item = Real<'p, S>>) -> Self {
        coordinates.next().unwrap()
    }
}

impl<'p, S: Scalar> StateDerivative<'p, S> for RealMatrix<'p, S> {
    fn __coordinates(&self) -> Vec<Real<'p, S>> {
        self.as_slice().to_vec()
    }

    fn __with_coordinates(&self, coordinates: &mut dyn Iterator<Item = Real<'p, S>>) -> Self {
        self.map(|_| coordinates.next().unwrap())
    }
}

macro_rules! twist_derivative {
    ($($Twist:ident),*) => {$(
        impl<'p, S: Scalar> StateDerivative<'p, S> for $Twist<'p, S> {
            fn __coordinates(&self) -> Vec<Real<'p, S>> {
                self.0.to_vec()
            }

            fn __with_coordinates(
                &self,
                coordinates: &mut dyn Iterator<Item = Real<'p, S>>,
            ) -> Self {
                Self(self.0.map(|_| coordinates.next().unwrap()))
            }
        }
    )*};
}

twist_derivative!(Twist2, Twist3);

/// Implements [`DynamicsResult`] for a state that's its own derivative.
macro_rules! same_dynamics_result {
    ($($X:ident),*) => {$(
        impl<'p, S: Scalar> DynamicsResult<'p, S, $X<'p, S>> for $X<'p, S> {
            fn __into_derivative(self) -> Option<Self> {
                Some(self)
            }

            fn __into_state(self) -> Option<Self> {
                Some(self)
            }
        }
    )*};
}

same_dynamics_result!(Real, RealMatrix, Twist2, Twist3);

/// Implements [`DynamicsResult`] for a state and its derivative, which are
/// different types.
macro_rules! dynamics_results {
    ($($X:ident, $Derivative:ident;)*) => {$(
        impl<'p, S: Scalar> DynamicsResult<'p, S, $X<'p, S>> for $X<'p, S> {
            fn __into_derivative(self) -> Option<$Derivative<'p, S>> {
                None
            }

            fn __into_state(self) -> Option<Self> {
                Some(self)
            }
        }

        impl<'p, S: Scalar> DynamicsResult<'p, S, $X<'p, S>> for $Derivative<'p, S> {
            fn __into_derivative(self) -> Option<Self> {
                Some(self)
            }

            fn __into_state(self) -> Option<$X<'p, S>> {
                None
            }
        }
    )*};
}

dynamics_results!(
    Rotation2, Real;
    Rotation3, RealMatrix;
    Pose2, Twist2;
    Pose3, Twist3;
);

macro_rules! same_state_value {
    ($($X:ident),*) => {$(
        impl<'p, S: Scalar> StateValue<'p, S, $X<'p, S>> for $X<'p, S> {
            fn __to_state(self, _like: &Self) -> Self {
                self
            }
        }
    )*};
}

same_state_value!(Rotation2, Rotation3, Pose2, Pose3, Twist2, Twist3);

impl<'p, S: Scalar, T: Into<Real<'p, S>>> StateValue<'p, S, Real<'p, S>> for T {
    fn __to_state(self, _like: &Real<'p, S>) -> Real<'p, S> {
        self.into()
    }
}

impl<'p, S: Scalar, T: ConstraintOperand<'p, S>> StateValue<'p, S, RealMatrix<'p, S>> for T {
    #[track_caller]
    fn __to_state(self, like: &RealMatrix<'p, S>) -> RealMatrix<'p, S> {
        broadcast(self, like.rows(), "state")
    }
}

/// Converts a scalar, [`Real`], or matrix to a rows×1 matrix, broadcasting
/// scalars and [`Real`]s.
#[track_caller]
pub(crate) fn broadcast<'p, S: Scalar>(
    value: impl ConstraintOperand<'p, S>,
    rows: usize,
    name: &str,
) -> RealMatrix<'p, S> {
    let matrix = match value.__operand() {
        Operand::Real(x) => return RealMatrix::from_element(rows, 1, x),
        Operand::Matrix(m) => m.clone(),
        Operand::Owned(m) => m,
    };
    assert!(
        (matrix.rows(), matrix.cols()) == (rows, 1),
        "{name} must be a scalar or a {rows}×1 matrix, got {}×{}",
        matrix.rows(),
        matrix.cols()
    );
    matrix
}

impl<'p, S: Scalar> State<'p, S> for Real<'p, S> {
    type Derivative = Self;

    fn __displace(&self, k: &Self) -> Self {
        *self + *k
    }

    fn __displacement(&self, to: &Self) -> Self {
        *to - *self
    }

    fn __commutator(_a: &Self, _b: &Self) -> Self {
        c(0.0)
    }

    fn __residuals(&self, rhs: &Self) -> Vec<Real<'p, S>> {
        vec![*self - *rhs]
    }
}

impl<'p, S: Scalar> State<'p, S> for RealMatrix<'p, S> {
    type Derivative = Self;

    fn __displace(&self, k: &Self) -> Self {
        self + k
    }

    fn __displacement(&self, to: &Self) -> Self {
        to - self
    }

    fn __commutator(a: &Self, _b: &Self) -> Self {
        Self::zeros(a.rows(), a.cols())
    }

    fn __residuals(&self, rhs: &Self) -> Vec<Real<'p, S>> {
        (self - rhs).into_iter().collect()
    }

    fn __set_parameters(&self, value: &Self) -> bool {
        let should_set = self
            .iter()
            .all(|x| x.expression_type() == ExpressionType::Parameter)
            && value.iter().all(Real::is_constant);
        if should_set {
            for (x, value) in self.iter().zip(value) {
                x.set_leaf_value(value.value());
            }
        }
        should_set
    }
}

macro_rules! twist_state {
    ($($Twist:ident),*) => {$(
        impl<'p, S: Scalar> State<'p, S> for $Twist<'p, S> {
            type Derivative = Self;

            fn __displace(&self, k: &Self) -> Self {
                *self + *k
            }

            fn __displacement(&self, to: &Self) -> Self {
                *to - *self
            }

            fn __commutator(_a: &Self, _b: &Self) -> Self {
                Self(_a.0.map(|_| c(0.0)))
            }

            fn __residuals(&self, rhs: &Self) -> Vec<Real<'p, S>> {
                self.residuals(rhs)
            }
        }
    )*};
}

twist_state!(Twist2, Twist3);

impl<'p, S: Scalar> State<'p, S> for Rotation2<'p, S> {
    type Derivative = Real<'p, S>;

    fn __displace(&self, k: &Real<'p, S>) -> Self {
        *self * Self::new(*k)
    }

    fn __displacement(&self, to: &Self) -> Real<'p, S> {
        to.relative_to(*self).angle()
    }

    fn __commutator(_a: &Real<'p, S>, _b: &Real<'p, S>) -> Real<'p, S> {
        c(0.0)
    }

    fn __residuals(&self, rhs: &Self) -> Vec<Real<'p, S>> {
        self.residuals(rhs)
    }
}

impl<'p, S: Scalar> State<'p, S> for Rotation3<'p, S> {
    type Derivative = RealMatrix<'p, S>;

    #[track_caller]
    fn __displace(&self, k: &RealMatrix<'p, S>) -> Self {
        *self * Self::from_rotation_vector(k.clone())
    }

    fn __displacement(&self, to: &Self) -> RealMatrix<'p, S> {
        to.relative_to(*self).to_vector()
    }

    #[track_caller]
    fn __commutator(a: &RealMatrix<'p, S>, b: &RealMatrix<'p, S>) -> RealMatrix<'p, S> {
        crate::cross(a.clone(), b.clone())
    }

    fn __residuals(&self, rhs: &Self) -> Vec<Real<'p, S>> {
        self.residuals(rhs)
    }
}

impl<'p, S: Scalar> State<'p, S> for Pose2<'p, S> {
    type Derivative = Twist2<'p, S>;

    fn __displace(&self, k: &Twist2<'p, S>) -> Self {
        *self * k.exp()
    }

    fn __displacement(&self, to: &Self) -> Twist2<'p, S> {
        to.relative_to(*self).log()
    }

    fn __commutator(a: &Twist2<'p, S>, b: &Twist2<'p, S>) -> Twist2<'p, S> {
        let ([ax, ay, aω], [bx, by, bω]) = (a.0, b.0);
        let perpendicular = |x, y| [-y, x];
        let [x, y] = sub(
            scale(perpendicular(bx, by), aω),
            scale(perpendicular(ax, ay), bω),
        );
        Twist2([x, y, c(0.0)])
    }

    fn __residuals(&self, rhs: &Self) -> Vec<Real<'p, S>> {
        self.residuals(rhs)
    }
}

impl<'p, S: Scalar> State<'p, S> for Pose3<'p, S> {
    type Derivative = Twist3<'p, S>;

    fn __displace(&self, k: &Twist3<'p, S>) -> Self {
        *self * k.exp()
    }

    fn __displacement(&self, to: &Self) -> Twist3<'p, S> {
        to.relative_to(*self).log()
    }

    fn __commutator(a: &Twist3<'p, S>, b: &Twist3<'p, S>) -> Twist3<'p, S> {
        let ((v_a, ω_a), (v_b, ω_b)) = (a.parts(), b.parts());
        Twist3::from_parts(add(cross3(ω_a, v_b), cross3(v_a, ω_b)), cross3(ω_a, ω_b))
    }

    fn __residuals(&self, rhs: &Self) -> Vec<Real<'p, S>> {
        self.residuals(rhs)
    }
}

macro_rules! tuple_state {
    ($(($($X:ident $V:ident $i:tt),*))*) => {$(
        impl<'p, S: Scalar, $($X: State<'p, S>),*> State<'p, S> for ($($X,)*) {
            type Derivative = ($($X::Derivative,)*);

            #[track_caller]
            fn __displace(&self, k: &Self::Derivative) -> Self {
                ($(self.$i.__displace(&k.$i),)*)
            }

            fn __displacement(&self, to: &Self) -> Self::Derivative {
                ($(self.$i.__displacement(&to.$i),)*)
            }

            #[track_caller]
            fn __commutator(a: &Self::Derivative, b: &Self::Derivative) -> Self::Derivative {
                ($($X::__commutator(&a.$i, &b.$i),)*)
            }

            fn __residuals(&self, rhs: &Self) -> Vec<Real<'p, S>> {
                let mut residuals = Vec::new();
                $(residuals.extend(self.$i.__residuals(&rhs.$i));)*
                residuals
            }
        }

        impl<'p, S: Scalar, $($X: StateDerivative<'p, S>),*> StateDerivative<'p, S> for ($($X,)*) {
            fn __coordinates(&self) -> Vec<Real<'p, S>> {
                let mut coordinates = Vec::new();
                $(coordinates.extend(self.$i.__coordinates());)*
                coordinates
            }

            fn __with_coordinates(
                &self,
                coordinates: &mut dyn Iterator<Item = Real<'p, S>>,
            ) -> Self {
                ($(self.$i.__with_coordinates(coordinates),)*)
            }
        }

        impl<'p, S: Scalar, $($X, $V: StateValue<'p, S, $X>),*> StateValue<'p, S, ($($X,)*)>
            for ($($V,)*)
        {
            #[track_caller]
            fn __to_state(self, like: &($($X,)*)) -> ($($X,)*) {
                ($(self.$i.__to_state(&like.$i),)*)
            }
        }

        impl<'p, S: Scalar, $($X: State<'p, S>, $V: DynamicsResult<'p, S, $X>),*>
            DynamicsResult<'p, S, ($($X,)*)> for ($($V,)*)
        {
            fn __into_derivative(self) -> Option<($($X::Derivative,)*)> {
                Some(($(self.$i.__into_derivative()?,)*))
            }

            fn __into_state(self) -> Option<($($X,)*)> {
                Some(($(self.$i.__into_state()?,)*))
            }
        }
    )*};
}

tuple_state!(
    (A VA 0)
    (A VA 0, B VB 1)
    (A VA 0, B VB 1, C VC 2)
    (A VA 0, B VB 1, C VC 2, D VD 3)
    (A VA 0, B VB 1, C VC 2, D VD 3, E VE 4)
    (A VA 0, B VB 1, C VC 2, D VD 3, E VE 4, F VF 5)
);
