// Copyright (c) Sleipnir contributors

use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::constraints::Residuals;
use crate::{
    Condition, EqualityConstraints, Equals, ExpressionType, ManifoldPoint, Real, RealMatrix,
    Scalar, if_else,
};

/// Complex-valued autodiff expression.
///
/// Decision variables and parameters are created by
/// [`Problem::complex_decision_variable`](crate::Problem::complex_decision_variable)
/// and [`Problem::complex_parameter`](crate::Problem::complex_parameter).
///
/// Operators accept other `Complex`es, [`Real`]s, scalars, and
/// [`nalgebra::Complex`] constants. Inequality constraints aren't defined for
/// complex numbers, so constrain [`re`](Self::re), [`im`](Self::im), or
/// [`abs`](Self::abs) instead.
///
/// ```
/// use sleipnir::nalgebra::Complex;
/// use sleipnir::{Options, Problem, constrain};
///
/// // Square root of 2i
/// let problem: Problem = Problem::new();
/// let z = problem.complex_decision_variable();
/// z.set_value(Complex::new(2.0, 0.5));
/// problem.subject_to(constrain!(z * z == Complex::new(0.0, 2.0)));
/// problem.solve(&Options::default()).unwrap();
///
/// assert!((z.value() - Complex::new(1.0, 1.0)).norm() < 1e-6);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Complex<'p, S: Scalar> {
    re: Real<'p, S>,
    im: Real<'p, S>,
}

impl<'p, S: Scalar> Complex<'p, S> {
    /// Creates a complex number from its real and imaginary parts.
    pub fn new(re: impl Into<Real<'p, S>>, im: impl Into<Real<'p, S>>) -> Self {
        Self {
            re: re.into(),
            im: im.into(),
        }
    }

    /// Creates a complex number from its magnitude and its angle in radians.
    #[track_caller]
    pub fn from_polar(magnitude: impl Into<Real<'p, S>>, angle: impl Into<Real<'p, S>>) -> Self {
        let (magnitude, angle) = (magnitude.into(), angle.into());
        Self::new(magnitude * angle.cos(), magnitude * angle.sin())
    }

    /// Real part.
    pub fn re(self) -> Real<'p, S> {
        self.re
    }

    /// Imaginary part.
    pub fn im(self) -> Real<'p, S> {
        self.im
    }

    /// Returns the expression's value.
    pub fn value(self) -> nalgebra::Complex<S> {
        nalgebra::Complex::new(self.re.value(), self.im.value())
    }

    /// Sets the value of a decision variable or parameter.
    ///
    /// # Panics
    ///
    /// Panics if this isn't a decision variable or parameter.
    #[track_caller]
    pub fn set_value(self, value: nalgebra::Complex<S>) {
        self.re.set_leaf_value(value.re);
        self.im.set_leaf_value(value.im);
    }

    /// Type of this expression, which is the higher-order type of its real and
    /// imaginary parts.
    pub fn expression_type(self) -> ExpressionType {
        self.re.expression_type().max(self.im.expression_type())
    }

    /// Complex conjugate.
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    /// Magnitude √(a² + b²).
    ///
    /// It isn't differentiable at zero.
    pub fn abs(self) -> Real<'p, S> {
        self.re.hypot(self.im)
    }

    /// Angle atan2(b, a) in radians.
    ///
    /// It isn't differentiable at zero or continuous across the negative real
    /// axis.
    pub fn arg(self) -> Real<'p, S> {
        self.im.atan2(self.re)
    }

    /// Arccosine.
    pub fn acos(self) -> Self {
        -self.asin() + S::from_f64(std::f64::consts::FRAC_PI_2)
    }

    /// Arcsine.
    pub fn asin(self) -> Self {
        // asin(z) = −i log(iz + √(1 − z²))
        let w = (Self::new(-self.im, self.re) + (-(self * self) + S::ONE).sqrt()).ln();
        Self::new(w.im, -w.re)
    }

    /// Arctangent.
    pub fn atan(self) -> Self {
        // atan(z) = i/2 (log(1 − iz) − log(1 + iz))
        let w =
            Self::new(self.im + S::ONE, -self.re).ln() - Self::new(-self.im + S::ONE, self.re).ln();
        let two = S::from_f64(2.0);
        Self::new(-w.im / two, w.re / two)
    }

    /// Cosine.
    pub fn cos(self) -> Self {
        let Self { re: a, im: b } = self;
        Self::new(a.cos() * b.cosh(), -a.sin() * b.sinh())
    }

    /// Hyperbolic cosine.
    pub fn cosh(self) -> Self {
        let Self { re: a, im: b } = self;
        Self::new(a.cosh() * b.cos(), a.sinh() * b.sin())
    }

    /// e raised to this power.
    pub fn exp(self) -> Self {
        Self::from_polar(self.re.exp(), self.im)
    }

    /// Natural logarithm.
    pub fn ln(self) -> Self {
        Self::new(self.abs().ln(), self.arg())
    }

    /// Base-10 logarithm.
    pub fn log10(self) -> Self {
        self.ln() / S::from_f64(std::f64::consts::LN_10)
    }

    /// Raises this to a power.
    #[track_caller]
    pub fn pow(self, power: impl Into<Self>) -> Self {
        (power.into() * self.ln()).exp()
    }

    /// Raises this to an integer power.
    ///
    /// Unlike [`pow`](Self::pow), it's differentiable at zero for nonnegative
    /// powers.
    pub fn powi(self, power: i32) -> Self {
        // Exponentiation by squaring
        let mut result = Self::from(S::ONE);
        let mut factor = self;
        let mut n = power.unsigned_abs();
        while n > 0 {
            if n % 2 == 1 {
                result *= factor;
            }
            n /= 2;
            if n > 0 {
                factor *= factor;
            }
        }
        if power < 0 {
            Self::from(S::ONE) / result
        } else {
            result
        }
    }

    /// Sine.
    pub fn sin(self) -> Self {
        let Self { re: a, im: b } = self;
        Self::new(a.sin() * b.cosh(), a.cos() * b.sinh())
    }

    /// Hyperbolic sine.
    pub fn sinh(self) -> Self {
        let Self { re: a, im: b } = self;
        Self::new(a.sinh() * b.cos(), a.cosh() * b.sin())
    }

    /// Square root.
    ///
    /// It isn't differentiable at zero.
    pub fn sqrt(self) -> Self {
        Self::from_polar(self.abs().sqrt(), self.arg() / S::from_f64(2.0))
    }

    /// Tangent.
    pub fn tan(self) -> Self {
        // tan(a + bi) = (sin 2a + i sinh 2b)/(cos 2a + cosh 2b)
        let two = S::from_f64(2.0);
        let (a, b) = (self.re * two, self.im * two);
        let denom = a.cos() + b.cosh();
        Self::new(a.sin() / denom, b.sinh() / denom)
    }

    /// Hyperbolic tangent.
    pub fn tanh(self) -> Self {
        // tanh(a + bi) = (sinh 2a + i sin 2b)/(cosh 2a + cos 2b)
        let two = S::from_f64(2.0);
        let (a, b) = (self.re * two, self.im * two);
        let denom = a.cosh() + b.cos();
        Self::new(a.sinh() / denom, b.sin() / denom)
    }
}

/// Like [`if_else`], but for complex branches.
#[track_caller]
pub fn complex_if_else<'p, S: Scalar>(
    condition: Condition,
    a: impl Into<Real<'p, S>>,
    b: impl Into<Real<'p, S>>,
    if_true: impl Into<Complex<'p, S>>,
    if_false: impl Into<Complex<'p, S>>,
) -> Complex<'p, S> {
    let (a, b) = (a.into(), b.into());
    let (if_true, if_false) = (if_true.into(), if_false.into());
    Complex::new(
        if_else(condition, a, b, if_true.re, if_false.re),
        if_else(condition, a, b, if_true.im, if_false.im),
    )
}

/// The coordinates are the real part, then the imaginary part.
impl<'p, S: Scalar> ManifoldPoint<'p, S> for Complex<'p, S> {
    fn tangent_displacement(&self) -> RealMatrix<'p, S> {
        RealMatrix::from([[self.re], [self.im]]).tangent_displacement()
    }

    fn tangent_variables(&self) -> RealMatrix<'p, S> {
        RealMatrix::from([[self.re], [self.im]])
    }
}

impl<S: Scalar> From<S> for Complex<'_, S> {
    fn from(value: S) -> Self {
        Self::new(value, S::ZERO)
    }
}

impl<S: Scalar> From<nalgebra::Complex<S>> for Complex<'_, S> {
    fn from(value: nalgebra::Complex<S>) -> Self {
        Self::new(value.re, value.im)
    }
}

impl<'p, S: Scalar> From<Real<'p, S>> for Complex<'p, S> {
    fn from(value: Real<'p, S>) -> Self {
        Self::new(value, S::ZERO)
    }
}

impl<S: Scalar> Neg for Complex<'_, S> {
    type Output = Self;

    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}

impl<'p, S: Scalar> Add for Complex<'p, S> {
    type Output = Self;

    #[track_caller]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl<'p, S: Scalar> Sub for Complex<'p, S> {
    type Output = Self;

    #[track_caller]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl<'p, S: Scalar> Mul for Complex<'p, S> {
    type Output = Self;

    #[track_caller]
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

impl<'p, S: Scalar> Div for Complex<'p, S> {
    type Output = Self;

    #[track_caller]
    fn div(self, rhs: Self) -> Self {
        // (a + bi)/(c + di) = ((ac + bd) + (bc − ad)i)/(c² + d²)
        let denom = rhs.re * rhs.re + rhs.im * rhs.im;
        Self::new(
            (self.re * rhs.re + self.im * rhs.im) / denom,
            (self.im * rhs.re - self.re * rhs.im) / denom,
        )
    }
}

impl<'p, S: Scalar> Div<Real<'p, S>> for Complex<'p, S> {
    type Output = Self;

    #[track_caller]
    fn div(self, rhs: Real<'p, S>) -> Self {
        Self::new(self.re / rhs, self.im / rhs)
    }
}

impl<S: Scalar> Div<S> for Complex<'_, S> {
    type Output = Self;

    fn div(self, rhs: S) -> Self {
        Self::new(self.re / rhs, self.im / rhs)
    }
}

impl<S: Scalar> Div<nalgebra::Complex<S>> for Complex<'_, S> {
    type Output = Self;

    fn div(self, rhs: nalgebra::Complex<S>) -> Self {
        let denom = rhs.re * rhs.re + rhs.im * rhs.im;
        self * nalgebra::Complex::new(rhs.re / denom, -rhs.im / denom)
    }
}

/// Implements operators by converting an operand to `Complex`.
macro_rules! converted_ops {
    ($g:tt $S:ty: $($Op:ident $op:ident $Lhs:ty, $Rhs:ty;)*) => {
        $(converted_ops!(@impl $g $S, $Op $op $Lhs, $Rhs);)*
    };
    (@impl [$($g:tt)*] $S:ty, $Op:ident $op:ident $Lhs:ty, $Rhs:ty) => {
        impl<'p, $($g)*> $Op<$Rhs> for $Lhs {
            type Output = Complex<'p, $S>;

            #[track_caller]
            fn $op(self, rhs: $Rhs) -> Complex<'p, $S> {
                $Op::$op(Complex::from(self), Complex::from(rhs))
            }
        }
    };
}

converted_ops!([S: Scalar] S:
    Add add Complex<'p, S>, Real<'p, S>;
    Sub sub Complex<'p, S>, Real<'p, S>;
    Mul mul Complex<'p, S>, Real<'p, S>;
    Add add Complex<'p, S>, S;
    Sub sub Complex<'p, S>, S;
    Mul mul Complex<'p, S>, S;
    Add add Complex<'p, S>, nalgebra::Complex<S>;
    Sub sub Complex<'p, S>, nalgebra::Complex<S>;
    Mul mul Complex<'p, S>, nalgebra::Complex<S>;
    Add add Real<'p, S>, Complex<'p, S>;
    Sub sub Real<'p, S>, Complex<'p, S>;
    Mul mul Real<'p, S>, Complex<'p, S>;
    Div div Real<'p, S>, Complex<'p, S>;
    Add add Real<'p, S>, nalgebra::Complex<S>;
    Sub sub Real<'p, S>, nalgebra::Complex<S>;
    Mul mul Real<'p, S>, nalgebra::Complex<S>;
    Div div Real<'p, S>, nalgebra::Complex<S>;
    Add add nalgebra::Complex<S>, Complex<'p, S>;
    Sub sub nalgebra::Complex<S>, Complex<'p, S>;
    Mul mul nalgebra::Complex<S>, Complex<'p, S>;
    Div div nalgebra::Complex<S>, Complex<'p, S>;
    Add add nalgebra::Complex<S>, Real<'p, S>;
    Sub sub nalgebra::Complex<S>, Real<'p, S>;
    Mul mul nalgebra::Complex<S>, Real<'p, S>;
);

impl<'p, S: Scalar> Div<Real<'p, S>> for nalgebra::Complex<S> {
    type Output = Complex<'p, S>;

    fn div(self, rhs: Real<'p, S>) -> Complex<'p, S> {
        Complex::from(self) / rhs
    }
}

macro_rules! scalar_lhs_ops {
    ($($S:ty),*) => {$(
        converted_ops!([] $S:
            Add add $S, Complex<'p, $S>;
            Sub sub $S, Complex<'p, $S>;
            Mul mul $S, Complex<'p, $S>;
            Div div $S, Complex<'p, $S>;
        );
    )*};
}

scalar_lhs_ops!(f32, f64);

macro_rules! assign_ops {
    ($($OpAssign:ident $op_assign:ident $Op:ident $op:ident),*) => {$(
        impl<'p, S: Scalar, R> $OpAssign<R> for Complex<'p, S>
        where
            Self: $Op<R, Output = Self>,
        {
            #[track_caller]
            fn $op_assign(&mut self, rhs: R) {
                *self = $Op::$op(*self, rhs);
            }
        }
    )*};
}

assign_ops!(
    AddAssign add_assign Add add,
    SubAssign sub_assign Sub sub,
    MulAssign mul_assign Mul mul,
    DivAssign div_assign Div div
);

impl<'p, S: Scalar> std::iter::Sum for Complex<'p, S> {
    #[track_caller]
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::from(S::ZERO), |sum, x| sum + x)
    }
}

impl<'p, S: Scalar> Residuals<'p, S> for Complex<'p, S> {
    #[track_caller]
    fn residuals(&self, rhs: &Self) -> Vec<Real<'p, S>> {
        vec![self.re - rhs.re, self.im - rhs.im]
    }
}

/// Implements [`Equals`] between `Complex` and types that convert to it, per
/// scalar type because generic impls could overlap with a downstream crate's
/// [`ConstraintOperand`](crate::ConstraintOperand) impls.
macro_rules! complex_equals {
    ($S:ty: $($Lhs:ty, $Rhs:ty;)*) => {$(
        /// Constrains the real and imaginary parts of two complex numbers to be
        /// equal.
        impl<'p> Equals<'p, $S, $Rhs> for $Lhs {
            #[track_caller]
            fn equals(&self, rhs: &$Rhs) -> EqualityConstraints<'p, $S> {
                EqualityConstraints::new(Complex::from(*self).residuals(&Complex::from(*rhs)))
            }
        }
    )*};
}

macro_rules! complex_equals_all {
    ($($S:ty),*) => {$(
        complex_equals!($S:
            Complex<'p, $S>, Complex<'p, $S>;
            Complex<'p, $S>, Real<'p, $S>;
            Complex<'p, $S>, $S;
            Complex<'p, $S>, nalgebra::Complex<$S>;
            Real<'p, $S>, Complex<'p, $S>;
            $S, Complex<'p, $S>;
            nalgebra::Complex<$S>, Complex<'p, $S>;
        );
    )*};
}

complex_equals_all!(f32, f64);
