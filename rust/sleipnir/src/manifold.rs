// Copyright (c) Sleipnir contributors

//! Manifolds that decision variables can lie on.

use std::fmt;
use std::rc::Rc;

use nalgebra::{DMatrix, DVector};

use crate::geometry::{c, displacement, squared_norm};
use crate::{Condition, Real, RealMatrix, RealSubmatrix, Scalar, if_else};

/// Manifold that decision variables can lie on.
///
/// Implement this trait to define a manifold, then create decision variables on
/// it with
/// [`Problem::manifold_decision_variable`](crate::Problem::manifold_decision_variable).
///
/// A point is a matrix. A step along the manifold is a tangent vector with one
/// entry per degree of freedom.
///
/// ```
/// use nalgebra::{DMatrix, DVector};
/// use sleipnir::{Manifold, Options, Problem, RealMatrix};
///
/// /// Positive numbers, which steps scale instead of shifting.
/// struct PositiveReals;
///
/// impl Manifold<f64> for PositiveReals {
///     fn initial_value(&self) -> DMatrix<f64> {
///         DMatrix::from_element(1, 1, 1.0)
///     }
///
///     fn tangent_size(&self) -> usize {
///         1
///     }
///
///     fn projection(&self, m: &DMatrix<f64>) -> DMatrix<f64> {
///         m.map(|x| x.max(f64::MIN_POSITIVE))
///     }
///
///     fn retraction(&self, x: &DMatrix<f64>, α: f64, p: &DVector<f64>) -> DMatrix<f64> {
///         x * (α * p[0]).exp()
///     }
///
///     fn log(&self, x: &DMatrix<f64>, y: &DMatrix<f64>) -> DVector<f64> {
///         DVector::from_element(1, (y[0] / x[0]).ln())
///     }
///
///     fn retraction_taylor<'p>(
///         &self,
///         x: &RealMatrix<'p, f64>,
///         p: &RealMatrix<'p, f64>,
///     ) -> RealMatrix<'p, f64> {
///         // x exp(p) = x(1 + p + p²/2) + O(p³)
///         x * (1.0 + p[0] + p[0] * p[0] / 2.0)
///     }
/// }
///
/// let problem: Problem = Problem::new();
/// let x = problem.manifold_decision_variable(PositiveReals);
/// problem.minimize(x.expression()[0].ln() * x.expression()[0]);
/// problem.solve(&Options::default()).unwrap();
///
/// // x ln x has its minimum at 1/e
/// assert!((x.value()[0] - (-1.0_f64).exp()).abs() < 1e-6);
/// ```
pub trait Manifold<S: Scalar> {
    /// Returns the initial value of variables on the manifold. Every point on
    /// the manifold has its shape.
    fn initial_value(&self) -> DMatrix<S>;

    /// Returns the number of entries in a tangent vector, which is the
    /// manifold's number of degrees of freedom. It must be at least one.
    fn tangent_size(&self) -> usize;

    /// Returns the point on the manifold nearest to `m`.
    ///
    /// [`ManifoldVariable::set_value`] uses it to keep values on the manifold.
    fn projection(&self, m: &DMatrix<S>) -> DMatrix<S>;

    /// Returns the retraction Rₓ(αp), which maps a step back onto the manifold.
    ///
    /// The step size α is in [0, 1].
    ///
    /// It must satisfy Rₓ(0) = x, and its Jacobian ∂R/∂p at p = 0 must have full
    /// column rank. Rₓ(αp) should move x a distance proportional to α‖p‖, like
    /// an exponential map.
    fn retraction(&self, x: &DMatrix<S>, α: S, p: &DVector<S>) -> DMatrix<S>;

    /// Returns logₓ(y), a tangent vector at x that points from x toward y.
    ///
    /// It must satisfy logₓ(Rₓ(p)) = p for p near 0. ‖logₓ(y)‖ should be the
    /// geodesic distance from x to y.
    fn log(&self, x: &DMatrix<S>, y: &DMatrix<S>) -> DVector<S>;

    /// Returns the second-order Taylor polynomial of Rₓ(p) about p = 0, as an
    /// expression of x and the column vector p.
    ///
    /// It must match [`retraction`](Self::retraction) to second order at p = 0.
    fn retraction_taylor<'p>(
        &self,
        x: &RealMatrix<'p, S>,
        p: &RealMatrix<'p, S>,
    ) -> RealMatrix<'p, S>;
}

/// Point that derivatives can be taken of, or with respect to: a [`Real`], a
/// [`RealMatrix`], or a point on a manifold, like a unit vector, rotation, pose,
/// or similarity transform.
///
/// A manifold is a set that looks flat up close, like the surface of a sphere.
/// The tangent space at a point's current value X̄ is the flat space that
/// approximates the manifold there. For a sphere, it's the plane that touches
/// the sphere at X̄. A small move away from X̄ is a vector in the tangent space
/// with one entry per degree of freedom: two for a point on a sphere and three
/// for a 3D rotation.
///
/// Derivatives are defined in terms of small moves, so they use these vectors.
/// The derivative of a point X with respect to a point Y is a matrix that maps a
/// small move of Y to the resulting small move of X. Computing it takes one map
/// in each direction between the manifold and the tangent space.
///
/// For the input Y, a retraction R turns a vector p into a point: Y = R(p),
/// where R(0) = Ȳ. [`tangent_variables`](Self::tangent_variables) returns p. Only
/// decision variables and parameters have a p, because they're defined as R(p).
///
/// For the output X, a chart φ turns a point into a vector: ξ = φ(X), where
/// φ(X̄) = 0. [`tangent_displacement`](Self::tangent_displacement) returns ξ.
/// Every point has a ξ, because ξ is computed from the point itself.
///
/// The derivative is the Jacobian ∂ξ/∂p. For example, let A and B be 3D rotation
/// decision variables and X = AB. X has no p of its own, but its ξ depends on
/// the p of A and the p of B. The derivative of X with respect to A is Bᵀ, and
/// the derivative of X with respect to B is the identity matrix.
///
/// The coordinates of a matrix are its elements in row-major order. Those of a
/// rotation are its angle in 2D, or a rotation vector in its own frame in 3D.
/// Those of a pose or similarity transform are its translation, then its
/// rotation's coordinates, then its log scale if it has one.
pub trait ManifoldPoint<'p, S: Scalar> {
    /// Returns this point's displacement ξ = φ(X) from its current value, as a
    /// column vector in the tangent space there.
    ///
    /// It's an expression of the variables the point depends on, and it's zero
    /// at the current value. Differentiate it to get the point's derivative.
    fn tangent_displacement(&self) -> RealMatrix<'p, S>;

    /// Returns the tangent variables p that move this point along its manifold,
    /// as a column vector.
    ///
    /// Differentiate with respect to them to get a derivative with respect to
    /// this point. Reals, translations, and log scales are their own tangent
    /// variables.
    ///
    /// # Panics
    ///
    /// Panics if a unit vector or rotation isn't a decision variable or
    /// parameter.
    fn tangent_variables(&self) -> RealMatrix<'p, S>;
}

impl<'p, S: Scalar> ManifoldPoint<'p, S> for Real<'p, S> {
    fn tangent_displacement(&self) -> RealMatrix<'p, S> {
        displacement(&[*self]).collect()
    }

    fn tangent_variables(&self) -> RealMatrix<'p, S> {
        (*self).into()
    }
}

impl<'p, S: Scalar> ManifoldPoint<'p, S> for RealMatrix<'p, S> {
    fn tangent_displacement(&self) -> RealMatrix<'p, S> {
        displacement(self.as_slice()).collect()
    }

    fn tangent_variables(&self) -> RealMatrix<'p, S> {
        self.iter().copied().collect()
    }
}

impl<'p, S: Scalar> ManifoldPoint<'p, S> for RealSubmatrix<'_, 'p, S> {
    fn tangent_displacement(&self) -> RealMatrix<'p, S> {
        self.to_matrix().tangent_displacement()
    }

    fn tangent_variables(&self) -> RealMatrix<'p, S> {
        self.iter().copied().collect()
    }
}

impl<'p, S: Scalar, const R: usize, const C: usize> ManifoldPoint<'p, S> for [[Real<'p, S>; C]; R] {
    fn tangent_displacement(&self) -> RealMatrix<'p, S> {
        displacement(self.as_flattened()).collect()
    }

    fn tangent_variables(&self) -> RealMatrix<'p, S> {
        self.as_flattened().iter().copied().collect()
    }
}

/// Decision variable or parameter on a manifold, created by
/// [`Problem::manifold_decision_variable`](crate::Problem::manifold_decision_variable)
/// or [`Problem::manifold_parameter`](crate::Problem::manifold_parameter).
///
/// Read and write the point with [`value`](Self::value) and
/// [`set_value`](Self::set_value). Build the cost and constraints from
/// [`expression`](Self::expression).
#[derive(Clone)]
pub struct ManifoldVariable<'p, S: Scalar> {
    manifold: Rc<dyn Manifold<S>>,
    /// Ambient coordinates x, which hold the point's value.
    ambient_coordinates: RealMatrix<'p, S>,
    /// Tangent variables p, which move the point along its manifold.
    tangent_variables: RealMatrix<'p, S>,
    /// Expression Rₓ(p), expanded to second order about p = 0.
    expression: RealMatrix<'p, S>,
}

impl<'p, S: Scalar> ManifoldVariable<'p, S> {
    #[track_caller]
    pub(crate) fn new(
        manifold: Rc<dyn Manifold<S>>,
        ambient_coordinates: RealMatrix<'p, S>,
        tangent_variables: RealMatrix<'p, S>,
    ) -> Self {
        assert!(
            !tangent_variables.is_empty(),
            "a manifold's tangent size must be at least one"
        );
        let expression = manifold.retraction_taylor(&ambient_coordinates, &tangent_variables);
        assert!(
            (expression.rows(), expression.cols())
                == (ambient_coordinates.rows(), ambient_coordinates.cols()),
            "Manifold::retraction_taylor() returned a {}×{} matrix, but points are {}×{}",
            expression.rows(),
            expression.cols(),
            ambient_coordinates.rows(),
            ambient_coordinates.cols()
        );
        Self {
            manifold,
            ambient_coordinates,
            tangent_variables,
            expression,
        }
    }

    /// Number of rows in the point.
    pub fn rows(&self) -> usize {
        self.expression.rows()
    }

    /// Number of columns in the point.
    pub fn cols(&self) -> usize {
        self.expression.cols()
    }

    /// Sets the point's value to the manifold's
    /// [`projection`](Manifold::projection) of `values`.
    ///
    /// # Panics
    ///
    /// Panics if `values` doesn't have the point's shape.
    #[track_caller]
    pub fn set_value(&self, values: &DMatrix<S>) {
        assert!(
            (self.rows(), self.cols()) == values.shape(),
            "matrix shape mismatch: {}×{} vs {}×{}",
            self.rows(),
            self.cols(),
            values.nrows(),
            values.ncols()
        );
        let values = self.manifold.projection(values);
        assert!(
            (self.rows(), self.cols()) == values.shape(),
            "Manifold::projection() returned a matrix with the wrong shape"
        );
        for row in 0..self.rows() {
            for col in 0..self.cols() {
                self.ambient_coordinates[(row, col)].set_leaf_value(values[(row, col)]);
            }
        }
    }

    pub(crate) fn ambient_coordinates(&self) -> &RealMatrix<'p, S> {
        &self.ambient_coordinates
    }

    /// Returns the point's value.
    pub fn value(&self) -> DMatrix<S> {
        self.ambient_coordinates.value_matrix()
    }

    /// Returns the point as an expression of its tangent variables.
    ///
    /// It's the retraction R(p) described in [`ManifoldPoint`]. Build the cost
    /// and constraints from it.
    pub fn expression(&self) -> &RealMatrix<'p, S> {
        &self.expression
    }
}

impl<'p, S: Scalar> ManifoldPoint<'p, S> for ManifoldVariable<'p, S> {
    fn tangent_displacement(&self) -> RealMatrix<'p, S> {
        // The point is R(p) and p is zero at the current value, so p is the
        // displacement
        self.tangent_variables.clone()
    }

    fn tangent_variables(&self) -> RealMatrix<'p, S> {
        self.tangent_variables.clone()
    }
}

impl<S: Scalar> fmt::Debug for ManifoldVariable<'_, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ManifoldVariable")
            .field("value", &self.value())
            .finish_non_exhaustive()
    }
}

/// Returns `x` divided by its norm.
///
/// # Panics
///
/// Panics if the norm isn't positive.
#[track_caller]
pub(crate) fn normalized<S: Scalar>(x: &DMatrix<S>) -> DMatrix<S> {
    let norm = norm(x.as_slice());
    assert!(
        norm > S::ZERO,
        "can't normalize a vector whose norm is {norm}"
    );
    x.map(|x| x / norm)
}

fn sum<S: Scalar>(terms: impl Iterator<Item = S>) -> S {
    terms.fold(S::ZERO, |sum, term| sum + term)
}

fn norm<S: Scalar>(x: &[S]) -> S {
    sum(x.iter().map(|&x| x * x)).sqrt()
}

/// Returns the n×1 vector [1, 0, …, 0]ᵀ.
fn first_unit_vector<S: Scalar>(n: usize) -> DMatrix<S> {
    DMatrix::from_fn(n, 1, |row, _| if row == 0 { S::ONE } else { S::ZERO })
}

/// Returns sin θ/θ.
fn sinc<S: Scalar>(θ: S) -> S {
    // sin(θ)/θ = 1 − θ²/6 + θ⁴/120 − …, so the first two terms are exact to
    // machine precision when θ⁴/120 < ε
    if θ < S::EPSILON.sqrt().sqrt() {
        S::ONE - θ * θ / S::from_f64(6.0)
    } else {
        θ.sin() / θ
    }
}

/// Returns atan2(n, w)/n for n ≥ 0.
fn atan2_over_n<S: Scalar>(n: S, w: S) -> S {
    // atan2(n, w)/n = 1/w (1 − n²/(3w²) + …), so the first two terms are exact
    // to machine precision when n⁴/(5w⁴) < ε
    if n < w * S::EPSILON.sqrt().sqrt() {
        (S::ONE - n * n / (S::from_f64(3.0) * w * w)) / w
    } else {
        n.atan2(w) / n
    }
}

/// Unit complex numbers (cos θ, sin θ), which represent SO(2), stored as 2×1
/// vectors.
///
/// The retraction is the exponential map R_z(p) = z exp(ip), which rotates z by p
/// radians. `log()` is its inverse, the logarithm map.
#[derive(Clone, Copy, Debug, Default)]
pub struct SO2Manifold;

impl<S: Scalar> Manifold<S> for SO2Manifold {
    fn initial_value(&self) -> DMatrix<S> {
        first_unit_vector(2)
    }

    fn tangent_size(&self) -> usize {
        1
    }

    fn projection(&self, m: &DMatrix<S>) -> DMatrix<S> {
        normalized(m)
    }

    fn retraction(&self, x: &DMatrix<S>, α: S, p: &DVector<S>) -> DMatrix<S> {
        // R_z(αp) = z exp(iαp)
        let (cos, sin) = ((α * p[0]).cos(), (α * p[0]).sin());
        normalized(&DMatrix::from_column_slice(
            2,
            1,
            &[cos * x[0] - sin * x[1], sin * x[0] + cos * x[1]],
        ))
    }

    fn log(&self, x: &DMatrix<S>, y: &DMatrix<S>) -> DVector<S> {
        // R_z(p) = z exp(ip) = w gives exp(ip) = z⁻¹w = z̄w, so p is z̄w's angle
        let sin = x[0] * y[1] - x[1] * y[0];
        let cos = x[0] * y[0] + x[1] * y[1];
        DVector::from_element(1, sin.atan2(cos))
    }

    fn retraction_taylor<'p>(
        &self,
        z: &RealMatrix<'p, S>,
        p: &RealMatrix<'p, S>,
    ) -> RealMatrix<'p, S> {
        // exp(ip) = cos p + i sin p = 1 − p²/2 + ip + O(p³), so
        //
        //   z exp(ip) = (z₀cos − z₁sin, z₀sin + z₁cos) + O(p³)
        //
        // with cos = 1 − p²/2 and sin = p.
        let cos = c::<S>(1.0) - p[0] * p[0] / c(2.0);
        let sin = p[0];
        RealMatrix::from([[z[0] * cos - z[1] * sin], [z[0] * sin + z[1] * cos]])
    }
}

/// Unit quaternions (w, x, y, z), which represent SO(3), stored as 4×1 vectors.
///
/// The retraction is the exponential map R_q(p) = q exp(p/2), which rotates q by
/// the rotation vector p in the body frame. `log()` is its inverse, the
/// logarithm map.
#[derive(Clone, Copy, Debug, Default)]
pub struct SO3Manifold;

/// Returns the Hamilton product of two quaternions in (w, x, y, z) order.
pub(crate) fn hamilton_product<T>(q: [T; 4], r: [T; 4]) -> [T; 4]
where
    T: Copy + std::ops::Add<Output = T> + std::ops::Sub<Output = T> + std::ops::Mul<Output = T>,
{
    let [w1, x1, y1, z1] = q;
    let [w2, x2, y2, z2] = r;
    [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]
}

impl<S: Scalar> Manifold<S> for SO3Manifold {
    fn initial_value(&self) -> DMatrix<S> {
        first_unit_vector(4)
    }

    fn tangent_size(&self) -> usize {
        3
    }

    fn projection(&self, m: &DMatrix<S>) -> DMatrix<S> {
        normalized(m)
    }

    fn retraction(&self, x: &DMatrix<S>, α: S, p: &DVector<S>) -> DMatrix<S> {
        // R_q(αp) = q exp(αp/2)
        //
        // exp(φ) = [cos‖φ‖, sin‖φ‖ φ/‖φ‖]
        let φ: [S; 3] = std::array::from_fn(|i| α / S::from_f64(2.0) * p[i]);
        let θ = norm(&φ);
        let sinc = sinc(θ);
        let r = [θ.cos(), sinc * φ[0], sinc * φ[1], sinc * φ[2]];

        // ‖qr‖ = ‖q‖‖r‖ = 1, so normalization only removes rounding error
        let q = [x[0], x[1], x[2], x[3]];
        normalized(&DMatrix::from_column_slice(4, 1, &hamilton_product(q, r)))
    }

    fn log(&self, x: &DMatrix<S>, y: &DMatrix<S>) -> DVector<S> {
        // R_q(p) = q exp(p/2) = y gives exp(p/2) = q⁻¹y = r, so p is r's
        // rotation vector. In the hemisphere r_w ≥ 0, with n = ‖r_u‖ and
        // θ = atan2(n, r_w),
        //
        //   p = 2θ/n r_u
        //
        // which is the geodesic distance 2θ times the unit rotation axis.
        let mut r = hamilton_product([x[0], -x[1], -x[2], -x[3]], [y[0], y[1], y[2], y[3]]);
        if r[0] < S::ZERO {
            r = r.map(|r| -r);
        }
        let k = S::from_f64(2.0) * atan2_over_n(norm(&r[1..]), r[0]);
        DVector::from_fn(3, |i, _| k * r[i + 1])
    }

    fn retraction_taylor<'p>(
        &self,
        q: &RealMatrix<'p, S>,
        p: &RealMatrix<'p, S>,
    ) -> RealMatrix<'p, S> {
        // R_q(p) = q exp(p/2), where
        //
        //   exp(p/2) = (cos(‖p‖/2), sin(‖p‖/2) p/‖p‖)
        //            = (1 − ‖p‖²/8, p/2) + O(‖p‖³)
        //
        // in (w, x, y, z) order.
        let two = c(2.0);
        let r = [
            c::<S>(1.0) - p.squared_norm() / c(8.0),
            p[0] / two,
            p[1] / two,
            p[2] / two,
        ];
        hamilton_product([q[0], q[1], q[2], q[3]], r)
            .into_iter()
            .collect()
    }
}

/// Unit sphere Sⁿ⁻¹ in ℝⁿ, with points stored as n×1 vectors.
///
/// The retraction is the exponential map Rₓ(p) = cos‖p‖ x + sin‖p‖ Bp/‖p‖, where
/// B is [`tangent_basis(x)`](Self::tangent_basis), which moves x along a great
/// circle by the angle ‖p‖. `log()` is its inverse, the logarithm map.
#[derive(Clone, Copy, Debug)]
pub struct SphereManifold {
    rows: usize,
}

impl SphereManifold {
    /// Creates a unit sphere in ℝⁿ, where n is `rows`. Its variables have an
    /// initial value of e₁ = [1, 0, …, 0]ᵀ.
    ///
    /// # Panics
    ///
    /// Panics if `rows` is less than two.
    #[track_caller]
    pub fn new(rows: usize) -> Self {
        assert!(rows >= 2, "a unit sphere needs at least two dimensions");
        Self { rows }
    }

    /// Returns an orthonormal basis for the tangent space of the unit sphere at
    /// the n×1 vector `x`, as the columns of an n×(n − 1) matrix.
    ///
    /// The tangent coordinates p of Rₓ(p) are coordinates in this basis.
    pub fn tangent_basis<S: Scalar>(x: &DMatrix<S>) -> DMatrix<S> {
        // Let v = x + sign(x₀)e₀, with sign(0) = 1, and P = I − vvᵀ/(1 + |x₀|).
        // Since ‖x‖ = 1,
        //
        //   ‖v‖² = ‖x‖² + 2sign(x₀)x₀ + 1 = 2(1 + |x₀|)
        //
        // so P = I − 2vvᵀ/‖v‖² is a Householder reflection, which is symmetric
        // and orthogonal. v₀ = x₀ + sign(x₀) = sign(x₀)(1 + |x₀|), so P's first
        // column is
        //
        //   Pe₀ = e₀ − v v₀/(1 + |x₀|) = e₀ − sign(x₀)v = −sign(x₀)x
        //
        // P's columns are orthonormal, so its other n − 1 columns are
        // orthonormal and orthogonal to x, and B = P[:, 1:n] is the basis.
        //
        // v₀ = x₀ + sign(x₀) adds two numbers with the same sign, so it has no
        // cancellation.
        let n = x.nrows();
        let mut v = x.clone();
        v[0] = v[0] + if x[0] >= S::ZERO { S::ONE } else { -S::ONE };
        let scale = S::ONE + x[0].abs();
        DMatrix::from_fn(n, n - 1, |row, col| {
            let identity = if row == col + 1 { S::ONE } else { S::ZERO };
            identity - v[row] * v[col + 1] / scale
        })
    }
}

impl<S: Scalar> Manifold<S> for SphereManifold {
    fn initial_value(&self) -> DMatrix<S> {
        first_unit_vector(self.rows)
    }

    fn tangent_size(&self) -> usize {
        self.rows - 1
    }

    fn projection(&self, m: &DMatrix<S>) -> DMatrix<S> {
        normalized(m)
    }

    fn retraction(&self, x: &DMatrix<S>, α: S, p: &DVector<S>) -> DMatrix<S> {
        // Rₓ(αp) = cos‖αp‖ x + sin‖αp‖ Bαp/‖αp‖
        //
        // x and Bαp/‖αp‖ are orthonormal, so this moves along the great circle
        // through x in the direction Bαp by the angle ‖αp‖.
        let basis = Self::tangent_basis(x);
        let θ = α * norm(p.as_slice());
        let (cos, sinc) = (θ.cos(), sinc(θ));

        // The result has unit norm, so normalization only removes rounding error
        normalized(&DMatrix::from_fn(self.rows, 1, |row, _| {
            let step = sum((0..p.len()).map(|col| basis[(row, col)] * p[col]));
            cos * x[row] + α * sinc * step
        }))
    }

    fn log(&self, x: &DMatrix<S>, y: &DMatrix<S>) -> DVector<S> {
        // With w = xᵀy and n = ‖Bᵀy‖, unit y = wx + BBᵀy, so the geodesic from x
        // to y has length θ = atan2(n, w) and leaves x along BBᵀy/n. Rₓ(p) moves
        // along that geodesic by the angle ‖p‖ when
        //
        //   p = θ/n Bᵀy
        let basis = Self::tangent_basis(x);
        let dot = |a: &[S], b: &[S]| sum(a.iter().zip(b).map(|(&a, &b)| a * b));
        let p = DVector::from_fn(self.rows - 1, |i, _| {
            dot(basis.column(i).as_slice(), y.as_slice())
        });
        let k = atan2_over_n(norm(p.as_slice()), dot(x.as_slice(), y.as_slice()));
        p.map(|p| k * p)
    }

    fn retraction_taylor<'p>(
        &self,
        x: &RealMatrix<'p, S>,
        p: &RealMatrix<'p, S>,
    ) -> RealMatrix<'p, S> {
        // cos‖p‖ = 1 − ‖p‖²/2 + O(‖p‖⁴) and sin‖p‖/‖p‖ = 1 + O(‖p‖²), so
        //
        //   Rₓ(p) = x + Bp − x‖p‖²/2 + O(‖p‖³)
        //
        // B is tangent_basis(x) as an expression of x; see there for the
        // derivation. With v = x + sign(x₀)e₀ and sign(0) = 1,
        //
        //   B = I[:, 1:n] − v v[1:n]ᵀ/(1 + |x₀|)
        let mut v = x.clone();
        v[0] += if_else(Condition::GreaterEqual, x[0], S::ZERO, S::ONE, -S::ONE);
        let scale = c::<S>(1.0) + x[0].abs();
        let basis = RealMatrix::from_fn(self.rows, self.rows - 1, |row, col| {
            let identity = c::<S>(if row == col + 1 { 1.0 } else { 0.0 });
            identity - v[row] * v[col + 1] / scale
        });
        x + basis * p - x * (squared_norm(p.as_slice()) / c(2.0))
    }
}
