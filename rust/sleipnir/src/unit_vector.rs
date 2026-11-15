// Copyright (c) Sleipnir contributors

use std::ops::{Deref, Neg};

use crate::constraints::Residuals;
use crate::geometry::c;
use crate::manifold::normalized;
use crate::trig_series::atan2_over_norm;
use crate::{ManifoldPoint, ManifoldVariable, Real, RealMatrix, Scalar, SphereManifold};

/// Unit-length column vector.
///
/// Unit vectors are created by
/// [`Problem::unit_vector_decision_variable`](crate::Problem::unit_vector_decision_variable),
/// which keeps them on the unit sphere during the solve, from constant vectors
/// with [`new`](Self::new), and by operations that preserve unit length, like
/// negation and rotation.
///
/// It dereferences to a [`RealMatrix`] with read-only elements, so `&*n` is an
/// operand in matrix expressions.
///
/// A unit vector's tangent coordinates are in an orthonormal basis of its
/// tangent space, which depends on its current value.
///
/// ```
/// use sleipnir::{Options, Problem, constrain};
///
/// // Highest point on the unit sphere in the plane x = 0.6
/// let problem: Problem = Problem::new();
/// let n = problem.unit_vector_decision_variable(3);
/// problem.maximize(n[2]);
/// problem.subject_to(constrain!(n[0] == 0.6));
/// n.set_value([[1.0], [1.0], [1.0]]);
/// problem.solve(&Options::default()).unwrap();
///
/// assert!((n[2].value() - 0.8).abs() < 1e-6);
/// ```
#[derive(Clone, Debug)]
pub struct UnitVector<'p, S: Scalar> {
    elements: RealMatrix<'p, S>,
    /// Decision variable or parameter, if the unit vector is one.
    variable: Option<ManifoldVariable<'p, S>>,
}

/// Returns the normalized values of an n×1 vector.
#[track_caller]
fn normalized_values<'q, S: Scalar>(values: impl Into<RealMatrix<'q, S>>) -> nalgebra::DMatrix<S> {
    let values = values.into();
    assert!(
        values.cols() == 1,
        "a unit vector must be a column vector, got {}×{}",
        values.rows(),
        values.cols()
    );
    normalized(&values.value_matrix())
}

impl<'p, S: Scalar> UnitVector<'p, S> {
    /// Creates a constant unit vector from the normalized values of a column
    /// vector.
    ///
    /// # Panics
    ///
    /// Panics if `values` isn't a column vector or its norm is zero.
    #[track_caller]
    pub fn new<'q>(values: impl Into<RealMatrix<'q, S>>) -> Self {
        Self::from_unit((&normalized_values(values)).into())
    }

    /// Wraps a vector that's already unit-length.
    pub(crate) fn from_unit(elements: RealMatrix<'p, S>) -> Self {
        Self {
            elements,
            variable: None,
        }
    }

    pub(crate) fn from_variable(variable: ManifoldVariable<'p, S>) -> Self {
        Self {
            elements: variable.expression().clone(),
            variable: Some(variable),
        }
    }

    /// Sets the unit vector's value to the normalized values of a column vector.
    ///
    /// # Panics
    ///
    /// Panics if `values` has the wrong shape or its norm is zero, or this isn't
    /// a decision variable or parameter.
    #[track_caller]
    pub fn set_value<'q>(&self, values: impl Into<RealMatrix<'q, S>>) {
        self.variable("set the value of")
            .set_value(&normalized_values(values));
    }

    #[track_caller]
    fn variable(&self, action: &str) -> &ManifoldVariable<'p, S> {
        self.variable.as_ref().unwrap_or_else(|| {
            panic!("can't {action} a unit vector that isn't a decision variable or parameter")
        })
    }
}

impl<'p, S: Scalar> Deref for UnitVector<'p, S> {
    type Target = RealMatrix<'p, S>;

    fn deref(&self) -> &RealMatrix<'p, S> {
        &self.elements
    }
}

impl<'p, S: Scalar> ManifoldPoint<'p, S> for UnitVector<'p, S> {
    fn tangent_displacement(&self) -> RealMatrix<'p, S> {
        SphereManifold::tangent_basis(&self.value_matrix()).transpose() * &self.elements
    }

    fn tangent_variables(&self) -> RealMatrix<'p, S> {
        self.variable("get the tangent variables of")
            .tangent_variables()
    }
}

impl<'p, S: Scalar> Neg for UnitVector<'p, S> {
    type Output = Self;

    fn neg(self) -> Self {
        Self::from_unit(-&self.elements)
    }
}

impl<'p, S: Scalar> Neg for &UnitVector<'p, S> {
    type Output = UnitVector<'p, S>;

    fn neg(self) -> UnitVector<'p, S> {
        UnitVector::from_unit(-&self.elements)
    }
}

/// Returns the sphere's logarithm map log_b(a) in an orthonormal basis of b's
/// tangent space.
#[track_caller]
fn sphere_log<'p, S: Scalar>(a: &RealMatrix<'p, S>, b: &RealMatrix<'p, S>) -> Vec<Real<'p, S>> {
    assert!(
        a.rows() == b.rows(),
        "unit vector size mismatch: {} vs {}",
        a.rows(),
        b.rows()
    );

    // With w = a·b and a's component orthogonal to b r = a − wb,
    //
    //   log_b(a) = atan2(‖r‖, w)/‖r‖ r
    let w = a.dot(b);
    let r = a - b * w;
    let log = &r * atan2_over_norm(r.squared_norm(), w);

    // The Householder reflection H = I − 2vvᵀ/vᵀv with v = b + s eₚ maps b to
    // −s eₚ, so its other columns are an orthonormal basis of b's tangent space.
    // Choosing eₚ as b's largest axis and s as that element's sign keeps vᵀv ≥ 2
    // near b's current value.
    let b_values = b.values();
    let mut p = 0;
    for i in 1..b.rows() {
        if b_values[i].abs() > b_values[p].abs() {
            p = i;
        }
    }
    let mut v = b.clone();
    v[p] += if b_values[p] >= S::ZERO {
        S::ONE
    } else {
        -S::ONE
    };

    // Column j of H dotted with log_b(a) is log_j − 2vⱼ(vᵀlog)/vᵀv
    let scale = v.dot(&log) * c(2.0) / v.squared_norm();
    (0..b.rows())
        .filter(|&j| j != p)
        .map(|j| log[j] - v[j] * scale)
        .collect()
}

impl<'p, S: Scalar> Residuals<'p, S> for UnitVector<'p, S> {
    #[track_caller]
    fn residuals(&self, rhs: &Self) -> Vec<Real<'p, S>> {
        let is_constant = |v: &Self| v.iter().all(Real::is_constant);

        // Build the basis around a constant operand, since its value can't change
        if is_constant(self) && !is_constant(rhs) {
            sphere_log(rhs, self)
        } else {
            sphere_log(self, rhs)
        }
    }
}
