// Copyright (c) Sleipnir contributors

//! Reverse mode autodiff library and NLP solver DSL, backed by the Sleipnir
//! C++ library.
//!
//! Build a [`Problem`] from decision variables, a cost, and constraints, then
//! solve it. The solver is chosen from the problem's structure.
//!
//! ```
//! use sleipnir::{Options, Problem, SolveStatus, constrain};
//!
//! let problem: Problem = Problem::new();
//!
//! let x = problem.real_decision_variable();
//! let y = problem.real_decision_variable_matrix(2, 1);
//!
//! problem.minimize(x * x + (y[0] - 3.0) * (y[0] - 3.0));
//! problem.subject_to(constrain!(x + y[1] == 1.0));
//! problem.subject_to(constrain!(-12.0 <= x <= 12.0));
//! problem.subject_to(constrain!(y >= 0.0));
//!
//! assert_eq!(problem.solve(&Options::default()), Ok(SolveStatus::Success));
//! assert!((y[0].value() - 3.0).abs() < 1e-6);
//! ```
//!
//! Decision variables can also be [`Complex`] numbers, [`UnitVector`]s,
//! rotations ([`Rotation2`], [`Rotation3`]), poses ([`Pose2`], [`Pose3`]), and
//! similarity transforms ([`Similarity2`], [`Similarity3`]). Implement
//! [`Manifold`] to define others.
//!
//! [`Ocp`] builds optimal control problems, and [`rk4`] integrates dynamics.
//! [`Problem::sensitivity`] differentiates a solution with respect to parameters,
//! and [`covariance`] propagates measurement noise to an estimate. [`Gradient`],
//! [`Jacobian`], and [`Hessian`] differentiate expressions, and [`multistart`]
//! solves from several initial guesses in parallel.

// Greek identifiers match the math
#![allow(mixed_script_confusables, confusable_idents)]

extern crate self as sleipnir;

mod autodiff;
mod complex;
mod complex_matrix;
mod constraints;
mod estimation;
mod ffi;
mod geometry;
mod linalg;
mod manifold;
mod matrix_ops;
mod multistart;
mod ocp;
mod pose;
mod problem;
mod real;
mod real_matrix;
mod real_submatrix;
mod rk4;
mod rotation;
mod scalar;
mod similarity;
mod solve;
mod trig_series;
mod twist;
mod unit_vector;

pub use autodiff::{Gradient, Hessian, Jacobian};
pub use complex::{Complex, complex_if_else};
pub use complex_matrix::ComplexMatrix;
pub use constraints::{
    Compare, ConstraintOperand, Constraints, EqualityConstraints, Equals, InequalityConstraints,
};
pub use estimation::{cauchy_loss, covariance, geman_mcclure_loss, pseudo_huber_loss};
pub use manifold::{
    Manifold, ManifoldPoint, ManifoldVariable, SO2Manifold, SO3Manifold, SphereManifold,
};
pub use multistart::{MultistartResult, multistart};
pub use nalgebra;
pub use nalgebra_sparse;
pub use ocp::{DynamicsType, Ocp, OcpConfig, TimestepMethod, TranscriptionMethod};
pub use pose::{Pose2, Pose3};
pub use problem::Problem;
pub use real::{Condition, ExpressionType, Real, if_else};
pub use real_matrix::{RealMatrix, cross};
pub use real_submatrix::{RealSubmatrix, RealSubmatrixMut, Slice, ViewRange};
pub use rk4::{DynamicsResult, State, StateDerivative, StateValue, rk4};
pub use rotation::{Rotation2, Rotation3};
pub use scalar::Scalar;
pub use similarity::{Similarity2, Similarity3};
pub use solve::{IterationInfo, Options, SolveError, SolveStatus};
pub use twist::{SimilarityTwist2, SimilarityTwist3, Twist2, Twist3};
pub use unit_vector::UnitVector;

/// Builds constraints from a comparison.
///
/// `lhs == rhs` returns [`EqualityConstraints`], and `lhs <= rhs` or
/// `lhs >= rhs` returns [`InequalityConstraints`]. Inequalities can be
/// chained, e.g., `lower <= x <= upper`, and each operand is evaluated once.
///
/// Operands are [`ConstraintOperand`]s: floats of the problem's scalar
/// type, [`Real`]s, [`RealMatrix`]es, nested arrays, nalgebra matrices, or
/// references to any of these. At least one side of each comparison must not be
/// a plain float. Matrices are compared
/// elementwise, and scalars and [`Real`]s are broadcast against matrices.
/// Scalar literals must be floating-point (`0.0`, not `0`).
///
/// `==` also works between two complex numbers, unit vectors, rotations, poses,
/// twists, or similarity transforms.
///
/// The macro expands to the [`Equals`] and [`Compare`] methods, which can also be
/// called directly.
///
/// ```
/// use sleipnir::{Problem, constrain};
///
/// let problem: Problem = Problem::new();
/// let x = problem.real_decision_variable();
/// let y = problem.real_decision_variable();
///
/// problem.subject_to(constrain!(x + y == 1.0));
/// problem.subject_to(constrain!(x * x <= y));
/// problem.subject_to(constrain!(0.0 <= x <= 1.0));
/// ```
#[doc(inline)]
pub use sleipnir_macros::constrain;

#[doc(hidden)]
pub mod __private {
    pub use crate::constraints::chain;
}

/// Invalid `constrain!` uses.
///
/// Inequalities must be non-strict:
///
/// ```compile_fail
/// # let problem: sleipnir::Problem = sleipnir::Problem::new();
/// # let x = problem.real_decision_variable();
/// sleipnir::constrain!(x < 1.0);
/// ```
///
/// ```compile_fail
/// # let problem: sleipnir::Problem = sleipnir::Problem::new();
/// # let x = problem.real_decision_variable();
/// sleipnir::constrain!(x > 1.0);
/// ```
///
/// `!=` isn't a constraint:
///
/// ```compile_fail
/// # let problem: sleipnir::Problem = sleipnir::Problem::new();
/// # let x = problem.real_decision_variable();
/// sleipnir::constrain!(x != 1.0);
/// ```
///
/// A comparison is required:
///
/// ```compile_fail
/// # let problem: sleipnir::Problem = sleipnir::Problem::new();
/// # let x = problem.real_decision_variable();
/// sleipnir::constrain!(x + 1.0);
/// ```
///
/// ```compile_fail
/// # let problem: sleipnir::Problem = sleipnir::Problem::new();
/// # let mut x = problem.real_decision_variable();
/// sleipnir::constrain!(x = 1.0);
/// ```
///
/// ```compile_fail
/// sleipnir::constrain!();
/// ```
///
/// Operands can't be empty:
///
/// ```compile_fail
/// # let problem: sleipnir::Problem = sleipnir::Problem::new();
/// # let x = problem.real_decision_variable();
/// sleipnir::constrain!(x >=);
/// ```
///
/// Equalities can't be chained:
///
/// ```compile_fail
/// # let problem: sleipnir::Problem = sleipnir::Problem::new();
/// # let x = problem.real_decision_variable();
/// # let y = problem.real_decision_variable();
/// sleipnir::constrain!(x == y == 1.0);
/// ```
///
/// Chained inequalities must point the same way:
///
/// ```compile_fail
/// # let problem: sleipnir::Problem = sleipnir::Problem::new();
/// # let x = problem.real_decision_variable();
/// sleipnir::constrain!(0.0 <= x >= 1.0);
/// ```
///
/// At least one side must be a variable:
///
/// ```compile_fail
/// sleipnir::constrain!(1.0 >= 2.0);
/// ```
///
/// Integer literals aren't scalars:
///
/// ```compile_fail
/// # let problem: sleipnir::Problem = sleipnir::Problem::new();
/// # let x = problem.real_decision_variable();
/// sleipnir::constrain!(x >= 0);
/// ```
///
/// Scalar types can't be mixed:
///
/// ```compile_fail
/// # let problem: sleipnir::Problem<f32> = sleipnir::Problem::new();
/// # let x = problem.real_decision_variable();
/// sleipnir::constrain!(x >= 0.0_f64);
/// ```
///
/// Rotations and poses have no inequality constraints:
///
/// ```compile_fail
/// # let problem: sleipnir::Problem = sleipnir::Problem::new();
/// # let r = problem.rotation2_decision_variable();
/// sleipnir::constrain!(r <= sleipnir::Rotation2::new(1.0));
/// ```
///
/// Problems can't be sent to other threads:
///
/// ```compile_fail,E0277
/// let problem: sleipnir::Problem = sleipnir::Problem::new();
/// std::thread::spawn(move || drop(problem));
/// ```
///
/// Variables can't outlive their problem:
///
/// ```compile_fail
/// let x = {
///     let problem: sleipnir::Problem = sleipnir::Problem::new();
///     problem.real_decision_variable()
/// };
/// ```
#[cfg(doctest)]
pub struct CompileFailTests;
