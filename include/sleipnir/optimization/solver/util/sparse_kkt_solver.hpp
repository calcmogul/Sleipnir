// Copyright (c) Sleipnir contributors

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

#include <Eigen/Core>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseCore>

#include "sleipnir/optimization/solver/util/regularization_limits.hpp"
#include "sleipnir/optimization/solver/util/ruiz_equilibration.hpp"

namespace slp {

/// Solves a sparse KKT system.
///
/// Applies regularization so the solution is a descent direction.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class SparseKKTSolver {
 public:
  /// Type alias for dense vector.
  using DenseVector = Eigen::VectorX<Scalar>;
  /// Type alias for sparse matrix.
  using SparseMatrix = Eigen::SparseMatrix<Scalar>;

  /// Constructs a SparseKKTSolver instance.
  ///
  /// @param num_decision_variables The number of decision variables in the
  ///     system.
  /// @param num_equality_constraints The number of equality constraints in the
  ///     system.
  SparseKKTSolver(int num_decision_variables, int num_equality_constraints)
      : m_num_decision_variables{num_decision_variables},
        m_num_equality_constraints{num_equality_constraints} {
    using std::sqrt;

    // Start with a pivot threshold of √ε, which accepts diagonal pivots that
    // are tiny relative to their off-diagonal entries (e.g., when the Hessian
    // is negligible relative to the constraint Jacobian). Each of these pivots
    // grows entries of L by up to 1/√ε. The factorization then typically keeps
    // about half the digits, and iterative refinement recovers the rest.
    m_solver.setPivotThreshold(sqrt(std::numeric_limits<Scalar>::epsilon()));
  }

  /// Reports whether previous computation was successful.
  ///
  /// @return Whether previous computation was successful.
  Eigen::ComputationInfo info() const { return m_info; }

  /// Computes the factorization of the KKT matrix.
  ///
  /// The matrix's symbolic factorization is reused in subsequent calls, so
  /// subsequent calls must be given a matrix with the same sparsity pattern.
  ///
  /// @param lhs Left-hand side of the system.
  /// @return The factorization.
  SparseKKTSolver& compute(const SparseMatrix& lhs) {
    // Regularization with zeros ensures the pattern analysis in the sparse
    // solver is reused by all factorizations
    m_unregularized_lhs = lhs + regularization(Scalar(0), Scalar(0));

    if (!m_analyzed_pattern) {
      m_scaled_lhs = m_unregularized_lhs;
      m_solver.analyzePattern(m_scaled_lhs);
      m_analyzed_pattern = true;
    }

    // Save the regularization state so solve() can repeat this factorization
    // with a larger pivot threshold
    m_compute_δ = m_prev_δ;
    m_compute_γ = m_prev_γ;

    factorize_regularized();

    return *this;
  }

  /// Solves the system of equations.
  ///
  /// @param rhs Right-hand side of the system.
  /// @return The solution.
  DenseVector solve(const DenseVector& rhs) {
    using std::pow;

    // A stable factorization with iterative refinement reaches a backward error
    // of a small multiple of ε
    const Scalar max_backward_error =
        pow(std::numeric_limits<Scalar>::epsilon(), Scalar(2) / Scalar(3));

    constexpr Scalar max_pivot_threshold(0.01);

    Scalar residual_norm;
    DenseVector x = refined_solve(rhs, residual_norm);

    // The backward error of a non-finite right-hand side says nothing about the
    // factorization, so its solution is returned as is
    if (!rhs.allFinite()) {
      return x;
    }

    // If the solution is inaccurate, refactor the matrix from the last
    // compute() with a larger pivot threshold and solve again
    while (m_can_raise_pivot_threshold &&
           m_solver.pivotThreshold() < max_pivot_threshold &&
           backward_error(rhs, x, residual_norm) > max_backward_error) {
      const Scalar prev_pivot_threshold = m_solver.pivotThreshold();
      m_solver.setPivotThreshold(
          std::min(prev_pivot_threshold * Scalar(100), max_pivot_threshold));

      factorize_regularized();

      if (m_info != Eigen::Success) {
        // Restore the previous factorization so later solves with it (e.g.,
        // second-order corrections) still work, return its solution, and keep
        // its pivot threshold from now on. info() still reports success
        // afterward.
        m_solver.setPivotThreshold(prev_pivot_threshold);
        factorize_regularized();
        m_can_raise_pivot_threshold = false;
        return x;
      }

      x = refined_solve(rhs, residual_norm);
    }

    return x;
  }

  /// Solves the system of equations.
  ///
  /// @param rhs Right-hand side of the system.
  /// @return The solution.
  template <typename Rhs>
  DenseVector solve(const Eigen::SparseMatrixBase<Rhs>& rhs) {
    return solve(rhs.toDense());
  }

  /// Returns the Hessian regularization factor.
  ///
  /// @return Hessian regularization factor.
  Scalar hessian_regularization() const { return m_prev_δ; }

  /// Returns the constraint Jacobian regularization factor.
  ///
  /// @return Constraint Jacobian regularization factor.
  Scalar constraint_jacobian_regularization() const { return m_prev_γ; }

 private:
  using Solver = Eigen::MultifrontalLDLT<SparseMatrix, Eigen::Lower>;

  Solver m_solver;
  bool m_analyzed_pattern = false;

  /// The lower triangle of the matrix from the last compute(), with its
  /// diagonal stored.
  SparseMatrix m_unregularized_lhs;

  /// The most recently factorized KKT matrix's lower triangle.
  SparseMatrix m_lhs;

  /// The most recently factorized KKT matrix's ∞-norm.
  Scalar m_lhs_norm{0};

  /// The lower triangle of S lhs S, where S is the equilibration.
  SparseMatrix m_scaled_lhs;

  /// The equilibration S.
  RuizEquilibration<Scalar> m_equilibration;

  Eigen::ComputationInfo m_info = Eigen::Success;

  /// The number of decision variables in the system.
  int m_num_decision_variables = 0;

  /// The number of equality constraints in the system.
  int m_num_equality_constraints = 0;

  /// The value of δ from the previous run of compute().
  Scalar m_prev_δ{0};

  /// The value of γ from the previous run of compute().
  Scalar m_prev_γ{0};

  /// The value of m_prev_δ when compute() was last called.
  Scalar m_compute_δ{0};

  /// The value of m_prev_γ when compute() was last called.
  Scalar m_compute_γ{0};

  /// Whether solve() raises the pivot threshold when its solution is
  /// inaccurate.
  bool m_can_raise_pivot_threshold = true;

  /// Factorizes the matrix from the last compute(), regularizing it until it
  /// has the ideal inertia.
  void factorize_regularized() {
    m_prev_δ = m_compute_δ;
    m_prev_γ = m_compute_γ;

    // Threshold pivoting with 2x2 blocks is stable for indefinite matrices in
    // practice, so the unregularized system is accepted whenever its inertia is
    // ideal
    m_lhs = m_unregularized_lhs;
    factorize();
    if (m_info == Eigen::Success && has_ideal_inertia()) {
      m_prev_δ = Scalar(0);
      m_prev_γ = Scalar(0);
      return;
    }

    // We'll give lhs the correct inertia by adding [δI, 0; 0, −γI] where δ and
    // γ regularize the Hessian and equality constraint Jacobian respectively.

    // The minimum nonzero Hessian regularization
    const Scalar δ_min = min_hessian_regularization<Scalar>();

    // The maximum constraint regularization. Larger values distort the equality
    // constraint Jacobian more than they help a rank-deficient one.
    const Scalar γ_max = max_constraint_regularization<Scalar>();

    // The initial nonzero constraint regularization
    const Scalar γ_initial = min_constraint_regularization<Scalar>();

    // If the previous δ was zero, attempt a small value. Otherwise, attempt a
    // smaller value than the previous δ so δ trends downward. δ has a floor
    // because when regularization is needed, δ is the only curvature in some
    // directions, so the KKT matrix's smallest eigenvalues shrink with δ. Too
    // small a δ makes the matrix ill-conditioned, which amplifies the
    // factorization's rounding error in the solution, and eventually makes the
    // factorization's pivots near-singular.
    Scalar δ = m_prev_δ == Scalar(0) ? Scalar(1e-4)
                                     : std::max(m_prev_δ / Scalar(2), δ_min);

    // Start γ at zero to avoid distorting the equality constraint Jacobian. It
    // only needs to be nonzero if the Jacobian turns out to be rank-deficient.
    Scalar γ(0);

    while (true) {
      m_lhs = m_unregularized_lhs + regularization(δ, γ);
      factorize();

      const bool singular =
          m_info != Eigen::Success || has_near_singular_pivot();

      if (singular && γ == Scalar(0)) {
        // If the KKT matrix is singular and γ = 0, increase γ to potentially
        // compensate for a rank-deficient equality constraint Jacobian
        γ = γ_initial;
      } else if (singular ||
                 m_solver.numPositive() > m_num_decision_variables) {
        // If the KKT matrix is singular or has too many positive eigenvalues,
        // increase δ and γ to drive all eigenvalues away from zero. The latter
        // can only come from rounding error when γ > 0 or Aₑ has full row
        // rank, since each equality constraint then contributes a negative
        // eigenvalue.
        δ *= Scalar(10);
        γ = γ == Scalar(0) ? γ_initial : std::min(γ * Scalar(10), γ_max);
      } else if (m_solver.numNegative() > m_num_equality_constraints) {
        // If there's too many negative eigenvalues, increase δ to add more
        // positive eigenvalues
        δ *= Scalar(10);
      } else {
        // If the inertia is ideal, report success
        m_prev_δ = δ;
        m_prev_γ = γ;
        return;
      }

      // If the lhs perturbation is too high, report failure. This can be caused
      // by ill-conditioning.
      if (δ > Scalar(1e20) || γ > Scalar(1e20)) {
        m_info = Eigen::NumericalIssue;
        m_prev_δ = δ;
        m_prev_γ = γ;
        return;
      }
    }
  }

  /// Solves the system of equations with the most recent factorization and
  /// iterative refinement.
  ///
  /// @param b Right-hand side of the system.
  /// @param[out] residual_norm The solution's residual norm ‖b − Ax‖₂.
  /// @return The solution.
  DenseVector refined_solve(const DenseVector& b, Scalar& residual_norm) const {
    using std::pow;

    const auto A = m_lhs.template selfadjointView<Eigen::Lower>();

    DenseVector x = solve_factorized(b);
    DenseVector r = b - A * x;

    // The factorization is stable, but the matrix's conditioning amplifies its
    // rounding error in the solution, so apply iterative refinement with the
    // same factorization
    constexpr int max_refinement_steps = 3;

    // Stop once the relative residual is ε^(3/4), which is halfway (on a log
    // scale) between the solver's default tolerance of √ε and the
    // factorization's rounding error floor of a small multiple of ε
    const Scalar refinement_tolerance =
        pow(std::numeric_limits<Scalar>::epsilon(), Scalar(0.75));
    const Scalar max_residual_norm = refinement_tolerance * b.norm();

    for (int i = 0; i < max_refinement_steps; ++i) {
      if (r.norm() <= max_residual_norm) {
        break;
      }
      x += solve_factorized(r);
      r = b - A * x;
    }

    residual_norm = r.norm();
    return x;
  }

  /// Returns a solution's backward error with respect to the most recently
  /// factorized KKT matrix.
  ///
  ///   ‖b − Ax‖₂ / (‖A‖_∞‖x‖₂ + ‖b‖₂)
  ///
  /// This is at most the solution's relative residual ‖b − Ax‖₂ / ‖b‖₂, so a
  /// solution that meets refined_solve()'s tolerance has a backward error of at
  /// most that tolerance.
  ///
  /// @param b Right-hand side of the system.
  /// @param x Solution of the system.
  /// @param residual_norm The solution's residual norm ‖b − Ax‖₂.
  /// @return The backward error.
  Scalar backward_error(const DenseVector& b, const DenseVector& x,
                        Scalar residual_norm) const {
    using std::isnan;

    const Scalar denom = m_lhs_norm * x.norm() + b.norm();
    if (denom == Scalar(0)) {
      return Scalar(0);
    }

    const Scalar error = residual_norm / denom;

    // Treat NaN as an unbounded backward error
    return isnan(error) ? std::numeric_limits<Scalar>::infinity() : error;
  }

  /// Factorizes the KKT matrix in m_lhs.
  ///
  /// The pivot tests compare a column's entries with each other, so a large
  /// entry in a row that isn't fully summed yet (e.g., a timestep variable
  /// shared by every dynamics constraint) can delay pivots all the way up the
  /// elimination tree. To avoid that, this factors S lhs S, where S is a Ruiz
  /// equilibration.
  void factorize() {
    using std::abs;

    // ‖lhs‖_∞ is the largest absolute row sum of the full symmetric matrix
    DenseVector row_sums = DenseVector::Zero(m_lhs.rows());
    for (int k = 0; k < m_lhs.outerSize(); ++k) {
      for (typename SparseMatrix::InnerIterator it{m_lhs, k}; it; ++it) {
        row_sums[it.row()] += abs(it.value());
        if (it.row() != it.col()) {
          row_sums[it.col()] += abs(it.value());
        }
      }
    }
    m_lhs_norm = row_sums.size() > 0 ? row_sums.maxCoeff() : Scalar(0);

    m_equilibration.compute(m_lhs);
    m_equilibration.apply(m_lhs, m_scaled_lhs);
    m_solver.factorize(m_scaled_lhs);
    m_info = m_solver.info();
  }

  /// Solves the system of equations with the most recent factorization.
  ///
  /// @param rhs Right-hand side of the system.
  /// @return The solution.
  DenseVector solve_factorized(const DenseVector& rhs) const {
    const auto& S = m_equilibration.scale();
    DenseVector x = m_solver.solve(rhs.cwiseProduct(S));
    x.array() *= S.array();
    return x;
  }

  /// Returns whether the most recently factorized KKT matrix has the ideal
  /// inertia.
  ///
  /// @return Whether the most recently factorized KKT matrix has the ideal
  ///     inertia.
  bool has_ideal_inertia() const {
    return !has_near_singular_pivot() &&
           m_solver.numPositive() == m_num_decision_variables &&
           m_solver.numNegative() == m_num_equality_constraints;
  }

  /// Returns whether the most recent factorization of the KKT matrix has a
  /// near-singular pivot.
  ///
  /// @return Whether the most recent factorization of the KKT matrix has a
  ///     near-singular pivot.
  bool has_near_singular_pivot() const {
    using std::abs;
    using std::hypot;

    const Scalar threshold = near_singular_pivot_threshold<Scalar>();

    const auto& D = m_solver.vectorD();
    const auto& D_sub = m_solver.subDiagonal();
    const auto& rows = m_solver.permutationPinv().indices();
    const auto& S = m_equilibration.scale();

    // This treats NaN as near zero
    auto is_near_zero = [&](Scalar λ) { return !(abs(λ) > threshold); };

    // Check each of D's 1x1 and 2x2 pivots for near-singularity
    for (int k = 0; k < D.size(); ++k) {
      const Scalar s = S[rows[k]];
      if (D_sub[k] != Scalar(0)) {
        const Scalar s_next = S[rows[k + 1]];

        // The eigenvalues of the 2x2 block [a  b; b  c] are the roots of its
        // characteristic polynomial.
        //
        //   det([a − λ  b; b  c − λ]) = (a − λ)(c − λ) − b²
        //                             = λ² − (a + c)λ + (ac − b²)
        //
        //   λ = (a + c)/2 ± r where r = √(((a − c)/2)² + b²)
        //
        // Let λ₁ be the root farther from zero, so only the other root λ₂ needs
        // checking. λ₁'s two terms have the same sign, so it has no
        // cancellation. The two terms of λ₂ have opposite signs, so λ₂ loses
        // accuracy if |a| >> |c|. Instead, compute λ₂ from λ₁ and the product
        // of the roots.
        //
        //   λ₁λ₂ = ((a + c)/2 + r)((a + c)/2 − r)
        //   λ₂ = (a/λ₁)c − (b/λ₁)b
        //
        // The factorization is of S lhs S, so we unscale D's entries by S so
        // the threshold is applied to lhs's pivots instead.
        const Scalar a = D[k] / (s * s);
        const Scalar b = D_sub[k] / (s * s_next);
        const Scalar c = D[k + 1] / (s_next * s_next);
        const Scalar mid = (a + c) / Scalar(2);
        const Scalar r = hypot((a - c) / Scalar(2), abs(b));
        const Scalar λ = mid >= Scalar(0) ? mid + r : mid - r;
        if (is_near_zero((a / λ) * c - (b / λ) * b)) {
          return true;
        }
        ++k;
      } else if (is_near_zero(D[k] / (s * s))) {
        return true;
      }
    }

    return false;
  }

  /// Returns regularization matrix.
  ///
  ///   [δI    0]
  ///   [ 0  −γI]
  ///
  /// @param δ The Hessian regularization factor.
  /// @param γ The equality constraint Jacobian regularization factor.
  /// @return Regularization matrix.
  SparseMatrix regularization(Scalar δ, Scalar γ) const {
    DenseVector vec{m_num_decision_variables + m_num_equality_constraints};
    vec.segment(0, m_num_decision_variables).setConstant(δ);
    vec.segment(m_num_decision_variables, m_num_equality_constraints)
        .setConstant(-γ);

    return SparseMatrix{vec.asDiagonal()};
  }
};

}  // namespace slp
