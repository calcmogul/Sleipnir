// Copyright (c) Sleipnir contributors

#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <span>
#include <tuple>
#include <utility>

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <gch/small_vector.hpp>

#include "sleipnir/optimization/solver/control_flow.hpp"
#include "sleipnir/optimization/solver/detail/append_as_triplets.hpp"
#include "sleipnir/optimization/solver/exit_status.hpp"
#include "sleipnir/optimization/solver/ipm_matrix_callbacks.hpp"
#include "sleipnir/optimization/solver/iterates.hpp"
#include "sleipnir/optimization/solver/iteration_info.hpp"
#include "sleipnir/optimization/solver/options.hpp"
#include "sleipnir/optimization/solver/problem_scaling.hpp"
#include "sleipnir/optimization/solver/product_manifold.hpp"
#include "sleipnir/optimization/solver/sqp_matrix_callbacks.hpp"
#include "sleipnir/util/detail/print_diagnostics.hpp"

namespace slp {

template <typename Scalar>
ExitStatus ipm(
    const IPMMatrixCallbacks<Scalar>& matrix_callbacks, bool is_nlp,
    std::span<std::function<ControlFlow(const IterationInfo<Scalar>& info)>>
        iteration_callbacks,
    const Options<Scalar>& options, bool in_feasibility_restoration,
#ifdef SLEIPNIR_ENABLE_BOUND_PROJECTION
    const Eigen::ArrayX<bool>& bound_constraint_mask,
#endif
    IPMIterates<Scalar>& iterates, Scalar& sqrt_μ, int& iterations);

}  // namespace slp

namespace slp::detail {

/// Computes initial values for p and n in feasibility restoration.
///
/// @tparam Scalar Scalar type.
/// @param[in] c The constraint violation.
/// @param[in] ρ Scaling parameter.
/// @param[in] μ Barrier parameter.
/// @return Tuple of positive and negative constraint relaxation slack variables
///     respectively.
template <typename Scalar>
std::tuple<Eigen::VectorX<Scalar>, Eigen::VectorX<Scalar>> compute_p_n(
    const Eigen::VectorX<Scalar>& c, Scalar ρ, Scalar μ) {
  // From equation (33) of [2]:
  //                       ______________________
  //       μ − ρ c(x)     /(μ − ρ c(x))²   μ c(x)
  //   n = −−−−−−−−−− +  / (−−−−−−−−−−)  + −−−−−−     (1)
  //           2ρ       √  (    2ρ    )      2ρ
  //
  // The quadratic formula:
  //             ________
  //       -b + √b² - 4ac
  //   x = −−−−−−−−−−−−−−                             (2)
  //             2a
  //
  // Rearrange (1) to fit the quadratic formula better:
  //                     _________________________
  //       μ - ρ c(x) + √(μ - ρ c(x))² + 2ρ μ c(x)
  //   n = −−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−
  //                         2ρ
  //
  // Solve for coefficients:
  //
  //   a = ρ                                          (3)
  //   b = ρ c(x) - μ                                 (4)
  //
  //   -4ac = 2ρ μ c(x)
  //   -4(ρ)c = 2ρ μ c(x)
  //   -4c = 2μ c(x)
  //   c = -μ c(x)/2                                  (5)
  //
  //   p = c(x) + n                                   (6)

  using DenseVector = Eigen::VectorX<Scalar>;

  using std::sqrt;

  DenseVector p{c.rows()};
  DenseVector n{c.rows()};
  for (int row = 0; row < p.rows(); ++row) {
    Scalar _a = ρ;
    Scalar _b = ρ * c[row] - μ;
    Scalar _c = -μ * c[row] / Scalar(2);

    n[row] = (-_b + sqrt(_b * _b - Scalar(4) * _a * _c)) / (Scalar(2) * _a);
    p[row] = c[row] + n[row];
  }

  return {std::move(p), std::move(n)};
}

/// Finds the iterate that minimizes the constraint violation while not
/// deviating too far from the starting point. This is a fallback procedure when
/// the normal Sequential Quadratic Programming method fails to converge to a
/// feasible point.
///
/// @tparam Scalar Scalar type.
/// @param[in] matrix_callbacks Matrix callbacks.
/// @param[in] is_nlp If true, the solver uses a more conservative barrier
///     parameter reduction strategy that's more reliable on NLPs. Pass false
///     for problems with quadratic or lower-order cost and linear or
///     lower-order constraints.
/// @param[in] iteration_callbacks The list of callbacks to call at the
///     beginning of each iteration.
/// @param[in] options Solver options.
/// @param[in,out] iterates The iterates from the normal solve.
/// @param[in,out] iterations The iteration counter.
/// @return The exit status.
template <typename Scalar>
ExitStatus feasibility_restoration(
    const SQPMatrixCallbacks<Scalar>& matrix_callbacks, bool is_nlp,
    std::span<std::function<ControlFlow(const IterationInfo<Scalar>& info)>>
        iteration_callbacks,
    const Options<Scalar>& options, SQPIterates<Scalar>& iterates,
    int& iterations) {
  // Feasibility restoration
  //
  //        min  ρ Σ (pₑ + nₑ) + ζ/2 logₓ(xᵣ)ᵀDᵣlogₓ(xᵣ)
  //         x
  //       pₑ,nₑ
  //
  //   s.t. cₑ(x) - pₑ + nₑ = 0
  //        pₑ ≥ 0
  //        nₑ ≥ 0
  //
  // where ρ = 1000, ζ = √μ where μ is the barrier parameter, xᵣ is original
  // iterate before feasibility restoration, logₓ(xᵣ) is the Riemannian
  // logarithm of xᵣ in the tangent coordinates at x (xᵣ − x for Euclidean
  // decision variables), and Dᵣ is a diagonal scaling matrix with entries
  //
  //   min(1, 1/xᵣ[i]²)
  //
  // for Euclidean decision variables and 1 for tangent coordinates of
  // non-Euclidean manifolds.

  using DenseVector = Eigen::VectorX<Scalar>;
  using DiagonalMatrix = Eigen::DiagonalMatrix<Scalar, Eigen::Dynamic>;
  using SparseMatrix = Eigen::SparseMatrix<Scalar>;
  using SparseVector = Eigen::SparseVector<Scalar>;

  using std::sqrt;

  auto& [x, y] = iterates;

  const auto& matrices = matrix_callbacks;
  const int num_vars = matrices.manifold.ambient_dimension();

  // The matrix callbacks take derivatives with respect to the tangent
  // coordinates
  const int num_cols = matrices.manifold.tangent_dimension();
  const auto& num_eq = matrices.num_equality_constraints;
  const int fr_cols = num_cols + 2 * num_eq;

  constexpr Scalar ρ(1e3);
  const Scalar μ = options.tolerance / Scalar(10);

  const DenseVector c_e = matrices.c_e(x);

  Scalar fr_μ = std::max(μ, c_e.template lpNorm<Eigen::Infinity>());
  const Scalar ζ = fr_μ;
  Scalar fr_sqrt_μ = sqrt(fr_μ);

  const auto& x_r = x;
  const auto [p_e_0, n_e_0] = compute_p_n(c_e, ρ, fr_μ);

  // Dᵣ = diag(min(1, 1/xᵣ[i]²)) for Euclidean decision variables, in their
  // tangent coordinates. Points on non-Euclidean manifolds have coordinates
  // of at most 1, so their tangent coordinates are unscaled.
  const DenseVector d_r = x.cwiseSquare().cwiseInverse().cwiseMin(Scalar(1));
  DenseVector d_r_tangent = DenseVector::Ones(num_cols);
  for (const auto& run : matrices.manifold.euclidean_runs()) {
    d_r_tangent.segment(run.tangent_offset, run.size) =
        d_r.segment(run.ambient_offset, run.size);
  }
  const DiagonalMatrix D_r = d_r_tangent.asDiagonal();

  DenseVector fr_x{num_vars + 2 * num_eq};
  fr_x << x, p_e_0, n_e_0;

  DenseVector fr_y = DenseVector::Zero(num_eq);

  // Start the constraints pₑ, nₑ ≥ 0 with zero violation and perfect
  // complementarity.
  //
  //   √(fr_μ)exp(−fr_v) = p
  //   fr_v = ln(√(fr_μ)/p)
  DenseVector fr_v{2 * num_eq};
  fr_v << (fr_sqrt_μ / p_e_0.array()).log().matrix(),
      (fr_sqrt_μ / n_e_0.array()).log().matrix();

  // Inherit the parent problem's scaling for the constraints, and use no
  // scaling for the cost function since it has changed. The new rows introduced
  // are not scaled.
  const ProblemScaling<Scalar> fr_scaling{Scalar(1), matrices.scaling.c_e,
                                          DenseVector::Ones(2 * num_eq)};

  // The decision variables are [x, pₑ, nₑ]
  ProductManifold<Scalar> fr_manifold = matrices.manifold;
  fr_manifold.append_euclidean(2 * num_eq);

  IPMMatrixCallbacks<Scalar> fr_matrix_callbacks{
      fr_manifold,
      static_cast<int>(fr_y.rows()),
      static_cast<int>(fr_v.rows()),
      [&](const DenseVector& x_p) -> Scalar {
        auto x = x_p.segment(0, num_vars);

        // Cost function
        //
        //   ρ Σ (pₑ + nₑ) + ζ/2 logₓ(xᵣ)ᵀDᵣlogₓ(xᵣ)
        DenseVector log_x_r = matrices.manifold.log(x, x_r);
        return ρ * x_p.segment(num_vars, 2 * num_eq).array().sum() +
               ζ / Scalar(2) * log_x_r.transpose() * D_r * log_x_r;
      },
      [&](const DenseVector& x_p) -> SparseVector {
        auto x = x_p.segment(0, num_vars);

        // Cost function gradient
        //
        //   [−ζDᵣlogₓ(xᵣ)]
        //   [     ρ      ]
        //   [     ρ      ]
        DenseVector g{num_cols + 2 * num_eq};
        g.segment(0, num_cols) = -ζ * D_r * matrices.manifold.log(x, x_r);
        g.segment(num_cols, 2 * num_eq).setConstant(ρ);
        return g.sparseView();
      },
      [&](const DenseVector& x_p, const DenseVector& y_p,
          [[maybe_unused]] const DenseVector& v_p,
          [[maybe_unused]] Scalar sqrt_μ) -> SparseMatrix {
        auto x = x_p.segment(0, num_vars);
        const auto& y = y_p;

        // Cost function Hessian
        //
        //   [ζDᵣ  0  0]
        //   [ 0   0  0]
        //   [ 0   0  0]
        gch::small_vector<Eigen::Triplet<Scalar>> triplets;
        triplets.reserve(x_p.rows());
        append_as_triplets(triplets, 0, 0, {SparseMatrix{ζ * D_r}});
        SparseMatrix d2f_dx2{fr_cols, fr_cols};
        d2f_dx2.setFromSortedTriplets(triplets.begin(), triplets.end());

        // Constraint part of original problem's Lagrangian Hessian
        //
        //   −∇ₓₓ²yᵀcₑ(x)
        auto H_c = matrices.H_c(x, y);
        H_c.conservativeResize(fr_cols, fr_cols);

        // Lagrangian Hessian
        //
        //   [ζDᵣ  0  0]
        //   [ 0   0  0] − ∇ₓₓ²yᵀcₑ(x)
        //   [ 0   0  0]
        return d2f_dx2 + H_c;
      },
      [&]([[maybe_unused]] const DenseVector& x_p,
          [[maybe_unused]] const DenseVector& y_p,
          [[maybe_unused]] const DenseVector& v_p,
          [[maybe_unused]] Scalar sqrt_μ) -> SparseMatrix {
        return SparseMatrix{fr_cols, fr_cols};
      },
      [&](const DenseVector& x_p) -> DenseVector {
        auto x = x_p.segment(0, num_vars);
        auto p_e = x_p.segment(num_vars, num_eq);
        auto n_e = x_p.segment(num_vars + num_eq, num_eq);

        // Equality constraints
        //
        //   cₑ(x) - pₑ + nₑ = 0
        return matrices.c_e(x) - p_e + n_e;
      },
      [&](const DenseVector& x_p) -> SparseMatrix {
        auto x = x_p.segment(0, num_vars);

        // Equality constraint Jacobian
        //
        //   [Aₑ  −I  I]

        SparseMatrix A_e = matrices.A_e(x);

        gch::small_vector<Eigen::Triplet<Scalar>> triplets;
        triplets.reserve(A_e.nonZeros() + 2 * num_eq);

        append_as_triplets(triplets, 0, 0, {A_e});
        append_diagonal_as_triplets(
            triplets, 0, num_cols,
            DenseVector::Constant(num_eq, Scalar(-1)).eval());
        append_diagonal_as_triplets(
            triplets, 0, num_cols + num_eq,
            DenseVector::Constant(num_eq, Scalar(1)).eval());

        SparseMatrix A_e_p{A_e.rows(), fr_cols};
        A_e_p.setFromSortedTriplets(triplets.begin(), triplets.end());
        return A_e_p;
      },
      [&](const DenseVector& x_p) -> DenseVector {
        // Inequality constraints
        //
        //   pₑ ≥ 0
        //   nₑ ≥ 0
        return x_p.segment(num_vars, 2 * num_eq);
      },
      [&]([[maybe_unused]] const DenseVector& x_p) -> SparseMatrix {
        // Inequality constraint Jacobian
        //
        //   [0  I  0]
        //   [0  0  I]

        gch::small_vector<Eigen::Triplet<Scalar>> triplets;
        triplets.reserve(2 * num_eq);

        append_diagonal_as_triplets(
            triplets, 0, num_cols,
            DenseVector::Constant(2 * num_eq, Scalar(1)).eval());

        SparseMatrix A_i_p{2 * num_eq, fr_cols};
        A_i_p.setFromSortedTriplets(triplets.begin(), triplets.end());
        return A_i_p;
      },
      fr_scaling};

  IPMIterates<Scalar> fr_iterates{std::move(fr_x), std::move(fr_y),
                                  std::move(fr_v)};

  auto status = ipm<Scalar>(fr_matrix_callbacks, is_nlp, iteration_callbacks,
                            options, true,
#ifdef SLEIPNIR_ENABLE_BOUND_PROJECTION
                            Eigen::ArrayX<bool>::Constant(2 * num_eq, true),
#endif
                            fr_iterates, fr_sqrt_μ, iterations);

  x = fr_iterates.x.segment(0, x.rows());

  // If feasibility restoration converged, check the constraint violation in
  // the original problem's scaling
  DenseVector c_e_unscaled;
  bool c_e_violated = false;
  if (status == ExitStatus::SUCCESS) {
    c_e_unscaled = matrices.c_e(x);
    if (matrices.scaling.c_e.size() > 0) {
      c_e_unscaled =
          matrices.scaling.c_e.cwiseInverse().cwiseProduct(c_e_unscaled);
    }

    c_e_violated =
        c_e_unscaled.template lpNorm<Eigen::Infinity>() > options.tolerance;
  }

  // Return to the normal phase if feasibility restoration stopped early, or if
  // it converged to a feasible point (e.g., because it was run to convergence)
  if (status == ExitStatus::CALLBACK_REQUESTED_STOP ||
      (status == ExitStatus::SUCCESS && !c_e_violated)) {
    // Reset the equality constraint duals since feasibility restoration didn't
    // account for the cost function
    y.setZero();

    return ExitStatus::SUCCESS;
  } else if (status == ExitStatus::SUCCESS) {
    // Feasibility restoration converged to a minimizer of the constraint
    // violation, and the constraint violation is still above the tolerance, so
    // that minimizer is a certificate of local infeasibility. Declaring local
    // infeasibility anywhere else risks false positives (e.g., a
    // point-in-time test can reject iterates the solver would otherwise
    // escape). See section 3.3, p. 14 of [2].
    if (options.diagnostics) {
      print_c_e_local_infeasibility_error(c_e_unscaled, options.tolerance);
    }

    return ExitStatus::LOCALLY_INFEASIBLE;
  } else {
    return ExitStatus::FEASIBILITY_RESTORATION_FAILED;
  }
}

/// Finds the iterate that minimizes the constraint violation while not
/// deviating too far from the starting point. This is a fallback procedure when
/// the normal interior-point method fails to converge to a feasible point.
///
/// @tparam Scalar Scalar type.
/// @param[in] matrix_callbacks Matrix callbacks.
/// @param[in] is_nlp If true, the solver uses a more conservative barrier
///     parameter reduction strategy that's more reliable on NLPs. Pass false
///     for problems with quadratic or lower-order cost and linear or
///     lower-order constraints.
/// @param[in] iteration_callbacks The list of callbacks to call at the
///     beginning of each iteration.
/// @param[in] options Solver options.
/// @param[in,out] iterates The current iterates from the normal solve.
/// @param[in] sqrt_μ Square root of the normal solve's barrier parameter.
/// @param[out] fr_sqrt_μ Square root of the feasibility restoration barrier
///     parameter. The feasibility restoration solve updates it in place, so
///     iteration callbacks that capture it by reference can use it to
///     interpret the log-domain variables of feasibility restoration iterates.
/// @param[in,out] iterations The iteration counter.
/// @return The exit status.
template <typename Scalar>
ExitStatus feasibility_restoration(
    const IPMMatrixCallbacks<Scalar>& matrix_callbacks, bool is_nlp,
    std::span<std::function<ControlFlow(const IterationInfo<Scalar>& info)>>
        iteration_callbacks,
    const Options<Scalar>& options,
#ifdef SLEIPNIR_ENABLE_BOUND_PROJECTION
    const Eigen::ArrayX<bool>& bound_constraint_mask,
#endif
    IPMIterates<Scalar>& iterates, Scalar sqrt_μ, Scalar& fr_sqrt_μ,
    int& iterations) {
  // Feasibility restoration
  //
  //        min  ρ Σ (pₑ + nₑ + pᵢ + nᵢ) + ζ/2 logₓ(xᵣ)ᵀDᵣlogₓ(xᵣ)
  //         x
  //       pₑ,nₑ
  //       pᵢ,nᵢ
  //
  //   s.t. cₑ(x) - pₑ + nₑ = 0
  //        cᵢ(x) - pᵢ + nᵢ ≥ 0
  //        pₑ ≥ 0
  //        nₑ ≥ 0
  //        pᵢ ≥ 0
  //        nᵢ ≥ 0
  //
  // where ρ = 1000, ζ = √μ where μ is the barrier parameter, xᵣ is original
  // iterate before feasibility restoration, logₓ(xᵣ) is the Riemannian
  // logarithm of xᵣ in the tangent coordinates at x (xᵣ − x for Euclidean
  // decision variables), and Dᵣ is a diagonal scaling matrix with entries
  //
  //   min(1, 1/xᵣ[i]²)
  //
  // for Euclidean decision variables and 1 for tangent coordinates of
  // non-Euclidean manifolds.

  using DenseVector = Eigen::VectorX<Scalar>;
  using DiagonalMatrix = Eigen::DiagonalMatrix<Scalar, Eigen::Dynamic>;
  using SparseMatrix = Eigen::SparseMatrix<Scalar>;
  using SparseVector = Eigen::SparseVector<Scalar>;

  using std::log;
  using std::sqrt;

  auto& [x, y, v] = iterates;

  const auto& matrices = matrix_callbacks;
  const int num_vars = matrices.manifold.ambient_dimension();

  // The matrix callbacks take derivatives with respect to the tangent
  // coordinates
  const int num_cols = matrices.manifold.tangent_dimension();
  const auto& num_eq = matrices.num_equality_constraints;
  const auto& num_ineq = matrices.num_inequality_constraints;
  const int fr_cols = num_cols + 2 * num_eq + 2 * num_ineq;

  constexpr Scalar ρ(1e3);

  // s = √(μ)e⁻ᵛ
  DenseVector s = sqrt_μ * (-v).array().exp().matrix();

  const DenseVector c_e = matrices.c_e(x);
  const DenseVector c_i = matrices.c_i(x);

  Scalar fr_μ =
      std::max({sqrt_μ * sqrt_μ, c_e.template lpNorm<Eigen::Infinity>(),
                (c_i - s).template lpNorm<Eigen::Infinity>()});
  const Scalar ζ = sqrt(fr_μ);
  fr_sqrt_μ = sqrt(fr_μ);

  const auto& x_r = x;
  const auto [p_e_0, n_e_0] = compute_p_n(c_e, ρ, fr_μ);
  const auto [p_i_0, n_i_0] = compute_p_n((c_i - s).eval(), ρ, fr_μ);

  // Dᵣ = diag(min(1, 1/xᵣ[i]²)) for Euclidean decision variables, in their
  // tangent coordinates. Points on non-Euclidean manifolds have coordinates
  // of at most 1, so their tangent coordinates are unscaled.
  const DenseVector d_r = x.cwiseSquare().cwiseInverse().cwiseMin(Scalar(1));
  DenseVector d_r_tangent = DenseVector::Ones(num_cols);
  for (const auto& run : matrices.manifold.euclidean_runs()) {
    d_r_tangent.segment(run.tangent_offset, run.size) =
        d_r.segment(run.ambient_offset, run.size);
  }
  const DiagonalMatrix D_r = d_r_tangent.asDiagonal();

  DenseVector fr_x{num_vars + 2 * num_eq + 2 * num_ineq};
  fr_x << x, p_e_0, n_e_0, p_i_0, n_i_0;

  DenseVector fr_y = DenseVector::Zero(c_e.rows());

  DenseVector fr_v{v.rows() + 2 * num_eq + 2 * num_ineq};
  // Carry the slack variables over to feasibility restoration. Since it uses a
  // different barrier parameter, shift v so s is preserved.
  //
  //   √(fr_μ)exp(−fr_v) = √(μ)e⁻ᵛ
  //   fr_v = v + ln(√(fr_μ)/√(μ))
  //
  // Start the constraints pₑ, nₑ, pᵢ, nᵢ ≥ 0 with zero violation and perfect
  // complementarity.
  //
  //   √(fr_μ)exp(−fr_v) = p
  //   fr_v = ln(√(fr_μ)/p)
  fr_v.segment(0, v.rows()) = (v.array() + log(fr_sqrt_μ / sqrt_μ)).matrix();
  fr_v.segment(v.rows(), 2 * num_eq + 2 * num_ineq)
      << (fr_sqrt_μ / p_e_0.array()).log().matrix(),
      (fr_sqrt_μ / n_e_0.array()).log().matrix(),
      (fr_sqrt_μ / p_i_0.array()).log().matrix(),
      (fr_sqrt_μ / n_i_0.array()).log().matrix();

  // Inherit the parent problem's scaling for the constraints, and use no
  // scaling for the cost function since it has changed. The new rows introduced
  // are not scaled.
  DenseVector fr_d_c_i{c_i.rows() + 2 * num_eq + 2 * num_ineq};
  fr_d_c_i << matrices.scaling.c_i,
      DenseVector::Ones(2 * num_eq + 2 * num_ineq);
  const ProblemScaling<Scalar> fr_scaling{Scalar(1), matrices.scaling.c_e,
                                          fr_d_c_i};

  // The decision variables are [x, pₑ, nₑ, pᵢ, nᵢ]
  ProductManifold<Scalar> fr_manifold = matrices.manifold;
  fr_manifold.append_euclidean(2 * num_eq + 2 * num_ineq);

  IPMMatrixCallbacks<Scalar> fr_matrix_callbacks{
      fr_manifold,
      static_cast<int>(fr_y.rows()),
      static_cast<int>(fr_v.rows()),
      [&](const DenseVector& x_p) -> Scalar {
        auto x = x_p.segment(0, num_vars);

        // Cost function
        //
        //   ρ Σ (pₑ + nₑ + pᵢ + nᵢ) + ζ/2 logₓ(xᵣ)ᵀDᵣlogₓ(xᵣ)
        DenseVector log_x_r = matrices.manifold.log(x, x_r);
        return ρ * x_p.segment(num_vars, 2 * num_eq + 2 * num_ineq)
                       .array()
                       .sum() +
               ζ / Scalar(2) * log_x_r.transpose() * D_r * log_x_r;
      },
      [&](const DenseVector& x_p) -> SparseVector {
        auto x = x_p.segment(0, num_vars);

        // Cost function gradient
        //
        //   [−ζDᵣlogₓ(xᵣ)]
        //   [     ρ      ]
        //   [     ρ      ]
        //   [     ρ      ]
        //   [     ρ      ]
        DenseVector g{num_cols + 2 * num_eq + 2 * num_ineq};
        g.segment(0, num_cols) = -ζ * D_r * matrices.manifold.log(x, x_r);
        g.segment(num_cols, 2 * num_eq + 2 * num_ineq).setConstant(ρ);
        return g.sparseView();
      },
      [&](const DenseVector& x_p, const DenseVector& y_p,
          const DenseVector& v_p, Scalar sqrt_μ) -> SparseMatrix {
        auto x = x_p.segment(0, num_vars);
        const auto& y = y_p;
        auto v = v_p.segment(0, num_ineq);

        // Cost function Hessian
        //
        //   [ζDᵣ  0  0  0  0]
        //   [ 0   0  0  0  0]
        //   [ 0   0  0  0  0]
        //   [ 0   0  0  0  0]
        //   [ 0   0  0  0  0]
        gch::small_vector<Eigen::Triplet<Scalar>> triplets;
        triplets.reserve(x_p.rows());
        append_as_triplets(triplets, 0, 0, {SparseMatrix{ζ * D_r}});
        SparseMatrix d2f_dx2{fr_cols, fr_cols};
        d2f_dx2.setFromSortedTriplets(triplets.begin(), triplets.end());

        // Constraint part of original problem's Lagrangian Hessian
        //
        //   −∇ₓₓ²yᵀcₑ(x) − ∇ₓₓ²zᵀcᵢ(x)
        auto H_c = matrices.H_c(x, y, v, sqrt_μ);
        H_c.conservativeResize(fr_cols, fr_cols);

        // Lagrangian Hessian
        //
        //   [ζDᵣ  0  0  0  0]
        //   [ 0   0  0  0  0]
        //   [ 0   0  0  0  0] − ∇ₓₓ²yᵀcₑ(x) − ∇ₓₓ²zᵀcᵢ(x)
        //   [ 0   0  0  0  0]
        //   [ 0   0  0  0  0]
        return d2f_dx2 + H_c;
      },
      [&]([[maybe_unused]] const DenseVector& x_p,
          [[maybe_unused]] const DenseVector& y_p,
          [[maybe_unused]] const DenseVector& v_p,
          [[maybe_unused]] Scalar sqrt_μ) -> SparseMatrix {
        return SparseMatrix{fr_cols, fr_cols};
      },
      [&](const DenseVector& x_p) -> DenseVector {
        auto x = x_p.segment(0, num_vars);
        auto p_e = x_p.segment(num_vars, num_eq);
        auto n_e = x_p.segment(num_vars + num_eq, num_eq);

        // Equality constraints
        //
        //   cₑ(x) - pₑ + nₑ = 0
        return matrices.c_e(x) - p_e + n_e;
      },
      [&](const DenseVector& x_p) -> SparseMatrix {
        auto x = x_p.segment(0, num_vars);

        // Equality constraint Jacobian
        //
        //   [Aₑ  −I  I  0  0]

        SparseMatrix A_e = matrices.A_e(x);

        gch::small_vector<Eigen::Triplet<Scalar>> triplets;
        triplets.reserve(A_e.nonZeros() + 2 * num_eq);

        append_as_triplets(triplets, 0, 0, {A_e});
        append_diagonal_as_triplets(
            triplets, 0, num_cols,
            DenseVector::Constant(num_eq, Scalar(-1)).eval());
        append_diagonal_as_triplets(
            triplets, 0, num_cols + num_eq,
            DenseVector::Constant(num_eq, Scalar(1)).eval());

        SparseMatrix A_e_p{A_e.rows(), fr_cols};
        A_e_p.setFromSortedTriplets(triplets.begin(), triplets.end());
        return A_e_p;
      },
      [&](const DenseVector& x_p) -> DenseVector {
        auto x = x_p.segment(0, num_vars);
        auto p_i = x_p.segment(num_vars + 2 * num_eq, num_ineq);
        auto n_i = x_p.segment(num_vars + 2 * num_eq + num_ineq, num_ineq);

        // Inequality constraints
        //
        //   cᵢ(x) - pᵢ + nᵢ ≥ 0
        //   pₑ ≥ 0
        //   nₑ ≥ 0
        //   pᵢ ≥ 0
        //   nᵢ ≥ 0
        DenseVector c_i_p{c_i.rows() + 2 * num_eq + 2 * num_ineq};
        c_i_p.segment(0, num_ineq) = matrices.c_i(x) - p_i + n_i;
        c_i_p.segment(p_i.rows(), 2 * num_eq + 2 * num_ineq) =
            x_p.segment(num_vars, 2 * num_eq + 2 * num_ineq);
        return c_i_p;
      },
      [&](const DenseVector& x_p) -> SparseMatrix {
        auto x = x_p.segment(0, num_vars);

        // Inequality constraint Jacobian
        //
        //   [Aᵢ  0  0  −I  I]
        //   [0   I  0   0  0]
        //   [0   0  I   0  0]
        //   [0   0  0   I  0]
        //   [0   0  0   0  I]

        SparseMatrix A_i = matrices.A_i(x);

        gch::small_vector<Eigen::Triplet<Scalar>> triplets;
        triplets.reserve(A_i.nonZeros() + 2 * num_eq + 4 * num_ineq);

        // Column 0
        append_as_triplets(triplets, 0, 0, {A_i});

        // Columns 1 and 2
        append_diagonal_as_triplets(
            triplets, num_ineq, num_cols,
            DenseVector::Constant(2 * num_eq, Scalar(1)).eval());

        SparseMatrix I_ineq{
            DenseVector::Constant(num_ineq, Scalar(1)).asDiagonal()};

        // Column 3
        SparseMatrix Z_col3{2 * num_eq, num_ineq};
        append_as_triplets(triplets, 0, num_cols + 2 * num_eq,
                           {(-I_ineq).eval(), Z_col3, I_ineq});

        // Column 4
        SparseMatrix Z_col4{2 * num_eq + num_ineq, num_ineq};
        append_as_triplets(triplets, 0, num_cols + 2 * num_eq + num_ineq,
                           {I_ineq, Z_col4, I_ineq});

        SparseMatrix A_i_p{2 * num_eq + 3 * num_ineq, fr_cols};
        A_i_p.setFromSortedTriplets(triplets.begin(), triplets.end());
        return A_i_p;
      },
      fr_scaling};

#ifdef SLEIPNIR_ENABLE_BOUND_PROJECTION
  Eigen::ArrayX<bool> fr_bound_constraint_mask{2 * num_eq + 3 * num_ineq};
  fr_bound_constraint_mask.segment(0, num_ineq) = bound_constraint_mask;
  fr_bound_constraint_mask.segment(num_ineq, 2 * num_eq + 2 * num_ineq) = true;
#endif

  IPMIterates<Scalar> fr_iterates{std::move(fr_x), std::move(fr_y),
                                  std::move(fr_v)};

  auto status = ipm<Scalar>(fr_matrix_callbacks, is_nlp, iteration_callbacks,
                            options, true,
#ifdef SLEIPNIR_ENABLE_BOUND_PROJECTION
                            fr_bound_constraint_mask,
#endif
                            fr_iterates, fr_sqrt_μ, iterations);

  x = fr_iterates.x.segment(0, x.rows());

  // Carry the slack variables back to the normal solve, shifting v so s is
  // preserved.
  //
  //   √(μ)e⁻ᵛ = √(fr_μ)exp(−fr_v)
  //   v = fr_v − ln(√(fr_μ)/√(μ))
  v = (fr_iterates.v.segment(0, v.rows()).array() - log(fr_sqrt_μ / sqrt_μ))
          .matrix();

  // If feasibility restoration converged, check the constraint violation in the
  // original problem's scaling
  DenseVector c_e_unscaled;
  DenseVector c_i_unscaled;
  bool c_e_violated = false;
  bool c_i_violated = false;
  if (status == ExitStatus::SUCCESS) {
    c_e_unscaled = matrices.c_e(x);
    if (matrices.scaling.c_e.size() > 0) {
      c_e_unscaled =
          matrices.scaling.c_e.cwiseInverse().cwiseProduct(c_e_unscaled);
    }

    c_i_unscaled = matrices.c_i(x);
    if (matrices.scaling.c_i.size() > 0) {
      c_i_unscaled =
          matrices.scaling.c_i.cwiseInverse().cwiseProduct(c_i_unscaled);
    }

    // Inequality constraints cᵢ(x) ≥ 0 are only violated where they're
    // negative
    c_e_violated =
        c_e_unscaled.template lpNorm<Eigen::Infinity>() > options.tolerance;
    c_i_violated =
        (-c_i_unscaled).cwiseMax(Scalar(0)).template lpNorm<Eigen::Infinity>() >
        options.tolerance;
  }

  // Return to the normal phase if feasibility restoration stopped early, or if
  // it converged to a feasible point (e.g., because it was run to convergence)
  if (status == ExitStatus::CALLBACK_REQUESTED_STOP ||
      (status == ExitStatus::SUCCESS && !c_e_violated && !c_i_violated)) {
    // Re-center the slacks on the original constraints cᵢ(x) if they're
    // sufficiently feasible, which zeroes their constraint violation.
    // Otherwise, keep feasibility restoration's slacks. Then shift v to match.
    //
    // Note that those slacks can make z = μS⁻¹e very large because fr_μ drives
    // them toward 0 independently of μ, so they can end up much smaller than μ.
    // We can't fix that by raising the slacks because the added constraint
    // violation would make the filter reject more returned iterates.
    //
    // The normal phase's early-exit callback computes the slacks the same way,
    // so the returned iterate is the one the filter accepted.
    //
    //   √(μ)e⁻ᵛ = s
    //   v = ln(√(μ)/s)
    const DenseVector c_i = matrices.c_i(x);
    s = (c_i.array() >= Scalar(1e-2))
            .select(c_i, sqrt_μ * (-v).array().exp().matrix());
    v = (sqrt_μ / s.array()).log().matrix();

    // Reset the equality constraint duals since feasibility restoration didn't
    // account for the cost function
    y.setZero();

    return ExitStatus::SUCCESS;
  } else if (status == ExitStatus::SUCCESS) {
    // Feasibility restoration converged to a minimizer of the constraint
    // violation, and the constraint violation is still above the tolerance, so
    // that minimizer is a certificate of local infeasibility. Declaring local
    // infeasibility anywhere else risks false positives (e.g., a
    // point-in-time test can reject iterates the solver would otherwise
    // escape). See section 3.3, p. 14 of [2].
    if (options.diagnostics) {
      if (c_e_violated) {
        print_c_e_local_infeasibility_error(c_e_unscaled, options.tolerance);
      }
      if (c_i_violated) {
        print_c_i_local_infeasibility_error(c_i_unscaled, options.tolerance);
      }
    }

    return ExitStatus::LOCALLY_INFEASIBLE;
  } else {
    return ExitStatus::FEASIBILITY_RESTORATION_FAILED;
  }
}

}  // namespace slp::detail

#include "sleipnir/optimization/solver/ipm.hpp"
