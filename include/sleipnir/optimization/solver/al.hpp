// Copyright (c) Sleipnir contributors

#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <utility>

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <gch/small_vector.hpp>

#include "sleipnir/optimization/solver/al_matrix_callbacks.hpp"
#include "sleipnir/optimization/solver/control_flow.hpp"
#include "sleipnir/optimization/solver/detail/all_finite.hpp"
#include "sleipnir/optimization/solver/detail/append_as_triplets.hpp"
#include "sleipnir/optimization/solver/detail/constraint_violation.hpp"
#include "sleipnir/optimization/solver/detail/filter.hpp"
#include "sleipnir/optimization/solver/detail/first_derivatives.hpp"
#include "sleipnir/optimization/solver/detail/function_values.hpp"
#include "sleipnir/optimization/solver/detail/kkt_error.hpp"
#include "sleipnir/optimization/solver/detail/kkt_solver.hpp"
#include "sleipnir/optimization/solver/detail/least_squares_multipliers.hpp"
#include "sleipnir/optimization/solver/detail/step.hpp"
#include "sleipnir/optimization/solver/detail/time_trace.hpp"
#include "sleipnir/optimization/solver/exit_status.hpp"
#include "sleipnir/optimization/solver/iterates.hpp"
#include "sleipnir/optimization/solver/iteration_info.hpp"
#include "sleipnir/optimization/solver/options.hpp"
#include "sleipnir/util/assert.hpp"
#include "sleipnir/util/detail/print_diagnostics.hpp"
#include "sleipnir/util/detail/time_tracer.hpp"
#include "sleipnir/util/symbol_exports.hpp"

// See docs/algorithms.md#Works_cited for citation definitions.

namespace slp {

/// Finds the optimal solution to a nonlinear program using the augmented
/// Lagrangian method.
///
/// A nonlinear program has the form:
///
/// ```
///      min_x f(x)
/// subject to cₑ(x) = 0
///            cᵢ(x) ≥ 0
/// ```
///
/// where f(x) is the cost function, cₑ(x) are the equality constraints, and
/// cᵢ(x) are the inequality constraints.
///
/// @tparam Scalar Scalar type.
/// @param[in] matrix_callbacks Matrix callbacks.
/// @param[in] iteration_callbacks The list of callbacks to call at the
///     beginning of each iteration.
/// @param[in] options Solver options.
/// @param[in,out] x The initial guess and output location for the decision
///     variables.
/// @pre The matrix callbacks return matrices with the documented dimensions.
/// @return The exit status.
template <typename Scalar>
ExitStatus al(
    const ALMatrixCallbacks<Scalar>& matrix_callbacks,
    std::span<std::function<ControlFlow(const IterationInfo<Scalar>& info)>>
        iteration_callbacks,
    const Options<Scalar>& options, Eigen::VectorX<Scalar>& x) {
  using DenseVector = Eigen::VectorX<Scalar>;

  ALIterates<Scalar> iterates{
      .x = std::move(x),
      .y = DenseVector::Zero(matrix_callbacks.num_equality_constraints),
      .z = DenseVector::Zero(matrix_callbacks.num_inequality_constraints)};

  const auto status =
      al(matrix_callbacks, iteration_callbacks, options, iterates);

  x = std::move(iterates.x);

  return status;
}

/// Finds the optimal solution to a nonlinear program using the augmented
/// Lagrangian method.
///
/// A nonlinear program has the form:
///
/// ```
///      min_x f(x)
/// subject to cₑ(x) = 0
///            cᵢ(x) ≥ 0
/// ```
///
/// where f(x) is the cost function, cₑ(x) are the equality constraints, and
/// cᵢ(x) are the inequality constraints.
///
/// @tparam Scalar Scalar type.
/// @param[in] matrix_callbacks Matrix callbacks.
/// @param[in] iteration_callbacks The list of callbacks to call at the
///     beginning of each iteration.
/// @param[in] options Solver options.
/// @param[in,out] iterates The initial guess and output location for the
///     iterates.
/// @pre The matrix callbacks return matrices with the documented dimensions.
/// @return The exit status.
template <typename Scalar>
ExitStatus al(
    const ALMatrixCallbacks<Scalar>& matrix_callbacks,
    std::span<std::function<ControlFlow(const IterationInfo<Scalar>& info)>>
        iteration_callbacks,
    const Options<Scalar>& options, ALIterates<Scalar>& iterates) {
  using DenseVector = Eigen::VectorX<Scalar>;
  using SparseMatrix = Eigen::SparseMatrix<Scalar>;

  /// Augmented Lagrangian method step direction.
  struct Step {
    /// Primal step.
    DenseVector p_x;
  };

  using std::abs;
  using std::max;
  using std::min;
  using std::sqrt;

  auto& [x, y, z] = iterates;

  const auto solve_start_time = std::chrono::steady_clock::now();

  using namespace detail;
  using enum SolveTimeTracerID;

  // Prints final solver diagnostics when the solver exits
  SolveDiagnostics<al_time_trace> diagnostics{options.diagnostics,
                                              options.diagnostics};

  // Set up traced matrix callbacks if diagnostics are enabled
#ifndef SLEIPNIR_DISABLE_DIAGNOSTICS
  std::optional<ALMatrixCallbacks<Scalar>> traced_matrices;
  if (options.diagnostics) {
    traced_matrices.emplace(
        matrix_callbacks.manifold, matrix_callbacks.num_equality_constraints,
        matrix_callbacks.num_inequality_constraints,
        traced(diagnostics[COST], matrix_callbacks.f),
        traced(diagnostics[GRADIENT], matrix_callbacks.g),
        traced(diagnostics[HESSIAN], matrix_callbacks.H),
        traced(diagnostics[EQUALITY_CONSTRAINTS], matrix_callbacks.c_e),
        traced(diagnostics[EQUALITY_JACOBIAN], matrix_callbacks.A_e),
        traced(diagnostics[INEQUALITY_CONSTRAINTS], matrix_callbacks.c_i),
        traced(diagnostics[INEQUALITY_JACOBIAN], matrix_callbacks.A_i),
        matrix_callbacks.scaling);
  }
  const auto& matrices = traced_matrices ? *traced_matrices : matrix_callbacks;
#else
  const auto& matrices = matrix_callbacks;
#endif

  const auto& manifold = matrices.manifold;

  ScopedTimeTracer setup_tracer{diagnostics[SETUP]};

  DenseVector x_0 = x;

  ALFunctionValues<Scalar> function_values{
      .f = matrices.f(x), .c_e = matrices.c_e(x), .c_i = matrices.c_i(x)};
  ALFirstDerivatives<Scalar> first_derivatives{
      .g = matrices.g(x), .A_e = matrices.A_e(x), .A_i = matrices.A_i(x)};
  auto& [f, c_e, c_i] = function_values;
  auto& [g, A_e, A_i] = first_derivatives;

  // Penalty parameter
  constexpr Scalar ρ_max(1e10);
  Scalar ρ(1);

  // Proximal parameter
  constexpr Scalar σ_max(1e-2);
  Scalar σ = σ_max;

  // Proximal center
  DenseVector x_hat = x;

  // Inequality constraint active set
  DenseVector a(matrices.num_inequality_constraints);
  for (int row = 0; row < matrices.num_inequality_constraints; ++row) {
    a[row] = z[row] - ρ * c_i[row] > Scalar(0) ? Scalar(1) : Scalar(0);
  }

  SparseMatrix H = matrices.H(x, y, z, ρ, a);

  // Ensure matrix callback dimensions are consistent
  slp_assert(g.rows() == manifold.tangent_dimension());
  slp_assert(H.rows() == manifold.tangent_dimension());
  slp_assert(H.cols() == manifold.tangent_dimension());
  slp_assert(c_e.rows() == matrices.num_equality_constraints);
  slp_assert(A_e.rows() == matrices.num_equality_constraints);
  slp_assert(A_e.cols() == manifold.tangent_dimension());
  slp_assert(c_i.rows() == matrices.num_inequality_constraints);
  slp_assert(A_i.rows() == matrices.num_inequality_constraints);
  slp_assert(A_i.cols() == manifold.tangent_dimension());

  DenseVector trial_x;

  ALFunctionValues<Scalar> trial_function_values;
  auto& [trial_f, trial_c_e, trial_c_i] = trial_function_values;

  // Check for overconstrained problem
  if (matrices.num_equality_constraints > manifold.tangent_dimension()) {
    if (options.diagnostics) {
      print_too_few_dofs_error(c_e);
    }

    return ExitStatus::TOO_FEW_DOFS;
  }

  // Check whether initial guess has finite cost, constraints, and derivatives
  if (!function_values.all_finite() || !first_derivatives.all_finite() ||
      !all_finite(H)) {
    return ExitStatus::NONFINITE_INITIAL_GUESS;
  }

  int iterations = 0;

  // Proximal augmented Lagrangian merit function
  //
  //   ψ(x) = f(x) − yᵀcₑ(x) + ρ/2 cₑᵀcₑ
  //     + 1/(2ρ) Σᵢ (max(0, zᵢ − ρcᵢ(x))² − zᵢ²) + σ/2 ‖logₓ(x̂)‖₂²
  //
  // where x̂ is the iterate at the last multiplier update. The proximal term
  // gives ψ curvature in directions where the cost and active constraints have
  // none. Without it, steps in those directions are long enough to cross most
  // of the inequality constraints' boundaries.
  auto merit = [&](const DenseVector& x,
                   const ALFunctionValues<Scalar>& function_values) -> Scalar {
    const auto& [f, c_e, c_i] = function_values;
    return f - y.dot(c_e) + ρ / Scalar(2) * c_e.squaredNorm() +
           ((z - ρ * c_i).cwiseMax(Scalar(0)).squaredNorm() - z.squaredNorm()) /
               (Scalar(2) * ρ) +
           σ / Scalar(2) * manifold.log(x, x_hat).squaredNorm();
  };

  // Gradient of the merit function
  //
  //   ∇ψ(x) = ∇f − Aₑᵀ(y − ρcₑ) − Aᵢᵀ max(0, z − ρcᵢ) − σ logₓ(x̂)
  auto merit_gradient =
      [&](const DenseVector& x, const ALFunctionValues<Scalar>& function_values,
          const ALFirstDerivatives<Scalar>& first_derivatives) -> DenseVector {
    const auto& [f, c_e, c_i] = function_values;
    const auto& [g, A_e, A_i] = first_derivatives;
    return g - A_e.transpose() * (y - ρ * c_e) -
           A_i.transpose() * (z - ρ * c_i).cwiseMax(Scalar(0)) -
           σ * manifold.log(x, x_hat);
  };

  Filter<Scalar> filter;

  // Error
  Scalar E_0 = unscaled_kkt_error_inf_norm<Scalar>(
      matrices.scaling, iterates, function_values, first_derivatives,
      options.tolerance);

  // Stationarity tolerance for the inner minimization of ψ
  Scalar ω(1);

  // Constraint violation and proximal term's gradient at the previous
  // multiplier update
  Scalar prev_violation = std::numeric_limits<Scalar>::infinity();
  Scalar prev_proximal_gradient = std::numeric_limits<Scalar>::infinity();

  // This should be run whenever y, z, ρ, or σ change
  auto update_subproblem = [&] {
    // Update active set
    for (int row = 0; row < matrices.num_inequality_constraints; ++row) {
      a[row] = z[row] - ρ * c_i[row] > Scalar(0) ? Scalar(1) : Scalar(0);
    }

    // Update Hessian for new multipliers, penalty parameter, and active set
    H = matrices.H(x, y, z, ρ, a);

    x_hat = x;

    E_0 = unscaled_kkt_error_inf_norm<Scalar>(
        matrices.scaling, iterates, function_values, first_derivatives,
        options.tolerance);

    // Reset the filter when the subproblem changes
    filter.reset();
  };

  // Increases the penalty parameter
  auto increase_penalty = [&] { ρ = min(Scalar(10) * ρ, ρ_max); };

  // This should be run when the inner minimization of ψ has converged to within
  // ω or can't make further progress. The multipliers are always updated. The
  // penalty parameter is increased if the constraint violation didn't decrease
  // sufficiently, and the proximal parameter is decreased if the proximal
  // term's gradient didn't. See algorithm 4.1 of [7].
  //
  // Returns false if the constraint violation stopped decreasing at the maximum
  // penalty parameter, which means the problem is locally infeasible.
  auto update_multipliers_and_penalty = [&] {
    // ‖(cₑ, min(cᵢ, z/ρ))‖_∞
    const Scalar violation =
        max(c_e.template lpNorm<Eigen::Infinity>(),
            c_i.cwiseMin(z / ρ).template lpNorm<Eigen::Infinity>());

    // The proximal term's gradient is what remains of the stationarity error
    // after the multiplier update
    const Scalar proximal_gradient =
        σ * manifold.log(x, x_hat).template lpNorm<Eigen::Infinity>();

    y -= ρ * c_e;
    z = (z - ρ * c_i).cwiseMax(Scalar(0));

    const bool violation_decreased = violation <= Scalar(0.5) * prev_violation;
    const bool locally_infeasible = !violation_decreased && ρ >= ρ_max &&
                                    violation > sqrt(options.tolerance);

    // Raising ρ also raises the rounding error in ∇ψ, so don't raise it if the
    // constraints are already satisfied
    if (!violation_decreased && violation > options.tolerance) {
      increase_penalty();
    }

    if (proximal_gradient > Scalar(0.5) * prev_proximal_gradient &&
        proximal_gradient > violation) {
      σ *= Scalar(0.1);
    }

    prev_violation = violation;
    prev_proximal_gradient = proximal_gradient;

    // Minimizing ψ more accurately than the constraints are satisfied would
    // waste iterations
    ω = max(min(ω, Scalar(0.1) * violation), options.tolerance);

    update_subproblem();

    return !locally_infeasible;
  };

  // Replaces the multipliers with the least-squares multipliers for the active
  // constraints if they reduce the KKT error. Returns true if they did.
  //
  // The multiplier update changes the multipliers in proportion to the
  // constraint values, so it can't correct them once x is as close to the
  // solution as rounding allows.
  auto try_least_squares_multipliers = [&] {
    const int num_equality_constraints = matrices.num_equality_constraints;

    // Row of each active inequality constraint in Â
    gch::small_vector<int> active_rows(matrices.num_inequality_constraints, -1);
    int num_active_constraints = num_equality_constraints;
    for (int row = 0; row < matrices.num_inequality_constraints; ++row) {
      if (a[row] != Scalar(0)) {
        active_rows[row] = num_active_constraints++;
      }
    }

    // Â = [       Aₑ       ]
    //     [active rows of Aᵢ]
    gch::small_vector<Eigen::Triplet<Scalar>> triplets;
    append_as_triplets(triplets, 0, 0, {A_e});
    for (int col = 0; col < A_i.cols(); ++col) {
      for (typename SparseMatrix::InnerIterator it{A_i, col}; it; ++it) {
        if (active_rows[it.row()] != -1) {
          triplets.emplace_back(active_rows[it.row()], col, it.value());
        }
      }
    }
    SparseMatrix A_active{num_active_constraints, A_e.cols()};
    A_active.setFromTriplets(triplets.begin(), triplets.end());

    const DenseVector multipliers =
        least_squares_multipliers<Scalar>(g, A_active);

    ALIterates<Scalar> trial_iterates{
        x, multipliers.head(num_equality_constraints),
        DenseVector::Zero(matrices.num_inequality_constraints)};
    for (int row = 0; row < matrices.num_inequality_constraints; ++row) {
      if (active_rows[row] != -1) {
        trial_iterates.z[row] = max(multipliers[active_rows[row]], Scalar(0));
      }
    }

    if (unscaled_kkt_error_inf_norm<Scalar>(matrices.scaling, trial_iterates,
                                            function_values, first_derivatives,
                                            options.tolerance) >= E_0) {
      return false;
    }

    iterates = std::move(trial_iterates);
    update_subproblem();
    return true;
  };

  KKTSolver<Scalar> solver{
      // Use sparse solver if lower triangle fills < 25% of system
      H.nonZeros() < 0.25 * H.rows() * H.rows(), manifold.tangent_dimension(),
      0};

  // Step size reduction factor
  constexpr Scalar α_reduction_factor(0.5);

  setup_tracer.stop();

  // Prints initial iterate diagnostics now and closes the iterate diagnostics
  // table when the solver exits
  IterateDiagnosticsTable table{options.diagnostics, [&] {
                                  print_al_initial_iterate_diagnostics(
                                      E_0, f, constraint_violation(c_e, c_i),
                                      Scalar(z.transpose() * c_i), ρ);
                                }};

  while (E_0 > options.tolerance) {
    ScopedTimeTracer inner_iter_tracer{diagnostics[ITERATION]};

    // Check for diverging iterates
    if (x.template lpNorm<Eigen::Infinity>() > Scalar(1e10) || !x.allFinite() ||
        c_e.template lpNorm<Eigen::Infinity>() > Scalar(1e10) ||
        c_i.template lpNorm<Eigen::Infinity>() > Scalar(1e10)) {
      if (ρ < ρ_max) {
        // Try again from the starting point with a larger penalty parameter
        x = x_0;
        increase_penalty();

        function_values = {matrices.f(x), matrices.c_e(x), matrices.c_i(x)};
        first_derivatives = {matrices.g(x), matrices.A_e(x), matrices.A_i(x)};

        update_subproblem();

        continue;
      } else {
        // Report diverging iterates
        return ExitStatus::DIVERGING_ITERATES;
      }
    }

    PhaseTimeTracer phase_tracer{diagnostics[CALLBACKS]};

    // Call iteration callbacks
    for (const auto& callback : iteration_callbacks) {
      if (callback({iterations, x, {}, y, z, g, H, A_e, A_i}) ==
          ControlFlow::BREAK) {
        return ExitStatus::CALLBACK_REQUESTED_STOP;
      }
    }

    phase_tracer.next(diagnostics[KKT_MATRIX_BUILD]);

    // lhs = ∇²ψ = H + σI
    SparseMatrix lhs = H;
    lhs += DenseVector::Constant(H.rows(), σ).asDiagonal();

    // rhs = −∇ψ
    const DenseVector rhs =
        -merit_gradient(x, function_values, first_derivatives);

    phase_tracer.next(diagnostics[KKT_MATRIX_FACTOR]);

    Step step;
    Scalar α_max(1);
    Scalar α(1);

    // Solve the Newton-KKT system
    //
    // (H + σI)pₖˣ = −∇ψ
    if (solver.compute(lhs).info() != Eigen::Success) [[unlikely]] {
      return ExitStatus::FACTORIZATION_FAILED;
    }

    phase_tracer.next(diagnostics[KKT_SYSTEM_SOLVE]);

    step.p_x = solver.solve(rhs);

    phase_tracer.next(diagnostics[LINE_SEARCH]);

    const FilterEntry<Scalar> current_entry{merit(x, function_values)};

    // Compute the directional derivative of the merit function along the
    // search direction.
    //
    //   D_ψ = ∇ψ(x)ᵀpˣ = −rhsᵀpˣ
    Scalar D_ψ = -rhs.dot(step.p_x);

    // The inertia correction makes the lhs positive definite, so the Newton
    // step is a descent direction in exact arithmetic. If round-off from an
    // ill-conditioned lhs breaks that, fall back to the steepest descent
    // direction. Otherwise, the filter would accept any step because the merit
    // function entries have no constraint violation.
    if (D_ψ >= Scalar(0)) {
      step.p_x = rhs;
      D_ψ = -step.p_x.squaredNorm();
    }

    // Start the line search at the minimizer of φ(α) = ψ(xₖ + αpₖˣ) along the
    // step. The Newton step minimizes the current piece of the piecewise
    // quadratic ψ, so when it crosses into a piece where more constraints are
    // active, backtracking by halving tends to stop short of the breakpoint
    // and the new constraint doesn't become active.
    //
    // Linearizing the constraints along the step, constraint i is active where
    //
    //   tᵢ(α) = cᵢ − zᵢ/ρ + α(Aᵢpₖˣ)ᵢ < 0
    //
    // so it enters or leaves the active set at the breakpoint
    //
    //   αᵢ = −(cᵢ − zᵢ/ρ)/(Aᵢpₖˣ)ᵢ
    //
    // Between breakpoints, φ′ is linear with slope pₖˣᵀ(H + σI)pₖˣ, which
    // changes by ±ρ(Aᵢpₖˣ)ᵢ² at each breakpoint. Walking the sorted breakpoints
    // finds the root of φ′. This is exact for a quadratic cost and linear
    // constraints and an estimate otherwise, so the filter still checks the
    // step and backtracking remains as a fallback.
    if (D_ψ < Scalar(0)) {
      DenseVector A_i_p = A_i * step.p_x;

      gch::small_vector<std::pair<Scalar, int>> breakpoints;
      for (int row = 0; row < matrices.num_inequality_constraints; ++row) {
        if (A_i_p[row] != Scalar(0)) {
          Scalar α_row = -(c_i[row] - z[row] / ρ) / A_i_p[row];
          if (α_row > Scalar(0) && α_row < α_max) {
            breakpoints.emplace_back(α_row, row);
          }
        }
      }
      std::sort(breakpoints.begin(), breakpoints.end());

      // φ′ and its slope at the start of the current segment
      Scalar α_start(0);
      Scalar D_φ = D_ψ;
      Scalar slope =
          step.p_x.dot(lhs.template selfadjointView<Eigen::Lower>() * step.p_x);

      for (const auto& [α_row, row] : breakpoints) {
        // Stop if φ′ crosses zero before this breakpoint
        Scalar D_φ_row = D_φ + slope * (α_row - α_start);
        if (D_φ_row >= Scalar(0)) {
          break;
        }

        α_start = α_row;
        D_φ = D_φ_row;

        // Constraints moving toward violation enter the active set and add
        // curvature; the rest leave it
        Scalar Δslope = ρ * A_i_p[row] * A_i_p[row];
        slope += A_i_p[row] < Scalar(0) ? Δslope : -Δslope;
      }

      if (slope > Scalar(0)) {
        α = min(α_start - D_φ / slope, α_max);
      }
    }

    // Whether the inner minimization of ψ can't make further progress
    bool stalled = false;

    // Accepts the full step if it reduces ‖∇ψ‖_∞. Otherwise, stays at the
    // current iterate and reports a stall.
    //
    // This is for when the merit function can't distinguish good steps from bad
    // ones due to round-off error.
    auto accept_full_step_or_stall = [&] {
      trial_x = manifold.retraction(x, α_max, step.p_x);

      trial_f = matrices.f(trial_x);
      trial_c_e = matrices.c_e(trial_x);
      trial_c_i = matrices.c_i(trial_x);

      if (trial_function_values.all_finite() &&
          merit_gradient(trial_x, trial_function_values,
                         {matrices.g(trial_x), matrices.A_e(trial_x),
                          matrices.A_i(trial_x)})
                  .template lpNorm<Eigen::Infinity>() <
              rhs.template lpNorm<Eigen::Infinity>()) {
        α = α_max;
      } else {
        trial_x = x;
        trial_function_values = function_values;
        stalled = true;
      }
    };

    // If the step's predicted decrease is below the round-off error in ψ, as
    // happens near convergence, skip the line search
    const bool skip_line_search =
        -D_ψ <= Scalar(10) * std::numeric_limits<Scalar>::epsilon() *
                    abs(current_entry.cost);
    if (skip_line_search) {
      accept_full_step_or_stall();
    }

    // The minimum step size is relative to the line search's initial step size
    // because the Newton step can be arbitrarily long when regularization
    // provides its only curvature
    const Scalar α_min = Scalar(1e-7) * α;

    // Loop until a step is accepted
    while (!skip_line_search) {
      trial_x = manifold.retraction(x, α, step.p_x);

      trial_f = matrices.f(trial_x);
      trial_c_e = matrices.c_e(trial_x);
      trial_c_i = matrices.c_i(trial_x);

      // If f(xₖ + αpₖˣ), cₑ(xₖ + αpₖˣ), or cᵢ(xₖ + αpₖˣ) aren't finite, reduce
      // step size immediately
      if (!trial_function_values.all_finite()) {
        // Reduce step size
        α *= α_reduction_factor;
        continue;
      }

      // Check whether filter accepts trial iterate
      FilterEntry trial_entry{merit(trial_x, trial_function_values)};
      if (filter.try_add(current_entry, trial_entry, D_ψ, α)) {
        // Accept step
        break;
      }

      // Reduce step size
      α *= α_reduction_factor;

      // If step size hit a minimum, fall back to checking ‖∇ψ‖_∞
      if (α < α_min) {
        accept_full_step_or_stall();
        break;
      }
    }

    phase_tracer.stop();

    stalled = stalled || is_negligible_change(x, trial_x);

    // Update iterates
    x = trial_x;

    function_values = trial_function_values;

    // Update active set
    for (int row = 0; row < matrices.num_inequality_constraints; ++row) {
      a[row] = z[row] - ρ * c_i[row] > Scalar(0) ? Scalar(1) : Scalar(0);
    }

    // Update autodiff for Jacobians and Hessian
    first_derivatives = {matrices.g(x), matrices.A_e(x), matrices.A_i(x)};
    H = matrices.H(x, y, z, ρ, a);

    // Update the error
    E_0 = unscaled_kkt_error_inf_norm<Scalar>(
        matrices.scaling, iterates, function_values, first_derivatives,
        options.tolerance);

    // ‖∇ψ‖_∞ / s_d
    const Scalar E_ψ = merit_gradient(x, function_values, first_derivatives)
                           .template lpNorm<Eigen::Infinity>() /
                       stationarity_error_scaling<Scalar>(
                           iterates, first_derivatives, options.tolerance);

    // If ψ was minimized, update the multipliers. If the solver stalled, try
    // the least-squares multipliers first.
    const bool minimized = E_ψ <= ω;
    if (!minimized && stalled && !skip_line_search) {
      // The line search failed. A small σ allows steps long enough to cross
      // many inequality constraints' boundaries, so increase it.
      σ = min(Scalar(10) * σ, σ_max);
    }
    if (minimized || (stalled && !try_least_squares_multipliers())) {
      if (!update_multipliers_and_penalty() && E_0 > options.tolerance) {
        return ExitStatus::LOCALLY_INFEASIBLE;
      }
    }

    inner_iter_tracer.stop();

    if (options.diagnostics) {
      print_al_iterate_diagnostics(
          iterations, IterationType::NORMAL,
          inner_iter_tracer.current_duration(), E_0, f,
          constraint_violation(c_e, c_i), Scalar(z.transpose() * c_i), ρ,
          solver.hessian_regularization(),
          step.p_x.template lpNorm<Eigen::Infinity>(), Scalar(0), α, α_max,
          α_reduction_factor, Scalar(1));
    }

    ++iterations;

    // Check for max iterations
    if (iterations >= options.max_iterations) {
      return ExitStatus::MAX_ITERATIONS_EXCEEDED;
    }

    // Check for max wall clock time
    if (std::chrono::steady_clock::now() - solve_start_time > options.timeout) {
      return ExitStatus::TIMEOUT;
    }
  }

  return ExitStatus::SUCCESS;
}

// @cond Suppress Doxygen
extern template SLEIPNIR_DLLEXPORT ExitStatus
al(const ALMatrixCallbacks<double>& matrix_callbacks,
   std::span<std::function<ControlFlow(const IterationInfo<double>& info)>>
       iteration_callbacks,
   const Options<double>& options, Eigen::VectorX<double>& x);

extern template SLEIPNIR_DLLEXPORT ExitStatus
al(const ALMatrixCallbacks<double>& matrix_callbacks,
   std::span<std::function<ControlFlow(const IterationInfo<double>& info)>>
       iteration_callbacks,
   const Options<double>& options, ALIterates<double>& iterates);
// @endcond

}  // namespace slp
