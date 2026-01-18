// Copyright (c) Sleipnir contributors

#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>  // IWYU pragma: keep
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <utility>

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <gch/small_vector.hpp>

#include "sleipnir/optimization/solver/control_flow.hpp"
#include "sleipnir/optimization/solver/detail/all_finite.hpp"
#include "sleipnir/optimization/solver/detail/barrier_parameter.hpp"
#include "sleipnir/optimization/solver/detail/constraint_violation.hpp"
#include "sleipnir/optimization/solver/detail/feasibility_restoration.hpp"
#include "sleipnir/optimization/solver/detail/feasibility_restoration_cycle_detector.hpp"
#include "sleipnir/optimization/solver/detail/filter.hpp"
#include "sleipnir/optimization/solver/detail/first_derivatives.hpp"
#include "sleipnir/optimization/solver/detail/fraction_to_the_boundary_rule.hpp"
#include "sleipnir/optimization/solver/detail/function_values.hpp"
#include "sleipnir/optimization/solver/detail/ipm_initial_iterate.hpp"
#include "sleipnir/optimization/solver/detail/kkt_error.hpp"
#include "sleipnir/optimization/solver/detail/kkt_system.hpp"
#include "sleipnir/optimization/solver/detail/time_trace.hpp"
#include "sleipnir/optimization/solver/exit_status.hpp"
#include "sleipnir/optimization/solver/ipm_matrix_callbacks.hpp"
#include "sleipnir/optimization/solver/iterates.hpp"
#include "sleipnir/optimization/solver/iteration_info.hpp"
#include "sleipnir/optimization/solver/options.hpp"
#include "sleipnir/util/assert.hpp"
#include "sleipnir/util/detail/print_diagnostics.hpp"
#include "sleipnir/util/detail/scope_exit.hpp"
#include "sleipnir/util/detail/time_tracer.hpp"
#include "sleipnir/util/symbol_exports.hpp"

// See docs/algorithms.md#Works_cited for citation definitions.
//
// See docs/algorithms.md#Interior-point_method for a derivation of the
// interior-point method formulation being used.

namespace slp {

/// Finds the optimal solution to a nonlinear program using the interior-point
/// method.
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
ExitStatus ipm(
    const IPMMatrixCallbacks<Scalar>& matrix_callbacks,
    std::span<std::function<ControlFlow(const IterationInfo<Scalar>& info)>>
        iteration_callbacks,
    const Options<Scalar>& options,
#ifdef SLEIPNIR_ENABLE_BOUND_PROJECTION
    const Eigen::ArrayX<bool>& bound_constraint_mask,
#endif
    Eigen::VectorX<Scalar>& x) {
  using DenseVector = Eigen::VectorX<Scalar>;

  // Leave every entry of the initial iterate unset
  IPMIterates<Scalar> iterates{
      .x = std::move(x),
      .s = DenseVector::Constant(matrix_callbacks.num_inequality_constraints,
                                 std::numeric_limits<Scalar>::quiet_NaN()),
      .y = DenseVector::Constant(matrix_callbacks.num_equality_constraints,
                                 std::numeric_limits<Scalar>::quiet_NaN()),
      .z = DenseVector::Constant(matrix_callbacks.num_inequality_constraints,
                                 std::numeric_limits<Scalar>::quiet_NaN())};
  Scalar μ(0);
  int iterations = 0;

  const auto status = ipm(matrix_callbacks, iteration_callbacks, options, false,
#ifdef SLEIPNIR_ENABLE_BOUND_PROJECTION
                          bound_constraint_mask,
#endif
                          iterates, μ, iterations);

  x = std::move(iterates.x);

  return status;
}

/// Finds the optimal solution to a nonlinear program using the interior-point
/// method.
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
/// Outside feasibility restoration, NaN entries of s, y, and z are unset, and
/// unset and out-of-bounds entries are filled by fill_ipm_initial_iterate().
/// The initial barrier parameter is then chosen from the initial iterate.
///
/// @tparam Scalar Scalar type.
/// @param[in] matrix_callbacks Matrix callbacks.
/// @param[in] iteration_callbacks The list of callbacks to call at the
///     beginning of each iteration.
/// @param[in] options Solver options.
/// @param[in] in_feasibility_restoration Whether solver is in feasibility
///     restoration mode.
/// @param[in,out] iterates The initial guess and output location for the
///     iterates.
/// @param[in,out] μ The initial guess and output location for the barrier
///     parameter. The initial guess is only used in feasibility restoration.
/// @param[in,out] iterations The iteration counter.
/// @pre The matrix callbacks return matrices with the documented dimensions.
/// @return The exit status.
template <typename Scalar>
ExitStatus ipm(
    const IPMMatrixCallbacks<Scalar>& matrix_callbacks,
    std::span<std::function<ControlFlow(const IterationInfo<Scalar>& info)>>
        iteration_callbacks,
    const Options<Scalar>& options, bool in_feasibility_restoration,
#ifdef SLEIPNIR_ENABLE_BOUND_PROJECTION
    const Eigen::ArrayX<bool>& bound_constraint_mask,
#endif
    IPMIterates<Scalar>& iterates, Scalar& μ, int& iterations) {
  using DenseVector = Eigen::VectorX<Scalar>;
  using SparseMatrix = Eigen::SparseMatrix<Scalar>;

  using std::isfinite;

  auto& [x, s, y, z] = iterates;

  const auto solve_start_time = std::chrono::steady_clock::now();

  using namespace detail;
  using enum SolveTimeTracerID;

  // Prints final solver diagnostics when the solver exits
  //
  // Feasibility restoration still traces so its iterations can be printed, but
  // the outer solver prints the final solver diagnostics.
  SolveDiagnostics<ipm_time_trace> diagnostics{options.diagnostics,
                                               !in_feasibility_restoration};

  // Set up traced matrix callbacks if diagnostics are enabled. Feasibility
  // restoration's callbacks call the outer solver's, which are already traced.
#ifndef SLEIPNIR_DISABLE_DIAGNOSTICS
  std::optional<IPMMatrixCallbacks<Scalar>> traced_matrices;
  if (options.diagnostics && !in_feasibility_restoration) {
    traced_matrices.emplace(
        matrix_callbacks.manifold, matrix_callbacks.num_equality_constraints,
        matrix_callbacks.num_inequality_constraints,
        traced(diagnostics[COST], matrix_callbacks.f),
        traced(diagnostics[GRADIENT], matrix_callbacks.g),
        traced(diagnostics[HESSIAN], matrix_callbacks.H),
        traced(diagnostics[HESSIAN_CONSTRAINTS], matrix_callbacks.H_c),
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

  IPMFunctionValues<Scalar> function_values{
      .f = matrices.f(x), .c_e = matrices.c_e(x), .c_i = matrices.c_i(x)};
  IPMFirstDerivatives<Scalar> first_derivatives{
      .g = matrices.g(x), .A_e = matrices.A_e(x), .A_i = matrices.A_i(x)};
  auto& [f, c_e, c_i] = function_values;
  auto& [g, A_e, A_i] = first_derivatives;

  // Barrier parameter minimum
  const Scalar μ_min = matrices.scaling.f * options.tolerance / Scalar(10);

  // Feasibility restoration constructs its own initial iterate
  if (!in_feasibility_restoration) {
    fill_ipm_initial_iterate(c_i, μ_min, s, y, z);
  }

  SparseMatrix H = matrices.H(x, y, z);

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

  IPMIterates<Scalar> trial_iterates;
  auto& [trial_x, trial_s, trial_y, trial_z] = trial_iterates;

  IPMFunctionValues<Scalar> trial_function_values;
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

#ifdef SLEIPNIR_ENABLE_BOUND_PROJECTION
  // We set sʲ = cᵢʲ(x) for each bound inequality constraint index j
  s = bound_constraint_mask.select(c_i, s);
#endif

  // Fraction-to-the-boundary rule scale factor minimum
  constexpr Scalar τ_min(0.99);

  // Fraction-to-the-boundary rule scale factor τ
  Scalar τ = τ_min;

  IPMKKTSystem<Scalar> kkt_system{H, A_e, A_i};

  // Feasibility restoration chooses its own initial barrier parameter
  if (!in_feasibility_restoration) {
    choose_ipm_initial_iterate(matrices, kkt_system, iterates, function_values,
                               first_derivatives, H, μ_min, τ,
#ifdef SLEIPNIR_ENABLE_BOUND_PROJECTION
                               bound_constraint_mask,
#endif
                               μ);
  }

  Filter<Scalar> filter{constraint_violation(c_e, c_i, s)};

  // The smallest KKT error of a step accepted by the KKT error reduction
  // fallback for the current barrier parameter. Each fallback step must improve
  // on it, so finitely many fallback steps are taken before the barrier
  // subproblem converges.
  Scalar fallback_kkt_error = std::numeric_limits<Scalar>::infinity();

  // This should be run when the error is below a desired threshold for the
  // current barrier parameter
  auto update_barrier_parameter_and_reset_filter = [&] {
    μ = next_barrier_parameter(μ, μ_min);

    // Update the fraction-to-the-boundary rule scaling factor.
    //
    //   τⱼ = max(τₘᵢₙ, 1 − μⱼ)
    //
    // See equation (8) of [2].
    τ = std::max(τ_min, Scalar(1) - μ);

    // Reset the filter when the barrier parameter is updated
    filter.reset();
    fallback_kkt_error = std::numeric_limits<Scalar>::infinity();
  };

  // Step size reduction factor
  constexpr Scalar α_reduction_factor(0.5);

  int full_step_rejected_counter = 0;

  StallDetector<Scalar> stall_detector;

  FeasibilityRestorationCycleDetector<Scalar>
      feasibility_restoration_cycle_detector;

  // Error
  Scalar E_0 = unscaled_kkt_error_inf_norm<Scalar>(
      matrices.scaling, iterates, function_values, first_derivatives, Scalar(0),
      options.tolerance);

  setup_tracer.stop();

  // Prints initial iterate diagnostics now and closes the iterate diagnostics
  // table when the solver exits.
  //
  // Feasibility restoration's iterations are printed in the outer solver's
  // table, so it doesn't open its own.
  IterateDiagnosticsTable table{
      options.diagnostics && !in_feasibility_restoration,
      E_0,
      f,
      constraint_violation(c_e, c_i, s),
      s.dot(z),
      μ};

  while (E_0 > options.tolerance) {
    ScopedTimeTracer inner_iter_tracer{diagnostics[ITERATION]};

    // Check for diverging iterates
    if (x.template lpNorm<Eigen::Infinity>() > Scalar(1e10) || !x.allFinite() ||
        s.template lpNorm<Eigen::Infinity>() > Scalar(1e10) || !s.allFinite()) {
      return ExitStatus::DIVERGING_ITERATES;
    }

    PhaseTimeTracer phase_tracer{diagnostics[CALLBACKS]};

    // Call iteration callbacks
    for (const auto& callback : iteration_callbacks) {
      if (callback({iterations, x, s, y, z, g, H, A_e, A_i}) ==
          ControlFlow::BREAK) {
        return ExitStatus::CALLBACK_REQUESTED_STOP;
      }
    }

    phase_tracer.next(diagnostics[KKT_MATRIX_BUILD]);

    kkt_system.build(H, A_e, A_i, s, z);

    phase_tracer.next(diagnostics[KKT_MATRIX_FACTOR]);

    if (!kkt_system.factorize()) [[unlikely]] {
      return ExitStatus::FACTORIZATION_FAILED;
    }

    phase_tracer.next(diagnostics[KKT_SYSTEM_SOLVE]);

    auto step = kkt_system.solve(g, A_e, A_i, y, s, z, μ, c_e, c_i - s);

    phase_tracer.next(diagnostics[LINE_SEARCH]);

    bool call_feasibility_restoration = false;

    // αᵐᵃˣ = max(α ∈ (0, 1] : sₖ + αpₖˢ ≥ (1−τⱼ)sₖ)
    Scalar α_max = fraction_to_the_boundary_rule<Scalar>(s, step.p_s, τ);
    Scalar α = α_max;

    // αₖᶻ = max(α ∈ (0, 1] : zₖ + αpₖᶻ ≥ (1−τⱼ)zₖ)
    Scalar α_z = fraction_to_the_boundary_rule<Scalar>(z, step.p_z, τ);

    const FilterEntry<Scalar> current_entry{s, function_values, μ};

    // Compute the directional derivative of the log-barrier function along the
    // search direction.
    //
    //   ϕ_μ(x, s) = f(x) − μ∑ᵢ ln(sᵢ)
    //
    //   D_ϕ = ∇ϕ_μ(x, s)ᵀ[pˣ pˢ]
    //       = ∇f(x)ᵀpˣ − μ∑ᵢ pᵢˢ/sᵢ
    const Scalar D_ϕ =
        g.transpose() * step.p_x - μ * s.cwiseInverse().dot(step.p_s);

    const Scalar α_min = filter.min_step_size(current_entry, D_ϕ);

    // If maximum step size is below minimum, invoke feasibility restoration
    if (α < α_min) {
      call_feasibility_restoration = true;
    }

    // α_min can be zero (e.g., when the constraint violation is zero), so also
    // end the line search when the step becomes negligible relative to the
    // iterate. This bounds the number of step size reductions.
    auto step_is_negligible = [&](Scalar α) {
      trial_x = manifold.retraction(x, α, step.p_x);
      return is_negligible_change(x, trial_x) &&
             is_negligible_change(s, (s + α * step.p_s).eval());
    };

    // Loop until a step is accepted
    while (!call_feasibility_restoration) {
      trial_x = manifold.retraction(x, α, step.p_x);
      trial_c_i = matrices.c_i(trial_x);
      if (options.feasible_ipm && c_i.cwiseGreater(Scalar(0)).all()) {
        // If the inequality constraints are all feasible, prevent them from
        // becoming infeasible again.
        //
        // See equation (19.30) of [1].
        trial_s = trial_c_i;
      } else {
        trial_s = s + α * step.p_s;
      }
      trial_y = y + α * step.p_y;
      trial_z = z + α_z * step.p_z;

      trial_f = matrices.f(trial_x);
      trial_c_e = matrices.c_e(trial_x);

      // If f(xₖ + αpₖˣ), cₑ(xₖ + αpₖˣ), or cᵢ(xₖ + αpₖˣ) aren't finite, reduce
      // step size immediately
      if (!trial_function_values.all_finite()) {
        // Reduce step size
        α *= α_reduction_factor;

        if (α < α_min || step_is_negligible(α)) {
          call_feasibility_restoration = true;
          break;
        }
        continue;
      }

      // Check whether filter accepts trial iterate
      FilterEntry trial_entry{trial_s, trial_function_values, μ};
      if (filter.try_add(current_entry, trial_entry, D_ϕ, α)) {
        // Accept step
        break;
      }

      Scalar prev_constraint_violation = constraint_violation(c_e, c_i, s);
      Scalar next_constraint_violation =
          constraint_violation(trial_c_e, trial_c_i, trial_s);

      // Second-order corrections
      //
      // If first trial point was rejected and constraint violation stayed the
      // same or went up, apply second-order corrections
      if (α == α_max &&
          next_constraint_violation >= prev_constraint_violation) {
        // Apply second-order corrections. See section 2.4 of [2].
        auto soc_step = step;

        Scalar α_soc = α;
        Scalar α_z_soc = α_z;
        DenseVector c_e_soc = c_e;
        DenseVector c_i_minus_s_soc = c_i - s;

        Scalar soc_constraint_violation = next_constraint_violation;

        bool step_acceptable = false;
        for (int soc_iteration = 0; soc_iteration < 5 && !step_acceptable;
             ++soc_iteration) {
          ScopedTimeTracer soc_tracer{diagnostics[SOC]};

          scope_exit soc_exit{[&] {
            soc_tracer.stop();

            if (options.diagnostics && step_acceptable) {
              print_iterate_diagnostics(
                  iterations, IterationType::SECOND_ORDER_CORRECTION,
                  soc_tracer.current_duration(),
                  unscaled_kkt_error_inf_norm<Scalar>(
                      matrices.scaling, trial_iterates, trial_function_values,
                      first_derivatives, Scalar(0), options.tolerance),
                  trial_f, constraint_violation(trial_c_e, trial_c_i, trial_s),
                  trial_s.dot(trial_z), μ, kkt_system.hessian_regularization(),
                  kkt_system.constraint_jacobian_regularization(),
                  soc_step.primal_inf_norm(), soc_step.dual_inf_norm(), α_soc,
                  Scalar(1), α_reduction_factor, α_z_soc);
            }
          }};

          // Solve the Newton-KKT system with corrected constraint values
          //
          //   cₑˢᵒᶜ = αˢᵒᶜcₑ(xₖ) + cₑ(xₖ + αˢᵒᶜpˣˢᵒᶜ)
          //   (cᵢ − s)ˢᵒᶜ =
          //     αˢᵒᶜ(cᵢ(xₖ) − sₖ) + cᵢ(xₖ + αˢᵒᶜpˣˢᵒᶜ) − (sₖ + αˢᵒᶜpˢˢᵒᶜ)
          c_e_soc = α_soc * c_e_soc + trial_c_e;
          c_i_minus_s_soc = α_soc * c_i_minus_s_soc + trial_c_i - trial_s;
          soc_step = kkt_system.solve(g, A_e, A_i, y, s, z, μ, c_e_soc,
                                      c_i_minus_s_soc);

          // αˢᵒᶜ = max(α ∈ (0, 1] : sₖ + αpₖˢ ≥ (1−τⱼ)sₖ)
          // αₖᶻˢᵒᶜ = max(α ∈ (0, 1] : zₖ + αpₖᶻ ≥ (1−τⱼ)zₖ)
          α_soc = fraction_to_the_boundary_rule<Scalar>(s, soc_step.p_s, τ);
          α_z_soc = fraction_to_the_boundary_rule<Scalar>(z, soc_step.p_z, τ);

          trial_x = manifold.retraction(x, α_soc, soc_step.p_x);
          trial_s = s + α_soc * soc_step.p_s;
          trial_y = y + α_soc * soc_step.p_y;
          trial_z = z + α_z_soc * soc_step.p_z;

          trial_f = matrices.f(trial_x);
          trial_c_e = matrices.c_e(trial_x);
          trial_c_i = matrices.c_i(trial_x);

          // Check whether filter accepts trial iterate
          FilterEntry trial_entry{trial_s, trial_function_values, μ};
          if (filter.try_add(current_entry, trial_entry, D_ϕ, α)) {
            step = soc_step;
            α = α_soc;
            α_z = α_z_soc;
            step_acceptable = true;
            break;
          }

          // Constraint violation scale factor for second-order corrections
          constexpr Scalar κ_soc(0.99);

          // If constraint violation hasn't been sufficiently reduced, stop
          // making second-order corrections
          next_constraint_violation =
              constraint_violation(trial_c_e, trial_c_i, trial_s);
          if (next_constraint_violation > κ_soc * soc_constraint_violation) {
            break;
          }

          soc_constraint_violation = next_constraint_violation;
        }

        if (step_acceptable) {
          // Accept step
          break;
        }
      }

      // If we got here and α is the full step, the full step was rejected.
      // Increment the full-step rejected counter to keep track of how many full
      // steps have been rejected in a row.
      if (α == α_max) {
        ++full_step_rejected_counter;
      }

      // If the full step was rejected enough times in a row, reset the filter
      // if it may be impeding progress
      if (full_step_rejected_counter >= 4 && filter.try_reset(current_entry)) {
        continue;
      }

      // Reduce step size
      α *= α_reduction_factor;

      // If step size hit a minimum or the step became negligible, check if the
      // KKT error was reduced. If it wasn't, invoke feasibility restoration.
      if (α < α_min || step_is_negligible(α)) {
        Scalar current_kkt_error = kkt_error_one_norm<Scalar>(
            iterates, function_values, first_derivatives, μ);

        trial_x = manifold.retraction(x, α_max, step.p_x);
        trial_s = s + α_max * step.p_s;
        trial_y = y + α_max * step.p_y;
        trial_z = z + α_z * step.p_z;

        trial_f = matrices.f(trial_x);
        trial_c_e = matrices.c_e(trial_x);
        trial_c_i = matrices.c_i(trial_x);

        Scalar next_kkt_error = kkt_error_one_norm<Scalar>(
            trial_iterates, trial_function_values,
            IPMFirstDerivatives<Scalar>{matrices.g(trial_x),
                                        matrices.A_e(trial_x),
                                        matrices.A_i(trial_x)},
            μ);

        // If the step using αᵐᵃˣ reduced the KKT error below the current
        // iterate's and every previous fallback step's, accept it anyway
        if (next_kkt_error <= Scalar(0.999) * std::min(current_kkt_error,
                                                       fallback_kkt_error) &&
            constraint_violation(trial_c_e, trial_c_i, trial_s) <=
                filter.max_constraint_violation) {
          // Accept step
          fallback_kkt_error = next_kkt_error;
          α = α_max;
          break;
        }

        call_feasibility_restoration = true;
        break;
      }
    }

    phase_tracer.stop();

    // If solver stalled, invoke feasibility restoration
    if (!call_feasibility_restoration && !in_feasibility_restoration) {
      FilterEntry trial_entry{trial_s, trial_function_values, μ};
      if (stall_detector.update(current_entry, trial_entry, α,
                                filter.min_constraint_violation)) {
        call_feasibility_restoration = true;
      }
    }

    if (call_feasibility_restoration) {
      ScopedTimeTracer feasibility_restoration_tracer{
          diagnostics[FEASIBILITY_RESTORATION]};

      // If already in feasibility restoration mode, running it again won't help
      if (in_feasibility_restoration) {
        return ExitStatus::FEASIBILITY_RESTORATION_FAILED;
      }

      FilterEntry initial_entry{s, function_values, μ};

      // Augment the filter with the current iterate so the normal phase can't
      // return to it
      filter.add(initial_entry);

      feasibility_restoration_cycle_detector.record_entry(
          initial_entry.constraint_violation);
      const bool run_feasibility_restoration_to_convergence =
          feasibility_restoration_cycle_detector.is_cycling();

      // Feasibility restoration phase
      gch::small_vector<
          std::function<ControlFlow(const IterationInfo<Scalar>& info)>>
          callbacks;
      for (auto& callback : iteration_callbacks) {
        callbacks.emplace_back(callback);
      }
      callbacks.emplace_back([&](const IterationInfo<Scalar>& info) {
        if (run_feasibility_restoration_to_convergence) {
          return ControlFlow::CONTINUE;
        }

        DenseVector trial_x = info.x.segment(0, x.rows());

        const IPMFunctionValues<Scalar> trial_function_values{
            matrices.f(trial_x), matrices.c_e(trial_x), matrices.c_i(trial_x)};

        // Feasibility restoration re-centers the slacks when it returns, so
        // check the iterate the normal phase will resume from
        DenseVector trial_s =
            (trial_function_values.c_i.array() >= Scalar(1e-2))
                .select(trial_function_values.c_i,
                        info.s.segment(0, matrices.num_inequality_constraints));

        // If the current iterate sufficiently reduces constraint violation and
        // is accepted by the normal filter, stop feasibility restoration
        FilterEntry trial_entry{trial_s, trial_function_values, μ};
        if (trial_entry.constraint_violation <
                Scalar(0.9) * initial_entry.constraint_violation &&
            filter.is_acceptable(trial_entry)) {
          return ControlFlow::BREAK;
        } else {
          return ControlFlow::CONTINUE;
        }
      });
      auto status =
          feasibility_restoration<Scalar>(matrices, callbacks, options,
#ifdef SLEIPNIR_ENABLE_BOUND_PROJECTION
                                          bound_constraint_mask,
#endif
                                          iterates, μ, iterations);

      if (status != ExitStatus::SUCCESS) {
        // Report failure
        return status;
      }

      function_values = {matrices.f(x), matrices.c_e(x), matrices.c_i(x)};

      // Resuming from an iterate the filter rejects would break the filter's
      // convergence guarantee, and continuing feasibility restoration from its
      // converged point would return that point again, so report failure.
      //
      // The returned iterate can be rejected because feasibility restoration
      // stops at its own convergence tolerance instead of driving constraint
      // violation to zero, so the filter can still hold entries with lower cost
      // and constraint violation.
      if (!filter.is_acceptable(FilterEntry{s, function_values, μ})) {
        return ExitStatus::FEASIBILITY_RESTORATION_FAILED;
      }
    } else {
      // If full step was accepted, reset full-step rejected counter
      if (α == α_max) {
        full_step_rejected_counter = 0;
      }

      // Update iterates and function values
      iterates = trial_iterates;
      function_values = trial_function_values;
    }

    // A requirement for the convergence proof is that the primal-dual barrier
    // term Hessian Σₖ₊₁ does not deviate arbitrarily much from the primal
    // barrier term Hessian μSₖ₊₁⁻².
    //
    //   Σₖ₊₁ = μSₖ₊₁⁻²
    //   Sₖ₊₁⁻¹Zₖ₊₁ = μSₖ₊₁⁻²
    //   Zₖ₊₁ = μSₖ₊₁⁻¹
    //
    // We ensure this by resetting
    //
    //   zₖ₊₁ = clamp(zₖ₊₁, 1/κ_Σ μ/sₖ₊₁, κ_Σ μ/sₖ₊₁)
    //
    // for some fixed κ_Σ ≥ 1 after each step. See equation (16) of [2].
    for (int row = 0; row < z.rows(); ++row) {
      constexpr Scalar κ_Σ(1e10);
      z[row] =
          std::clamp(z[row], Scalar(1) / κ_Σ * μ / s[row], κ_Σ * μ / s[row]);
    }

    // Update autodiff for Jacobians and Hessian
    A_e = matrices.A_e(x);
    A_i = matrices.A_i(x);
    g = matrices.g(x);
    H = matrices.H(x, y, z);

    // Update the error
    E_0 = unscaled_kkt_error_inf_norm<Scalar>(
        matrices.scaling, iterates, function_values, first_derivatives,
        Scalar(0), options.tolerance);

    // Update the barrier parameter if necessary
    if (E_0 > options.tolerance) {
      // While the error is below the desired threshold for this barrier
      // parameter value, decrease the barrier parameter further
      Scalar E_μ = kkt_error_inf_norm<Scalar>(
          iterates, function_values, first_derivatives, μ, options.tolerance);
      while (μ > μ_min && E_μ <= barrier_subproblem_tolerance(μ)) {
        update_barrier_parameter_and_reset_filter();
        E_μ = kkt_error_inf_norm<Scalar>(
            iterates, function_values, first_derivatives, μ, options.tolerance);
      }
    }

    inner_iter_tracer.stop();

    if (options.diagnostics) {
      print_iterate_diagnostics(iterations,
                                in_feasibility_restoration
                                    ? IterationType::FEASIBILITY_RESTORATION
                                    : IterationType::NORMAL,
                                inner_iter_tracer.current_duration(), E_0, f,
                                constraint_violation(c_e, c_i, s), s.dot(z), μ,
                                kkt_system.hessian_regularization(),
                                kkt_system.constraint_jacobian_regularization(),
                                step.primal_inf_norm(), step.dual_inf_norm(), α,
                                α_max, α_reduction_factor, α_z);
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

  if (!isfinite(E_0)) {
    return ExitStatus::DIVERGING_ITERATES;
  } else {
    return ExitStatus::SUCCESS;
  }
}

// @cond Suppress Doxygen
extern template SLEIPNIR_DLLEXPORT ExitStatus
ipm(const IPMMatrixCallbacks<double>& matrix_callbacks,
    std::span<std::function<ControlFlow(const IterationInfo<double>& info)>>
        iteration_callbacks,
    const Options<double>& options,
#ifdef SLEIPNIR_ENABLE_BOUND_PROJECTION
    const Eigen::ArrayX<bool>& bound_constraint_mask,
#endif
    Eigen::VectorX<double>& x);

extern template SLEIPNIR_DLLEXPORT ExitStatus
ipm(const IPMMatrixCallbacks<double>& matrix_callbacks,
    std::span<std::function<ControlFlow(const IterationInfo<double>& info)>>
        iteration_callbacks,
    const Options<double>& options, bool in_feasibility_restoration,
#ifdef SLEIPNIR_ENABLE_BOUND_PROJECTION
    const Eigen::ArrayX<bool>& bound_constraint_mask,
#endif
    IPMIterates<double>& iterates, double& μ, int& iterations);
// @endcond

}  // namespace slp
