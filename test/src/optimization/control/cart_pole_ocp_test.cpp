// Copyright (c) Sleipnir contributors

#include <chrono>
#include <format>
#include <fstream>
#include <numbers>

#include <Eigen/Core>
#include <catch2/catch_message.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/optimization/control/dynamics_type.hpp>
#include <sleipnir/optimization/control/ocp.hpp>
#include <sleipnir/optimization/control/timestep_method.hpp>
#include <sleipnir/optimization/control/transcription_method.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>
#include <sleipnir/util/detail/pool.hpp>
#include <sleipnir/util/detail/scope_exit.hpp>

#include "cart_pole_util.hpp"
#include "catch_matchers.hpp"
#include "catch_string_converters.hpp"
#include "lerp.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

TEMPLATE_TEST_CASE("OCP - Cart-pole", "[OCP]", SCALAR_TYPES) {
  using T = TestType;

  slp::detail::scope_exit exit{
      [] { CHECK(slp::detail::global_pool_resource().blocks_in_use() == 0u); }};

  constexpr std::chrono::duration<T> TOTAL_TIME{T(5)};
  constexpr std::chrono::duration<T> dt{T(0.05)};
  constexpr int N = static_cast<int>(TOTAL_TIME / dt);

  constexpr T u_max(20);  // N
  constexpr T d_max(2);   // m

  constexpr Eigen::Vector4<T> x_initial{{T(0), T(0), T(0), T(0)}};
  constexpr Eigen::Vector4<T> x_final{{T(1), T(std::numbers::pi), T(0), T(0)}};

  slp::OCP<T> problem(4, 1, dt, N, CartPoleUtil<T>::dynamics_variable,
                      slp::DynamicsType::EXPLICIT_ODE,
                      slp::TimestepMethod::VARIABLE_SINGLE,
                      slp::TranscriptionMethod::DIRECT_COLLOCATION);

  // x = [q, q̇]ᵀ = [x, θ, ẋ, θ̇]ᵀ
  auto X = problem.X();

  // Initial guess
  for (int k = 0; k < N + 1; ++k) {
    X[k][0].set_value(lerp(x_initial[0], x_final[0], T(k) / T(N)));
    X[k][1].set_value(lerp(x_initial[1], x_final[1], T(k) / T(N)));
  }

  // Initial conditions
  problem.constrain_initial_state(x_initial);

  // Final conditions
  problem.constrain_final_state(x_final);

  // Cart position constraints
  problem.for_each_step([&](const slp::RealVector<T>& x,
                            [[maybe_unused]]
                            const slp::RealVector<T>& u) {
    problem.subject_to(slp::bounds(T(0), x[0], d_max));
  });

  // Input constraints
  problem.set_lower_input_bound(-u_max);
  problem.set_upper_input_bound(u_max);

  // u = f_x
  auto U = problem.U();

  // Minimize sum squared inputs
  slp::Real J = T(0);
  for (int k = 0; k < N; ++k) {
    J += U.col(k).T() * U.col(k);
  }
  problem.minimize(J);

  CHECK(problem.cost_function_type() == slp::ExpressionType::QUADRATIC);
  CHECK(problem.equality_constraint_type() == slp::ExpressionType::NONLINEAR);
  CHECK(problem.inequality_constraint_type() == slp::ExpressionType::LINEAR);

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // Verify initial state
  CHECK_THAT(X[0].value(0), WithinAbs(x_initial[0], solution_tolerance<T>(1)));
  CHECK_THAT(X[0].value(1), WithinAbs(x_initial[1], solution_tolerance<T>(1)));
  CHECK_THAT(X[0].value(2), WithinAbs(x_initial[2], solution_tolerance<T>(1)));
  CHECK_THAT(X[0].value(3), WithinAbs(x_initial[3], solution_tolerance<T>(1)));

  // Verify solution
  for (int k = 0; k < N; ++k) {
    // Cart position constraints
    CHECK(X[k].value(0) >= -solution_tolerance<T>(1));
    CHECK(X[k].value(0) <= d_max + solution_tolerance<T>(1));

    // Input constraints
    CHECK(U.value(0, k) >= -u_max - solution_tolerance<T>(1));
    CHECK(U.value(0, k) <= u_max + solution_tolerance<T>(1));

    // Dynamics constraints
    //
    // Direct collocation constrains the system dynamics at the midpoint of a
    // cubic Hermite spline through each pair of adjacent states.
    constexpr auto f = &CartPoleUtil<T>::dynamics_scalar;
    T h = problem.dt().value(0, k);
    Eigen::Vector4<T> x_begin = X[k].value();
    Eigen::Vector4<T> x_end = X[k + 1].value();
    Eigen::Vector<T, 1> u_begin = U.col(k).value();
    Eigen::Vector<T, 1> u_end = U.col(k + 1).value();

    Eigen::Vector4<T> xdot_begin = f(x_begin, u_begin);
    Eigen::Vector4<T> xdot_end = f(x_end, u_end);
    Eigen::Vector4<T> xdot_c = T(-3) / (T(2) * h) * (x_begin - x_end) -
                               T(0.25) * (xdot_begin + xdot_end);

    Eigen::Vector4<T> x_c =
        T(0.5) * (x_begin + x_end) + h / T(8) * (xdot_begin - xdot_end);
    Eigen::Vector<T, 1> u_c = T(0.5) * (u_begin + u_end);

    Eigen::Vector4<T> expected_xdot_c = f(x_c, u_c);
    for (int row = 0; row < xdot_c.rows(); ++row) {
      INFO(std::format("  ẋ({}) @ k = {}", row, k));
      CHECK_THAT(xdot_c[row],
                 WithinAbs(expected_xdot_c[row], solution_tolerance<T>(1)));
    }
  }

  // Verify final state
  CHECK_THAT(X[N].value(0),
             WithinAbs(x_final[0],
                       solution_tolerance<T>(1, SolutionType::DEGENERATE)));
  CHECK_THAT(X[N].value(1), WithinAbs(x_final[1], solution_tolerance<T>(1)));
  CHECK_THAT(X[N].value(2), WithinAbs(x_final[2], solution_tolerance<T>(1)));
  CHECK_THAT(X[N].value(3), WithinAbs(x_final[3], solution_tolerance<T>(1)));

  // Log states for offline viewing
  std::ofstream states{"OCP - Cart-pole states.csv"};
  if (states.is_open()) {
    states << "Time (s),Cart position (m),Pole angle (rad),Cart velocity (m/s),"
              "Pole angular velocity (rad/s)\n";

    T time(0);
    for (int k = 0; k < N + 1; ++k) {
      states << std::format("{},{},{},{},{}\n", time, X[k].value(0),
                            X[k].value(1), X[k].value(2), X[k].value(3));

      time += problem.dt().value(0, k);
    }
  }

  // Log inputs for offline viewing
  std::ofstream inputs{"OCP - Cart-pole inputs.csv"};
  if (inputs.is_open()) {
    inputs << "Time (s),Cart force (N)\n";

    T time(0);
    for (int k = 0; k < N + 1; ++k) {
      inputs << std::format("{},{}\n", time, U.value(0, k));

      time += problem.dt().value(0, k);
    }
  }
}
