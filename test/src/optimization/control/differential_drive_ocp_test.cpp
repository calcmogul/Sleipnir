// Copyright (c) Sleipnir contributors

#include <chrono>
#include <format>
#include <fstream>

#include <Eigen/Core>
#include <catch2/catch_message.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/optimization/control/dynamics_type.hpp>
#include <sleipnir/optimization/control/ocp.hpp>
#include <sleipnir/optimization/control/timestep_method.hpp>
#include <sleipnir/optimization/control/transcription_method.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>
#include <sleipnir/util/detail/pool.hpp>
#include <sleipnir/util/detail/scope_exit.hpp>

#include "catch_matchers.hpp"
#include "catch_string_converters.hpp"
#include "differential_drive_util.hpp"
#include "rk4.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

TEMPLATE_TEST_CASE("OCP - Differential drive", "[OCP]", SCALAR_TYPES) {
  using T = TestType;

  slp::detail::scope_exit exit{
      [] { CHECK(slp::detail::global_pool_resource().blocks_in_use() == 0u); }};

  constexpr int N = 50;

  constexpr std::chrono::duration<T> min_timestep{T(0.05)};
  constexpr Eigen::Vector<T, 5> x_initial{{T(0), T(0), T(0), T(0), T(0)}};
  constexpr Eigen::Vector<T, 5> x_final{{T(1), T(1), T(0), T(0), T(0)}};
  constexpr Eigen::Vector2<T> u_min{{T(-12), T(-12)}};
  constexpr Eigen::Vector2<T> u_max{{T(12), T(12)}};

  slp::OCP<T> problem(
      5, 2, min_timestep, N, DifferentialDriveUtil<T>::dynamics_variable,
      slp::DynamicsType::EXPLICIT_ODE, slp::TimestepMethod::VARIABLE_SINGLE,
      slp::TranscriptionMethod::DIRECT_TRANSCRIPTION);

  // Seed the min time formulation with lerp between waypoints
  for (int i = 0; i < N + 1; ++i) {
    problem.X()[i][0].set_value(T(i) / T(N + 1));
    problem.X()[i][1].set_value(T(i) / T(N + 1));
  }

  problem.constrain_initial_state(x_initial);
  problem.constrain_final_state(x_final);

  problem.set_lower_input_bound(u_min);
  problem.set_upper_input_bound(u_max);

  problem.set_min_timestep(min_timestep);
  problem.set_max_timestep(std::chrono::duration<T>{T(3)});

  // Set up cost
  problem.minimize(problem.dt() * Eigen::Vector<T, N + 1>::Ones());

  CHECK(problem.cost_function_type() == slp::ExpressionType::LINEAR);
  CHECK(problem.equality_constraint_type() == slp::ExpressionType::NONLINEAR);
  CHECK(problem.inequality_constraint_type() == slp::ExpressionType::LINEAR);

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  auto X = problem.X();
  auto U = problem.U();

  // Verify initial state
  CHECK_THAT(X[0].value(0), WithinAbs(x_initial[0], solution_tolerance<T>(1)));
  CHECK_THAT(X[0].value(1), WithinAbs(x_initial[1], solution_tolerance<T>(1)));
  CHECK_THAT(X[0].value(2), WithinAbs(x_initial[2], solution_tolerance<T>(1)));
  CHECK_THAT(X[0].value(3), WithinAbs(x_initial[3], solution_tolerance<T>(1)));
  CHECK_THAT(X[0].value(4), WithinAbs(x_initial[4], solution_tolerance<T>(1)));

  // Verify solution
  for (int k = 0; k < N; ++k) {
    // Input constraints
    CHECK(U.value(0, k) >= -u_max[0]);
    CHECK(U.value(0, k) <= u_max[0]);
    CHECK(U.value(1, k) >= -u_max[1]);
    CHECK(U.value(1, k) <= u_max[1]);

    // Dynamics constraints
    Eigen::Vector<T, 5> expected_x_k1 = rk4<T>(
        &DifferentialDriveUtil<T>::dynamics_scalar, X[k].value(),
        U.col(k).value(), std::chrono::duration<T>{problem.dt().value(0, k)});
    Eigen::Vector<T, 5> actual_x_k1 = X[k + 1].value();
    for (int row = 0; row < actual_x_k1.rows(); ++row) {
      INFO(std::format("  x({}) @ k = {}", row, k));
      CHECK_THAT(actual_x_k1[row],
                 WithinAbs(expected_x_k1[row], solution_tolerance<T>(1)));
    }
  }

  // Verify final state
  CHECK_THAT(X[N].value(0), WithinAbs(x_final[0], solution_tolerance<T>(1)));
  CHECK_THAT(X[N].value(1), WithinAbs(x_final[1], solution_tolerance<T>(1)));
  CHECK_THAT(X[N].value(2), WithinAbs(x_final[2], solution_tolerance<T>(1)));
  CHECK_THAT(X[N].value(3), WithinAbs(x_final[3], solution_tolerance<T>(1)));
  CHECK_THAT(X[N].value(4), WithinAbs(x_final[4], solution_tolerance<T>(1)));

  // Log states for offline viewing
  std::ofstream states{"OCP - Differential drive states.csv"};
  if (states.is_open()) {
    states << "Time (s),X position (m),Y position (m),Heading (rad),Left "
              "velocity (m/s),Right velocity (m/s)\n";

    T time(0);
    for (int k = 0; k < N + 1; ++k) {
      states << std::format("{},{},{},{},{},{}\n", time,
                            problem.X()[k].value(0), problem.X()[k].value(1),
                            problem.X()[k].value(2), problem.X()[k].value(3),
                            problem.X()[k].value(4));

      time += problem.dt().value(0, k);
    }
  }

  // Log inputs for offline viewing
  std::ofstream inputs{"OCP - Differential drive inputs.csv"};
  if (inputs.is_open()) {
    inputs << "Time (s),Left voltage (V),Right voltage (V)\n";

    T time(0);
    for (int k = 0; k < N + 1; ++k) {
      if (k < N) {
        inputs << std::format("{},{},{}\n", time, problem.U().value(0, k),
                              problem.U().value(1, k));
      } else {
        inputs << std::format("{},{},{}\n", time, T(0), T(0));
      }

      time += problem.dt().value(0, k);
    }
  }
}
