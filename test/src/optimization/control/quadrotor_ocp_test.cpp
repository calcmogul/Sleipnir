// Copyright (c) Sleipnir contributors

#include <chrono>
#include <format>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <catch2/catch_message.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/autodiff/pose3.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/twist3.hpp>
#include <sleipnir/optimization/control/ocp.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>
#include <sleipnir/util/detail/pool.hpp>
#include <sleipnir/util/detail/scope_exit.hpp>

#include "catch_string_converters.hpp"
#include "quadrotor_util.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

TEMPLATE_TEST_CASE("OCP - Quadrotor", "[OCP]", SCALAR_TYPES) {
  using T = TestType;

  slp::detail::scope_exit exit{
      [] { CHECK(slp::detail::global_pool_resource().blocks_in_use() == 0u); }};

  constexpr int N = 80;
  constexpr std::chrono::duration<T> dt{T(0.025)};
  constexpr T u_max(3);  // N

  const slp::Twist3<T> at_rest{Eigen::Vector3<T>::Zero(),
                               Eigen::Vector3<T>::Zero()};

  // Recover from being nearly upside down and move to a new position and
  // heading
  const Eigen::Vector3<T> p_initial{T(0), T(0), T(0)};
  const Eigen::Quaternion<T> q_initial{
      Eigen::AngleAxis<T>{T(2.5), Eigen::Vector3<T>::UnitX()}};
  const Eigen::Vector3<T> p_final{T(1), T(1), T(1)};
  const Eigen::Quaternion<T> q_final{
      Eigen::AngleAxis<T>{T(1.5), Eigen::Vector3<T>::UnitZ()}};

  slp::OCP problem{[](slp::Problem<T>& problem) {
                     return typename QuadrotorUtil<T>::State{
                         problem.pose3_decision_variable(),
                         slp::Twist3{problem.real_decision_variable(3),
                                     problem.real_decision_variable(3)}};
                   },
                   4, dt, N, QuadrotorUtil<T>::dynamics};

  auto& X = problem.X();
  auto& U = problem.U();

  // Interpolate between the initial and final poses
  for (int k = 0; k < N + 1; ++k) {
    auto& pose = std::get<0>(X[k]);
    const T t = T(k) / T(N);
    pose.translation().set_value(p_initial + t * (p_final - p_initial));
    pose.rotation().set_value(q_initial.slerp(t, q_final));
  }
  for (auto& u : U) {
    u.set_value(Eigen::Vector4<T>::Constant(QuadrotorUtil<T>::hover_thrust));
  }

  const typename QuadrotorUtil<T>::State x_initial{
      slp::Pose3{p_initial, q_initial}, at_rest};
  const typename QuadrotorUtil<T>::State x_final{slp::Pose3{p_final, q_final},
                                                 at_rest};
  problem.constrain_initial_state(x_initial);
  problem.constrain_final_state(x_final);

  problem.set_lower_input_bound(T(0));
  problem.set_upper_input_bound(u_max);

  // Minimize thrust effort relative to hovering
  slp::Real J{T(0)};
  for (auto& u : U) {
    for (auto& thrust : u) {
      J += pow(thrust - QuadrotorUtil<T>::hover_thrust, T(2));
    }
  }
  problem.minimize(J);

  CHECK(problem.cost_function_type() == slp::ExpressionType::QUADRATIC);
  CHECK(problem.equality_constraint_type() == slp::ExpressionType::NONLINEAR);
  CHECK(problem.inequality_constraint_type() == slp::ExpressionType::LINEAR);

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // Verify initial and final states
  CHECK(QuadrotorUtil<T>::distance(X[0], x_initial) <=
        solution_tolerance<T>(1));
  CHECK(QuadrotorUtil<T>::distance(X[N], x_final) <= solution_tolerance<T>(1));

  // Verify solution
  for (int k = 0; k < N; ++k) {
    INFO(std::format("  k = {}", k));

    // Input constraints
    const Eigen::Vector4<T> u = U[k].value();
    for (int row = 0; row < u.rows(); ++row) {
      CHECK(u[row] >= T(0));
      CHECK(u[row] <= u_max);
    }

    // Dynamics constraints
    T error = QuadrotorUtil<T>::distance(
        X[k + 1], QuadrotorUtil<T>::simulate(X[k], u, dt.count()));
    CAPTURE(static_cast<double>(error));
    CHECK(error <= T(1e-4));
  }
}
