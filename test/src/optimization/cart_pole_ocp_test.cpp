// Copyright (c) Sleipnir contributors

#include <chrono>
#include <cmath>
#include <format>
#include <fstream>
#include <limits>
#include <numbers>
#include <string_view>

#include <Eigen/Core>
#include <Eigen/LU>
#include <catch2/catch_message.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/autodiff/jacobian.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/slice.hpp>
#include <sleipnir/optimization/ocp.hpp>
#include <sleipnir/optimization/ocp/dynamics_type.hpp>
#include <sleipnir/optimization/ocp/timestep_method.hpp>
#include <sleipnir/optimization/ocp/transcription_method.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>
#include <sleipnir/util/pool.hpp>
#include <sleipnir/util/scope_exit.hpp>

#include "cart_pole_util.hpp"
#include "catch_matchers.hpp"
#include "catch_string_converters.hpp"
#include "lerp.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

/// Returns the state after one step of the three-stage Radau IIA method.
///
/// @param f The dynamics dx/dt = f(x, u).
/// @param x The initial state.
/// @param u The input held constant over the step.
/// @param h The step duration.
template <typename T, typename F>
Eigen::Vector4<T> radau_iia_step(F&& f, const Eigen::Vector4<T>& x,
                                 const Eigen::Vector<T, 1>& u, T h) {
  using std::sqrt;

  const T s6 = sqrt(T(6));

  // Butcher tableau coefficients
  const Eigen::Matrix3<T> A{
      {(T(88) - T(7) * s6) / T(360), (T(296) - T(169) * s6) / T(1800),
       (T(-2) + T(3) * s6) / T(225)},
      {(T(296) + T(169) * s6) / T(1800), (T(88) + T(7) * s6) / T(360),
       (T(-2) - T(3) * s6) / T(225)},
      {(T(16) - s6) / T(36), (T(16) + s6) / T(36), T(1) / T(9)}};

  // Solve the stage equations Yᵢ = x + h Σⱼ aᵢⱼ f(Yⱼ) with Newton's method
  slp::RealVector<T> Y{12};
  Y.set_value(x.replicate(3, 1));

  slp::RealVector<T> r{12};
  for (int i = 0; i < 3; ++i) {
    slp::RealVector<T> r_i = Y[slp::range(4 * i, 4 * i + 4)] - x;
    for (int j = 0; j < 3; ++j) {
      r_i -= h * A(i, j) * f(Y[slp::range(4 * j, 4 * j + 4)], u);
    }
    r[slp::range(4 * i, 4 * i + 4)] = r_i;
  }

  slp::Jacobian J{r, Y};

  for (int iter = 0; iter < 50; ++iter) {
    Eigen::Vector<T, 12> r_value = r.value();
    if (r_value.template lpNorm<Eigen::Infinity>() <
        std::numeric_limits<T>::epsilon() * T(100)) {
      break;
    }

    Eigen::Matrix<T, 12, 12> J_value = J.value().toDense();
    Y.set_value(Y.value() - J_value.partialPivLu().solve(r_value));
  }

  return Y[slp::last(4)].value();
}

template <typename T>
void cart_pole_test(std::string_view test_name,
                    slp::TranscriptionMethod transcription_method) {
  slp::scope_exit exit{
      [] { CHECK(slp::global_pool_resource().blocks_in_use() == 0u); }};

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
                      transcription_method);

  // x = [q, q̇]ᵀ = [x, θ, ẋ, θ̇]ᵀ
  auto X = problem.X();

  // Initial guess
  for (int k = 0; k < N + 1; ++k) {
    X[0, k].set_value(lerp(x_initial[0], x_final[0], T(k) / T(N)));
    X[1, k].set_value(lerp(x_initial[1], x_final[1], T(k) / T(N)));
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
  CHECK_THAT(X.value(0, 0), WithinAbs(x_initial[0], solution_tolerance<T>(1)));
  CHECK_THAT(X.value(1, 0), WithinAbs(x_initial[1], solution_tolerance<T>(1)));
  CHECK_THAT(X.value(2, 0), WithinAbs(x_initial[2], solution_tolerance<T>(1)));
  CHECK_THAT(X.value(3, 0), WithinAbs(x_initial[3], solution_tolerance<T>(1)));

  // Verify solution
  for (int k = 0; k < N; ++k) {
    // Cart position constraints
    CHECK(X.value(0, k) >= -solution_tolerance<T>(1));
    CHECK(X.value(0, k) <= d_max + solution_tolerance<T>(1));

    // Input constraints
    CHECK(U.value(0, k) >= -u_max - solution_tolerance<T>(1));
    CHECK(U.value(0, k) <= u_max + solution_tolerance<T>(1));

    constexpr auto f = &CartPoleUtil<T>::dynamics_scalar;
    T h = problem.dt().value(0, k);

    if (transcription_method == slp::TranscriptionMethod::RADAU_COLLOCATION) {
      // Dynamics constraints
      //
      // Radau collocation's state at the end of a step equals one step of the
      // three-stage Radau IIA method with the step's input held constant.
      Eigen::Vector4<T> x_begin = X.col(k).value();
      Eigen::Vector4<T> x_end = X.col(k + 1).value();
      Eigen::Vector<T, 1> u = U.col(k).value();

      Eigen::Vector4<T> expected_x_end =
          radau_iia_step(CartPoleUtil<T>::dynamics_variable, x_begin, u, h);
      for (int row = 0; row < x_end.rows(); ++row) {
        INFO(std::format("  x({}) @ k = {}", row, k));
        CHECK_THAT(x_end[row],
                   WithinAbs(expected_x_end[row], solution_tolerance<T>(1)));
      }

      continue;
    }

    // Dynamics constraints
    //
    // Direct collocation constrains the system dynamics at the midpoint of a
    // cubic Hermite spline through each pair of adjacent states.
    Eigen::Vector4<T> x_begin = X.col(k).value();
    Eigen::Vector4<T> x_end = X.col(k + 1).value();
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
  CHECK_THAT(X.value(0, N),
             WithinAbs(x_final[0],
                       solution_tolerance<T>(1, SolutionType::DEGENERATE)));
  CHECK_THAT(X.value(1, N), WithinAbs(x_final[1], solution_tolerance<T>(1)));
  CHECK_THAT(X.value(2, N), WithinAbs(x_final[2], solution_tolerance<T>(1)));
  CHECK_THAT(X.value(3, N), WithinAbs(x_final[3], solution_tolerance<T>(1)));

  // Log states for offline viewing
  std::ofstream states{std::format("{} states.csv", test_name)};
  if (states.is_open()) {
    states << "Time (s),Cart position (m),Pole angle (rad),Cart velocity (m/s),"
              "Pole angular velocity (rad/s)\n";

    T time(0);
    for (int k = 0; k < N + 1; ++k) {
      states << std::format("{},{},{},{},{}\n", time, X.value(0, k),
                            X.value(1, k), X.value(2, k), X.value(3, k));

      time += problem.dt().value(0, k);
    }
  }

  // Log inputs for offline viewing
  std::ofstream inputs{std::format("{} inputs.csv", test_name)};
  if (inputs.is_open()) {
    inputs << "Time (s),Cart force (N)\n";

    T time(0);
    for (int k = 0; k < N + 1; ++k) {
      inputs << std::format("{},{}\n", time, U.value(0, k));

      time += problem.dt().value(0, k);
    }
  }
}

TEMPLATE_TEST_CASE("OCP - Cart-pole: direct collocation", "[OCP]",
                   SCALAR_TYPES) {
  cart_pole_test<TestType>("OCP - Cart-pole direct collocation",
                           slp::TranscriptionMethod::DIRECT_COLLOCATION);
}

TEMPLATE_TEST_CASE("OCP - Cart-pole: Radau collocation", "[OCP]",
                   SCALAR_TYPES) {
  cart_pole_test<TestType>("OCP - Cart-pole Radau collocation",
                           slp::TranscriptionMethod::RADAU_COLLOCATION);
}
