// Copyright (c) Sleipnir contributors

#include <chrono>
#include <cmath>
#include <print>

#include <Eigen/Core>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/optimization/control/dynamics_type.hpp>
#include <sleipnir/optimization/control/ocp.hpp>
#include <sleipnir/optimization/control/timestep_method.hpp>
#include <sleipnir/optimization/control/transcription_method.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>

#ifndef RUNNING_TESTS
int main() {
  using namespace std::chrono_literals;

  constexpr std::chrono::duration<double> T = 5s;
  constexpr std::chrono::duration<double> dt = 5ms;
  constexpr int N = T / dt;

  // Flywheel model:
  // States: [velocity]
  // Inputs: [voltage]
  Eigen::Matrix<double, 1, 1> A{-1.0};
  Eigen::Matrix<double, 1, 1> B{1.0};

  Eigen::Matrix<double, 1, 1> A_discrete{std::exp(A(0) * dt.count())};
  Eigen::Matrix<double, 1, 1> B_discrete{(1.0 - A_discrete(0)) * B(0)};

  auto f_discrete = [=](slp::RealVector<double> x, slp::RealVector<double> u) {
    return A_discrete * x + B_discrete * u;
  };

  constexpr double r = 10.0;

  slp::OCP<double> solver(1, 1, dt, N, f_discrete, slp::DynamicsType::DISCRETE,
                          slp::TimestepMethod::FIXED,
                          slp::TranscriptionMethod::DIRECT_TRANSCRIPTION);
  solver.constrain_initial_state(0.0);
  solver.set_upper_input_bound(12);
  solver.set_lower_input_bound(-12);

  // Set up cost
  slp::Real J = 0.0;
  for (auto& x : solver.X()) {
    J += pow(r - x[0], 2);
  }
  solver.minimize(J);

  if (solver.solve() != slp::ExitStatus::SUCCESS) {
    return 1;
  }

  // The first state
  std::println("x₀ = {}", solver.X()[0].value(0));

  // The first input
  std::println("u₀ = {}", solver.U().value(0, 0));
}
#endif
