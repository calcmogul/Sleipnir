// Copyright (c) Sleipnir contributors

// Finds the minimum-time low-thrust transfer from Earth's orbit to Mars's
// orbit.
//
// Units are AU and TU = year/2π, so the Sun's gravitational parameter is 1. The
// thrust and mass flow rate are from Bryson and Ho's maximum-radius orbit
// transfer. Earth's orbit is a circle in the ecliptic, and Mars's orbit is its
// J2000 ellipse, inclined 1.85° to the ecliptic. The departure longitude is
// free, and the arrival point can be anywhere on Mars's orbit.

#include <cmath>
#include <numbers>
#include <print>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/slice.hpp>
#include <sleipnir/autodiff/unit_vector.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>

#ifndef RUNNING_TESTS
int main() {
  constexpr double deg = std::numbers::pi / 180.0;
  constexpr double days_per_TU = 365.25 / (2.0 * std::numbers::pi);

  // Thrust (AU/TU² at the initial mass) and mass flow rate (initial masses/TU)
  constexpr double T = 0.1405;
  constexpr double m_dot = 0.0749;

  // Mars's orbital elements
  constexpr double a_M = 1.52371034;
  constexpr double e_M = 0.09339410;
  constexpr double i_M = 1.84969142 * deg;
  constexpr double Ω_M = 49.55953891 * deg;
  constexpr double ϖ_M = 336.05637041 * deg;

  // Perifocal basis: p̂ toward perihelion, n̂ along the angular momentum
  Eigen::Matrix3d R = (Eigen::AngleAxisd{Ω_M, Eigen::Vector3d::UnitZ()} *
                       Eigen::AngleAxisd{i_M, Eigen::Vector3d::UnitX()} *
                       Eigen::AngleAxisd{ϖ_M - Ω_M, Eigen::Vector3d::UnitZ()})
                          .toRotationMatrix();
  Eigen::Vector3d p_hat = R.col(0);
  Eigen::Vector3d q_hat = R.col(1);
  Eigen::Vector3d n_hat = R.col(2);
  Eigen::Vector3d h_M = std::sqrt(a_M * (1 - e_M * e_M)) * n_hat;

  constexpr int N = 50;

  slp::Problem<double> problem;
  auto X = problem.real_decision_variable(6, N + 1);
  std::vector<slp::UnitVector<double>> U;
  for (int k = 0; k < N; ++k) {
    U.push_back(problem.unit_vector_decision_variable(3));
  }
  auto t_f = problem.real_decision_variable();
  auto λ_0 = problem.real_decision_variable();

  auto f = [&](const slp::RealVector<double>& x,
               const slp::RealVector<double>& u, const slp::Real<double>& t) {
    slp::RealVector<double> r = x[slp::first(3), 0];
    slp::RealVector<double> v = x[slp::range(3, 6), 0];
    auto r2 = r.squared_norm();
    slp::RealVector<double> a =
        -r / (r2 * slp::sqrt(r2)) + T / (1 - m_dot * t) * u;
    return slp::block<double>({{v}, {a}});
  };

  auto f_value = [&](const Eigen::Vector<double, 6>& x, double t) {
    Eigen::Vector3d r = x.head<3>();
    Eigen::Vector3d v = x.tail<3>();
    Eigen::Vector3d a =
        -r / std::pow(r.norm(), 3) + T / (1 - m_dot * t) * v.normalized();
    return Eigen::Vector<double, 6>{v[0], v[1], v[2], a[0], a[1], a[2]};
  };

  // Initial guess: depart at λ₀ = 0 and thrust along the velocity for 3.3 TU
  constexpr double t_f_guess = 3.3;
  t_f.set_value(t_f_guess);
  constexpr double h_guess = t_f_guess / N;
  Eigen::Vector<double, 6> x{1.0, 0.0, 0.0, 0.0, 1.0, 0.0};
  for (int k = 0; k < N; ++k) {
    X.col(k).set_value(x);
    U[k].set_value(x.tail<3>().normalized());
    double t = k * h_guess;
    auto k1 = f_value(x, t);
    auto k2 = f_value(x + h_guess / 2 * k1, t + h_guess / 2);
    auto k3 = f_value(x + h_guess / 2 * k2, t + h_guess / 2);
    auto k4 = f_value(x + h_guess * k3, t + h_guess);
    x += h_guess / 6 * (k1 + 2 * k2 + 2 * k3 + k4);
  }
  X.col(N).set_value(x);

  // Dynamics constraints - RK4 integration
  auto h = t_f / N;
  for (int k = 0; k < N; ++k) {
    slp::RealVector<double> x_k = X.col(k);
    auto t = k * h;
    auto k1 = f(x_k, U[k], t);
    auto k2 = f(x_k + h / 2 * k1, U[k], t + h / 2);
    auto k3 = f(x_k + h / 2 * k2, U[k], t + h / 2);
    auto k4 = f(x_k + h * k3, U[k], t + h);
    problem.subject_to(X.col(k + 1) ==
                       x_k + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4));
  }

  // Depart from Earth's orbit at longitude λ₀
  problem.subject_to(X[0, 0] == slp::cos(λ_0));
  problem.subject_to(X[1, 0] == slp::sin(λ_0));
  problem.subject_to(X[2, 0] == 0.0);
  problem.subject_to(X[3, 0] == -slp::sin(λ_0));
  problem.subject_to(X[4, 0] == slp::cos(λ_0));
  problem.subject_to(X[5, 0] == 0.0);

  // Arrive on Mars's orbit: same angular momentum and eccentricity vectors
  slp::RealVector<double> r_f = X[slp::first(3), N];
  slp::RealVector<double> v_f = X[slp::range(3, 6), N];
  problem.subject_to(slp::cross(r_f, v_f) == h_M);
  slp::RealVector<double> e_f = slp::cross(v_f, h_M) - r_f / r_f.norm();
  problem.subject_to(e_f.dot(p_hat) == e_M);
  problem.subject_to(e_f.dot(q_hat) == 0.0);

  problem.subject_to(t_f >= 0.0);
  problem.minimize(t_f);

  if (problem.solve({.diagnostics = true}) != slp::ExitStatus::SUCCESS) {
    return 1;
  }

  std::println("Transfer time = {:.1f} days", t_f.value() * days_per_TU);
  std::println("Departure longitude = {:.1f}°", λ_0.value() / deg);
  std::println("Arrival radius = {:.4f} AU",
               X.value().block<3, 1>(0, N).norm());
}
#endif
