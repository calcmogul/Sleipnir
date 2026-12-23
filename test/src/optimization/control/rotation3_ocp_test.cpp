// Copyright (c) Sleipnir contributors

#include <chrono>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <catch2/catch_message.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/rotation3.hpp>
#include <sleipnir/optimization/control/dynamics_type.hpp>
#include <sleipnir/optimization/control/ocp.hpp>
#include <sleipnir/optimization/control/timestep_method.hpp>
#include <sleipnir/optimization/control/transcription_method.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>
#include <sleipnir/util/detail/pool.hpp>
#include <sleipnir/util/detail/scope_exit.hpp>

#include "catch_matchers.hpp"
#include "catch_string_converters.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

TEMPLATE_TEST_CASE("OCP - Rotation3", "[OCP]", SCALAR_TYPES) {
  using T = TestType;

  slp::detail::scope_exit exit{
      [] { CHECK(slp::detail::global_pool_resource().blocks_in_use() == 0u); }};

  // Rotate from the identity to a target in N steps with the least angular
  // velocity effort, which is a constant angular velocity
  constexpr int N = 10;
  constexpr std::chrono::duration<T> dt{T(0.1)};
  const slp::Rotation3<T> initial{Eigen::Quaternion<T>::Identity()};
  const Eigen::Vector3<T> rvec{T(0.5), T(2), T(-1)};
  const slp::Rotation3<T> target{rvec};

  auto make_state = [](auto& problem) {
    return problem.rotation3_decision_variable();
  };

  auto check = [&](auto dynamics, slp::DynamicsType dynamics_type,
                   slp::TranscriptionMethod transcription_method) {
    INFO("dynamics type = " << static_cast<int>(dynamics_type)
                            << ", transcription method = "
                            << static_cast<int>(transcription_method));

    slp::OCP problem{make_state,
                     3,
                     dt,
                     N,
                     dynamics,
                     dynamics_type,
                     slp::TimestepMethod::FIXED,
                     transcription_method};
    problem.constrain_initial_state(initial);
    problem.constrain_final_state(target);

    slp::Real J{T(0)};
    problem.for_each_step(
        [&](const slp::Rotation3<T>&, const slp::RealVector<T>& u) {
          J += u.squared_norm();
        });
    problem.minimize(J);

    CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

    CHECK(problem.X().size() == N + 1);
    for (int k = 0; k < N; ++k) {
      CHECK_THAT(problem.U().col(k).value(),
                 WithinAbs(Eigen::MatrixX<T>{rvec / (T(N) * dt.count())},
                           solution_tolerance<T>(10)));
    }
  };

  auto ode = [](const slp::Rotation3<T>&, const slp::RealVector<T>& u) {
    return u;
  };
  auto discrete = [](const slp::Real<T>&, const slp::Rotation3<T>& x,
                     const slp::RealVector<T>& u, const slp::Real<T>& dt) {
    return x * slp::Rotation3<T>{u * dt};
  };

  using enum slp::DynamicsType;
  using enum slp::TranscriptionMethod;
  check(ode, EXPLICIT_ODE, DIRECT_TRANSCRIPTION);
  check(ode, EXPLICIT_ODE, SINGLE_SHOOTING);
  check(discrete, DISCRETE, DIRECT_TRANSCRIPTION);
  check(discrete, DISCRETE, SINGLE_SHOOTING);
}
