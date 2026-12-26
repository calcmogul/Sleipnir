// Copyright (c) Sleipnir contributors

#include <cmath>
#include <tuple>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/pose2.hpp>
#include <sleipnir/autodiff/pose3.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/rotation3.hpp>
#include <sleipnir/autodiff/twist2.hpp>
#include <sleipnir/autodiff/twist3.hpp>
#include <sleipnir/optimization/control/rk4.hpp>

#include "catch_string_converters.hpp"
#include "scalar_types.hpp"

namespace {

// Returns the order of accuracy of rk4() over 1 s from x₀. The state is a tuple
// of the time and a rotation or pose. error(a, b) returns the distance between
// two rotations or poses.
template <typename T, typename X>
T order(auto f, const X& x_0, auto error) {
  using std::log2;

  auto integrate = [&](int steps) {
    std::tuple x{slp::Real{T(0)}, x_0};
    for (int k = 0; k < steps; ++k) {
      x = slp::rk4(f, x, T(0), T(1) / T(steps));
    }
    return std::get<1>(x);
  };

  const auto expected = integrate(100);
  return log2(error(integrate(5), expected) / error(integrate(10), expected));
}

}  // namespace

TEMPLATE_TEST_CASE("RK4 - Rotation3", "[RK4]", SCALAR_TYPES) {
  using T = TestType;

  // The rotation axis changes over time
  auto f = [](const std::tuple<slp::Real<T>, slp::Rotation3<T>>& x, T) {
    const auto& t = std::get<0>(x);
    return std::tuple{
        slp::Real{T(1)},
        slp::RealVector<T>{{T(4) * cos(T(3) * t)}, {T(4) * t}, {T(2)}}};
  };

  CHECK(order<T>(f, slp::Rotation3{Eigen::Quaternion<T>::Identity()},
                 [](const auto& a, const auto& b) {
                   return a.relative_to(b).to_vector().value().norm();
                 }) > T(3.5));
}

TEMPLATE_TEST_CASE("RK4 - Pose2", "[RK4]", SCALAR_TYPES) {
  using T = TestType;

  // The arc's curvature changes over time
  auto f = [](const std::tuple<slp::Real<T>, slp::Pose2<T>>& x, T) {
    const auto& t = std::get<0>(x);
    return std::tuple{
        slp::Real{T(1)},
        slp::Twist2<T>{slp::RealVector<T>{{T(4) * cos(T(3) * t)}, {T(4) * t}},
                       T(4) * sin(T(3) * t)}};
  };

  CHECK(order<T>(f, slp::Pose2{Eigen::Vector2<T>{T(1), T(2)}, T(0.5)},
                 [](const auto& a, const auto& b) {
                   return a.relative_to(b).translation().value().norm();
                 }) > T(3.5));
}

TEMPLATE_TEST_CASE("RK4 - Pose3", "[RK4]", SCALAR_TYPES) {
  using T = TestType;

  // The screw axis changes over time
  auto f = [](const std::tuple<slp::Real<T>, slp::Pose3<T>>& x, T) {
    const auto& t = std::get<0>(x);
    return std::tuple{
        slp::Real{T(1)},
        slp::Twist3<T>{
            slp::RealVector<T>{{T(4) * cos(T(3) * t)}, {T(4) * t}, {T(2)}},
            slp::RealVector<T>{{T(4) * t}, {T(2)}, {T(4) * sin(T(3) * t)}}}};
  };

  CHECK(order<T>(f,
                 slp::Pose3{Eigen::Vector3<T>{T(1), T(2), T(3)},
                            Eigen::Quaternion<T>::Identity()},
                 [](const auto& a, const auto& b) {
                   return a.relative_to(b).translation().value().norm();
                 }) > T(3.5));
}
