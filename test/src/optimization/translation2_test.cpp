// Copyright (c) Sleipnir contributors

#include <cmath>

#include <Eigen/Core>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/gradient.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/translation2.hpp>
#include <sleipnir/optimization/problem.hpp>

#include "catch_matchers.hpp"
#include "catch_string_converters.hpp"
#include "scalar_types.hpp"

TEMPLATE_TEST_CASE("Translation2 - norm() and squared_norm()", "[Translation2]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;
  auto p = problem.translation2_decision_variable();
  p.set_value(Eigen::Vector2<T>{T(3), T(-4)});

  constexpr T tolerance(1e-6);

  auto norm = p.norm();
  CHECK_THAT(norm.value(), WithinAbs(T(5), tolerance));
  // ∂/∂p ‖p‖ = p/‖p‖
  CHECK_THAT(slp::Gradient(norm, p.x()).value().coeff(0),
             WithinAbs(T(0.6), tolerance));
  CHECK_THAT(slp::Gradient(norm, p.y()).value().coeff(0),
             WithinAbs(T(-0.8), tolerance));

  auto squared_norm = p.squared_norm();
  CHECK(squared_norm.value() == T(25));
  // ∂/∂p ‖p‖² = 2p
  CHECK(slp::Gradient(squared_norm, p.x()).value().coeff(0) == T(6));
  CHECK(slp::Gradient(squared_norm, p.y()).value().coeff(0) == T(-8));
}

TEMPLATE_TEST_CASE("Translation2 - dot() and cross()", "[Translation2]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;
  auto a = problem.translation2_decision_variable();
  a.set_value(Eigen::Vector2<T>{T(2), T(1)});
  slp::Translation2<T> b{Eigen::Vector2<T>{T(-1), T(3)}};

  auto dot = a.dot(b);
  CHECK(dot.value() == T(1));
  // ∂/∂a (a ⋅ b) = b
  CHECK(slp::Gradient(dot, a.x()).value().coeff(0) == T(-1));
  CHECK(slp::Gradient(dot, a.y()).value().coeff(0) == T(3));

  auto cross = a.cross(b);
  CHECK(cross.value() == T(7));
  // ∂/∂a (a_x b_y − a_y b_x) = (b_y, −b_x)
  CHECK(slp::Gradient(cross, a.x()).value().coeff(0) == T(3));
  CHECK(slp::Gradient(cross, a.y()).value().coeff(0) == T(1));

  // b is counterclockwise from a, so swapping the operands flips the sign
  CHECK(b.cross(a).value() == T(-7));

  // Unit x cross unit y is +1
  slp::Translation2<T> x_hat{Eigen::Vector2<T>{T(1), T(0)}};
  slp::Translation2<T> y_hat{Eigen::Vector2<T>{T(0), T(1)}};
  CHECK(x_hat.cross(y_hat).value() == T(1));
}
