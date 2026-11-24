// Copyright (c) Sleipnir contributors

#include <concepts>

#include <Eigen/Core>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/gradient.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/translation3.hpp>
#include <sleipnir/optimization/problem.hpp>

#include "catch_matchers.hpp"
#include "catch_string_converters.hpp"
#include "scalar_types.hpp"

TEMPLATE_TEST_CASE("Translation3 - norm() and squared_norm()", "[Translation3]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;
  auto p = problem.translation3_decision_variable();
  p.set_value(Eigen::Vector3<T>{T(2), T(-3), T(6)});

  constexpr T tolerance(1e-6);

  auto norm = p.norm();
  CHECK_THAT(norm.value(), WithinAbs(T(7), tolerance));
  // ∂/∂p ‖p‖ = p/‖p‖
  CHECK_THAT(slp::Gradient(norm, p.x()).value().coeff(0),
             WithinAbs(T(2) / T(7), tolerance));
  CHECK_THAT(slp::Gradient(norm, p.y()).value().coeff(0),
             WithinAbs(T(-3) / T(7), tolerance));
  CHECK_THAT(slp::Gradient(norm, p.z()).value().coeff(0),
             WithinAbs(T(6) / T(7), tolerance));

  auto squared_norm = p.squared_norm();
  CHECK(squared_norm.value() == T(49));
  // ∂/∂p ‖p‖² = 2p
  CHECK(slp::Gradient(squared_norm, p.x()).value().coeff(0) == T(4));
  CHECK(slp::Gradient(squared_norm, p.y()).value().coeff(0) == T(-6));
  CHECK(slp::Gradient(squared_norm, p.z()).value().coeff(0) == T(12));
}

TEMPLATE_TEST_CASE("Translation3 - dot() and cross()", "[Translation3]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;
  auto a = problem.translation3_decision_variable();
  a.set_value(Eigen::Vector3<T>{T(2), T(1), T(-1)});
  slp::Translation3 b{Eigen::Vector3<T>{T(-1), T(3), T(2)}};

  auto dot = a.dot(b);
  CHECK(dot.value() == T(-1));
  // ∂/∂a (a ⋅ b) = b
  CHECK(slp::Gradient(dot, a.x()).value().coeff(0) == T(-1));
  CHECK(slp::Gradient(dot, a.y()).value().coeff(0) == T(3));
  CHECK(slp::Gradient(dot, a.z()).value().coeff(0) == T(2));

  auto cross = a.cross(b);
  CHECK(cross.value() == Eigen::Vector3<T>{T(5), T(-3), T(7)});
  // ∂/∂a (a × b)_x = ∂/∂a (a_y b_z − a_z b_y) = (0, b_z, −b_y)
  CHECK(slp::Gradient(cross.x(), a.x()).value().coeff(0) == T(0));
  CHECK(slp::Gradient(cross.x(), a.y()).value().coeff(0) == T(2));
  CHECK(slp::Gradient(cross.x(), a.z()).value().coeff(0) == T(-3));

  // Swapping the operands flips the sign
  CHECK(b.cross(a).value() == Eigen::Vector3<T>{T(-5), T(3), T(-7)});

  // Unit x cross unit y is unit z
  slp::Translation3 x_hat{Eigen::Vector3<T>{T(1), T(0), T(0)}};
  slp::Translation3 y_hat{Eigen::Vector3<T>{T(0), T(1), T(0)}};
  CHECK(x_hat.cross(y_hat).value() == Eigen::Vector3<T>{T(0), T(0), T(1)});
}

TEMPLATE_TEST_CASE("Translation3 - Deduction from Eigen", "[Translation3]",
                   SCALAR_TYPES) {
  using T = TestType;

  static_assert(std::same_as<decltype(slp::Translation3{Eigen::Vector3<T>{}}),
                             slp::Translation3<T>>);
  static_assert(
      std::same_as<decltype(slp::Translation3{Eigen::Vector4<T>{}.head(3)}),
                   slp::Translation3<T>>);
}

TEMPLATE_TEST_CASE("Translation3 - Deduction from components", "[Translation3]",
                   SCALAR_TYPES) {
  using T = TestType;

  static_assert(std::same_as<decltype(slp::Translation3{T(1), T(2), T(3)}),
                             slp::Translation3<T>>);

  slp::Real<T> x;
  static_assert(
      std::same_as<decltype(slp::Translation3{x, x, x}), slp::Translation3<T>>);
}
