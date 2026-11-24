// Copyright (c) Sleipnir contributors

#include <cmath>
#include <concepts>
#include <numbers>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/pose2.hpp>
#include <sleipnir/autodiff/pose3.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/rotation2.hpp>
#include <sleipnir/autodiff/rotation3.hpp>
#include <sleipnir/autodiff/translation2.hpp>
#include <sleipnir/autodiff/unit_vector.hpp>
#include <sleipnir/optimization/problem.hpp>

#include "catch_matchers.hpp"
#include "scalar_types.hpp"

namespace {

template <typename L, typename R>
concept EqualityComparable = requires(L lhs, R rhs) { lhs == rhs; };

template <typename L, typename R>
concept LessEqualComparable = requires(L lhs, R rhs) { lhs <= rhs; };

using UV = slp::UnitVector<double>;
using VM = slp::RealMatrix<double>;

// A unit vector equals only another unit vector or a constant direction
static_assert(EqualityComparable<UV, UV>);
static_assert(EqualityComparable<UV, Eigen::Vector3d>);
static_assert(EqualityComparable<Eigen::Vector3d, UV>);
static_assert(!EqualityComparable<UV, VM>);
static_assert(!EqualityComparable<VM, UV>);
static_assert(!EqualityComparable<UV, slp::Real<double>>);
static_assert(!EqualityComparable<slp::Real<double>, UV>);

// Inequalities are componentwise bounds
static_assert(LessEqualComparable<UV, VM>);
static_assert(LessEqualComparable<VM, UV>);

}  // namespace

TEMPLATE_TEST_CASE("Manifold comparisons - UnitVector equality",
                   "[ManifoldComparison]", SCALAR_TYPES) {
  using T = TestType;
  using std::acos;
  using std::hypot;

  slp::Problem<T> problem;
  auto a = problem.unit_vector_decision_variable(3);
  auto b = problem.unit_vector_decision_variable(3);
  a.set_value(Eigen::Vector3<T>{T(0.6), T(0.8), T(0)});
  b.set_value(Eigen::Vector3<T>{T(0.6), T(0.8), T(0)});

  constexpr T tolerance(1e-5);

  // Unit vectors in ℝ³ have two degrees of freedom
  auto c = a == b;
  CHECK(c.constraints.size() == 2);
  for (auto& constraint : c.constraints) {
    CHECK_THAT(constraint.value(), WithinAbs(T(0), tolerance));
  }

  // The components are the logarithm map, so their norm is the angle
  b.set_value(Eigen::Vector3<T>{T(0), T(0.8), T(0.6)});
  T expected_angle = acos(T(0.64));
  for (auto&& constraints : {a == b, a == Eigen::Vector3<T>{T(0), T(4), T(3)},
                             Eigen::Vector3<T>{T(0), T(4), T(3)} == a}) {
    REQUIRE(constraints.constraints.size() == 2);
    T norm = hypot(slp::Real{constraints.constraints[0]}.value(),
                   slp::Real{constraints.constraints[1]}.value());
    CHECK_THAT(norm, WithinAbs(expected_angle, tolerance));
  }

  // The opposite vector isn't a solution
  b.set_value(Eigen::Vector3<T>{T(-0.6), T(-0.8), T(0.01)});
  auto opposite = a == b;
  T norm = hypot(slp::Real{opposite.constraints[0]}.value(),
                 slp::Real{opposite.constraints[1]}.value());
  CHECK(norm > T(3));
}

TEMPLATE_TEST_CASE("Manifold comparisons - UnitVector deduction from Eigen",
                   "[UnitVector]", SCALAR_TYPES) {
  using T = TestType;

  static_assert(std::same_as<decltype(slp::UnitVector{Eigen::Vector3<T>{}}),
                             slp::UnitVector<T>>);
}

TEMPLATE_TEST_CASE("Manifold comparisons - Rotation and pose equality",
                   "[ManifoldComparison]", SCALAR_TYPES) {
  using T = TestType;

  constexpr T tolerance(1e-5);

  // The constraint is the relative angle, even across ±π
  slp::Rotation2 z1{T(3)};
  slp::Rotation2 z2{T(-3)};
  auto c2 = z1 == z2;
  REQUIRE(c2.constraints.size() == 1);
  CHECK_THAT(c2.constraints[0].value(),
             WithinAbs(T(6) - T(2 * std::numbers::pi), tolerance));

  // The constraint is the relative rotation vector, and q and −q are equal
  const Eigen::Quaternion<T> q{
      Eigen::AngleAxis<T>{T(0.5), Eigen::Vector3<T>::UnitZ()}};
  slp::Rotation3 q1{q};
  slp::Rotation3 q2{Eigen::Quaternion<T>{-q.coeffs()}};
  slp::Rotation3 q3{Eigen::Quaternion<T>::Identity()};
  auto c3 = q1 == q2;
  REQUIRE(c3.constraints.size() == 3);
  for (auto& constraint : c3.constraints) {
    CHECK_THAT(constraint.value(), WithinAbs(T(0), tolerance));
  }
  auto c3_angle = q1 == q3;
  CHECK_THAT(c3_angle.constraints[2].value(), WithinAbs(T(0.5), tolerance));

  slp::Pose2 pose2{Eigen::Vector2<T>{T(1), T(2)}, T(0.5)};
  CHECK((pose2 == pose2).constraints.size() == 3);
  slp::Pose3 pose3{Eigen::Vector3<T>{T(1), T(2), T(3)}, q};
  CHECK((pose3 == pose3).constraints.size() == 6);
}

TEMPLATE_TEST_CASE("Manifold comparisons - relative_to() and distances",
                   "[ManifoldComparison]", SCALAR_TYPES) {
  using T = TestType;

  constexpr T tolerance(1e-5);

  // The relative angle wraps only when the rotations are opposite
  slp::Rotation2 z1{T(3)};
  slp::Rotation2 z2{T(-3)};
  CHECK_THAT(z1.relative_to(z2).value(),
             WithinAbs(T(6) - T(2 * std::numbers::pi), tolerance));

  // other * this.relative_to(other) = this
  const Eigen::Quaternion<T> qa{Eigen::AngleAxis<T>{
      T(0.5), Eigen::Vector3<T>{T(1), T(2), T(0)}.normalized()}};
  const Eigen::Quaternion<T> qb{Eigen::AngleAxis<T>{
      T(-1.2), Eigen::Vector3<T>{T(0), T(-1), T(3)}.normalized()}};
  slp::Rotation3 q1{qa};
  slp::Rotation3 q2{qb};
  CHECK_THAT((q2 * q1.relative_to(q2)).value().coeffs(),
             WithinAbs(qa.coeffs(), tolerance));
  CHECK_THAT(q1.relative_to(slp::Rotation3{Eigen::Quaternion<T>::Identity()})
                 .value()
                 .coeffs(),
             WithinAbs(qa.coeffs(), tolerance));

  slp::Pose2 pose2a{Eigen::Vector2<T>{T(1), T(2)}, T(0.5)};
  slp::Pose2 pose2b{Eigen::Vector2<T>{T(-3), T(1)}, T(2.5)};
  CHECK_THAT((pose2b * pose2a.relative_to(pose2b)).to_matrix().value(),
             WithinAbs(pose2a.to_matrix().value(), tolerance));

  slp::Pose3 pose3a{Eigen::Vector3<T>{T(1), T(2), T(3)}, qa};
  slp::Pose3 pose3b{Eigen::Vector3<T>{T(-3), T(1), T(0.5)}, qb};
  CHECK_THAT((pose3b * pose3a.relative_to(pose3b)).to_matrix().value(),
             WithinAbs(pose3a.to_matrix().value(), tolerance));

  slp::Translation2 t{T(3), T(4)};
  slp::Translation2 origin{T(0), T(0)};
  CHECK_THAT(t.distance(origin).value(), WithinAbs(T(5), tolerance));
  CHECK_THAT(t.squared_distance(origin).value(), WithinAbs(T(25), tolerance));
}
