// Copyright (c) Sleipnir contributors

#include <cmath>
#include <concepts>
#include <tuple>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/autodiff/line2.hpp>
#include <sleipnir/autodiff/pose2.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>

#include "catch_matchers.hpp"
#include "catch_string_converters.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

TEMPLATE_TEST_CASE("Line2 - Default value and set_value", "[Line2]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;
  auto line = problem.line2_decision_variable();

  // The x-axis
  CHECK(line.direction().value() == Eigen::Vector2<T>{T(1), T(0)});
  CHECK(line.closest_point_to_origin().value() == Eigen::Vector2<T>::Zero());

  // The line x = 1
  line.set_value(Eigen::Vector2<T>{T(1), T(2)}, Eigen::Vector2<T>{T(0), T(-3)});

  constexpr T tolerance(1e-6);
  CHECK_THAT(line.direction().value(),
             WithinAbs(Eigen::Vector2<T>{T(0), T(-1)}, tolerance));
  CHECK_THAT(line.closest_point_to_origin().value(),
             WithinAbs(Eigen::Vector2<T>{T(1), T(0)}, tolerance));
}

TEMPLATE_TEST_CASE("Line2 - Parameter", "[Line2]", SCALAR_TYPES) {
  using T = TestType;
  using enum slp::ExpressionType;
  using std::abs;

  slp::Problem<T> problem;
  auto line = problem.line2_decision_variable();
  auto target = problem.line2_parameter();

  CHECK(target.direction().value() == Eigen::Vector2<T>{T(1), T(0)});
  CHECK(target.closest_point_to_origin().value() == Eigen::Vector2<T>::Zero());
  CHECK(target.direction()[0].type() == PARAMETER);

  problem.subject_to(line == target);

  for (auto [point, direction] :
       {std::tuple{Eigen::Vector2<T>{T(1), T(-0.5)},
                   Eigen::Vector2<T>{T(0.6), T(0.8)}},
        std::tuple{Eigen::Vector2<T>{T(-2), T(3)},
                   Eigen::Vector2<T>{T(-1), T(0.1)}}}) {
    target.set_value(point, direction);

    CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

    CHECK_THAT(abs(line.direction().value().dot(direction.normalized())),
               WithinAbs(T(1), solution_tolerance<T>(1)));
    CHECK_THAT(line.closest_point_to_origin().value(),
               WithinAbs(target.closest_point_to_origin().value(),
                         solution_tolerance<T>(1)));
  }
}

TEMPLATE_TEST_CASE("Line2 - Operations", "[Line2]", SCALAR_TYPES) {
  using T = TestType;

  const Eigen::Vector2<T> point{T(1), T(2)};
  const Eigen::Vector2<T> direction{T(3), T(-1)};
  const Eigen::Vector2<T> d = direction.normalized();

  slp::Problem<T> problem;
  auto line = problem.line2_decision_variable();
  line.set_value(point, direction);

  constexpr T tolerance(1e-5);

  // The closest point is on the line and orthogonal to the direction
  Eigen::Vector2<T> closest = point - (point.dot(d)) * d;
  CHECK_THAT(line.direction().value(), WithinAbs(d, tolerance));
  CHECK_THAT(line.closest_point_to_origin().value(),
             WithinAbs(closest, tolerance));

  // A point's signed distance is its component along the normal, the
  // direction rotated by 90°
  const Eigen::Vector2<T> normal{-d.y(), d.x()};
  CHECK_THAT(
      line.signed_distance(Eigen::Vector2<T>{point + T(3) * d + T(2) * normal})
          .value(),
      WithinAbs(T(2), tolerance));
  CHECK_THAT(
      line.signed_distance(Eigen::Vector2<T>{point - T(0.5) * normal}).value(),
      WithinAbs(T(-0.5), tolerance));
  CHECK_THAT(line.distance(Eigen::Vector2<T>{point - T(0.5) * normal}).value(),
             WithinAbs(T(0.5), tolerance));

  // A transformed line has the transformed point and direction
  const T angle(0.7);
  const Eigen::Vector2<T> translation{T(-0.5), T(0.25)};
  const slp::Pose2 pose{translation, angle};
  const Eigen::Rotation2D<T> R{angle};
  const slp::Line2 expected{Eigen::Vector2<T>{R * point + translation},
                            Eigen::Vector2<T>{R * d}};

  auto transformed = pose * line;
  CHECK_THAT(transformed.direction().value(),
             WithinAbs(expected.direction().value(), tolerance));
  CHECK_THAT(transformed.closest_point_to_origin().value(),
             WithinAbs(expected.closest_point_to_origin().value(), tolerance));

  // A line constructed with the negated direction is the same line
  const slp::Line2 negated{point, Eigen::Vector2<T>{-direction}};
  CHECK_THAT(negated.direction().value(), WithinAbs(-d, tolerance));
  CHECK_THAT(negated.closest_point_to_origin().value(),
             WithinAbs(closest, tolerance));
}

TEMPLATE_TEST_CASE("Line2 - Equality constraint from the opposite direction",
                   "[Line2]", SCALAR_TYPES) {
  using T = TestType;

  // The target's direction is opposite the initial direction, the x-axis
  const Eigen::Vector2<T> point{T(1), T(2)};
  const Eigen::Vector2<T> direction{T(-1), T(0.2)};
  const slp::Line2 target{point, direction};

  slp::Problem<T> problem;
  auto line = problem.line2_decision_variable();
  problem.subject_to(line == target);

  CHECK(problem.equality_constraint_type() == slp::ExpressionType::NONLINEAR);
  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  using std::abs;
  CHECK_THAT(abs(line.direction().value().dot(direction.normalized())),
             WithinAbs(T(1), solution_tolerance<T>(1)));
  CHECK_THAT(line.closest_point_to_origin().value(),
             WithinAbs(target.closest_point_to_origin().value(),
                       solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Line2 - Fit to points", "[Line2]", SCALAR_TYPES) {
  using T = TestType;

  // Pairs of points at equal distances on either side of the line y = x/2 + 1,
  // so it minimizes their squared distances
  const Eigen::Vector2<T> point{T(0), T(1)};
  const Eigen::Vector2<T> d = Eigen::Vector2<T>{T(2), T(1)}.normalized();
  const Eigen::Vector2<T> normal{-d.y(), d.x()};
  const slp::Line2 expected{point, d};

  slp::Problem<T> problem;
  auto line = problem.line2_decision_variable();

  slp::Real J = T(0);
  for (int i = -2; i <= 2; ++i) {
    for (T offset : {T(-0.1), T(0.1)}) {
      auto r = line.signed_distance(
          Eigen::Vector2<T>{point + T(i) * d + offset * normal});
      J += r * r;
    }
  }
  problem.minimize(J);

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  using std::abs;
  CHECK_THAT(abs(line.direction().value().dot(d)),
             WithinAbs(T(1), solution_tolerance<T>(1)));
  CHECK_THAT(line.closest_point_to_origin().value(),
             WithinAbs(expected.closest_point_to_origin().value(),
                       solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Line2 - Deduction from Eigen", "[Line2]", SCALAR_TYPES) {
  using T = TestType;

  static_assert(std::same_as<decltype(slp::Line2{Eigen::Vector2<T>::Zero(),
                                                 Eigen::Vector2<T>::UnitX()}),
                             slp::Line2<T>>);
}
