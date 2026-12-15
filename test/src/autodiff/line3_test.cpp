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
#include <sleipnir/autodiff/jacobian.hpp>
#include <sleipnir/autodiff/line3.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/pose3.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>

#include "catch_matchers.hpp"
#include "catch_string_converters.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

TEMPLATE_TEST_CASE("Line3 - Default value and set_value", "[Line3]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;
  auto line = problem.line3_decision_variable();

  // The z-axis
  CHECK(line.direction().value() == Eigen::Vector3<T>{T(0), T(0), T(1)});
  CHECK(line.closest_point_to_origin().value() == Eigen::Vector3<T>::Zero());

  // The line x = 1, z = 0
  line.set_value(Eigen::Vector3<T>{T(1), T(-3), T(0)},
                 Eigen::Vector3<T>{T(0), T(2), T(0)});

  constexpr T tolerance(1e-6);
  CHECK_THAT(line.direction().value(),
             WithinAbs(Eigen::Vector3<T>{T(0), T(1), T(0)}, tolerance));
  CHECK_THAT(line.closest_point_to_origin().value(),
             WithinAbs(Eigen::Vector3<T>{T(1), T(0), T(0)}, tolerance));
}

TEMPLATE_TEST_CASE("Line3 - Parameter", "[Line3]", SCALAR_TYPES) {
  using T = TestType;
  using enum slp::ExpressionType;
  using std::abs;

  slp::Problem<T> problem;
  auto line = problem.line3_decision_variable();
  auto target = problem.line3_parameter();

  CHECK(target.direction().value() == Eigen::Vector3<T>{T(0), T(0), T(1)});
  CHECK(target.closest_point_to_origin().value() == Eigen::Vector3<T>::Zero());
  CHECK(target.direction()[0].type() == PARAMETER);

  problem.subject_to(line == target);

  for (auto [point, direction] :
       {std::tuple{Eigen::Vector3<T>{T(1), T(-0.5), T(2)},
                   Eigen::Vector3<T>{T(0.6), T(0.8), T(0.5)}},
        std::tuple{Eigen::Vector3<T>{T(-2), T(3), T(0.5)},
                   Eigen::Vector3<T>{T(-1), T(0.1), T(-0.3)}}}) {
    target.set_value(point, direction);

    CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

    CHECK_THAT(abs(line.direction().value().dot(direction.normalized())),
               WithinAbs(T(1), solution_tolerance<T>(1)));
    CHECK_THAT(line.closest_point_to_origin().value(),
               WithinAbs(target.closest_point_to_origin().value(),
                         solution_tolerance<T>(1)));
  }
}

TEMPLATE_TEST_CASE("Line3 - Operations", "[Line3]", SCALAR_TYPES) {
  using T = TestType;

  const Eigen::Vector3<T> point{T(1), T(2), T(-0.5)};
  const Eigen::Vector3<T> direction{T(3), T(-1), T(2)};
  const Eigen::Vector3<T> d = direction.normalized();

  slp::Problem<T> problem;
  auto line = problem.line3_decision_variable();
  line.set_value(point, direction);

  constexpr T tolerance(1e-5);

  // The closest point is on the line and orthogonal to the direction, and the
  // moment is p × d for any point p on the line
  Eigen::Vector3<T> closest = point - (point.dot(d)) * d;
  CHECK_THAT(line.direction().value(), WithinAbs(d, tolerance));
  CHECK_THAT(line.closest_point_to_origin().value(),
             WithinAbs(closest, tolerance));
  CHECK_THAT(line.moment().value(),
             WithinAbs(Eigen::Vector3<T>{point.cross(d)}, tolerance));

  // A point's distance is the norm of its offset orthogonal to the direction
  const Eigen::Vector3<T> normal = d.unitOrthogonal();
  CHECK_THAT(line.distance(Eigen::Vector3<T>{point + T(3) * d + T(2) * normal})
                 .value(),
             WithinAbs(T(2), tolerance));
  CHECK_THAT(line.distance(Eigen::Vector3<T>{point - T(0.5) * normal}).value(),
             WithinAbs(T(0.5), tolerance));

  // A transformed line has the transformed point and direction
  const Eigen::Quaternion<T> q{Eigen::AngleAxis<T>{
      T(0.7), Eigen::Vector3<T>{T(1), T(2), T(-1)}.normalized()}};
  const Eigen::Vector3<T> translation{T(-0.5), T(0.25), T(1.5)};
  const slp::Pose3 pose{translation, q};
  const slp::Line3 expected{Eigen::Vector3<T>{q * point + translation},
                            Eigen::Vector3<T>{q * d}};

  auto transformed = pose * line;
  CHECK_THAT(transformed.direction().value(),
             WithinAbs(expected.direction().value(), tolerance));
  CHECK_THAT(transformed.closest_point_to_origin().value(),
             WithinAbs(expected.closest_point_to_origin().value(), tolerance));

  // A line constructed with the negated direction is the same line
  const slp::Line3 negated{point, Eigen::Vector3<T>{-direction}};
  CHECK_THAT(negated.direction().value(), WithinAbs(-d, tolerance));
  CHECK_THAT(negated.closest_point_to_origin().value(),
             WithinAbs(closest, tolerance));
}

TEMPLATE_TEST_CASE("Line3 - Equality constraint", "[Line3]", SCALAR_TYPES) {
  using T = TestType;

  const Eigen::Vector3<T> point{T(1), T(-0.5), T(2)};
  const Eigen::Vector3<T> direction{T(-1), T(0.5), T(-0.3)};
  const slp::Line3 target{point, direction};

  slp::Problem<T> problem;
  auto line = problem.line3_decision_variable();
  problem.subject_to(line == target);

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  using std::abs;
  CHECK_THAT(abs(line.direction().value().dot(direction.normalized())),
             WithinAbs(T(1), solution_tolerance<T>(1)));
  CHECK_THAT(line.closest_point_to_origin().value(),
             WithinAbs(target.closest_point_to_origin().value(),
                       solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Line3 - Fit to points", "[Line3]", SCALAR_TYPES) {
  using T = TestType;

  // Points at equal distances in four directions around a line, so it
  // minimizes their squared distances
  const Eigen::Vector3<T> point{T(1), T(0), T(-1)};
  const Eigen::Vector3<T> d = Eigen::Vector3<T>{T(1), T(2), T(2)}.normalized();
  const Eigen::Vector3<T> n1 = d.unitOrthogonal();
  const Eigen::Vector3<T> n2 = d.cross(n1);
  const slp::Line3 expected{point, d};

  slp::Problem<T> problem;
  auto line = problem.line3_decision_variable();

  slp::Real J = T(0);
  for (int i = -2; i <= 2; ++i) {
    for (const Eigen::Vector3<T>& offset :
         {Eigen::Vector3<T>{T(0.1) * n1}, Eigen::Vector3<T>{T(-0.1) * n1},
          Eigen::Vector3<T>{T(0.1) * n2}, Eigen::Vector3<T>{T(-0.1) * n2}}) {
      auto r = line.distance(Eigen::Vector3<T>{point + T(i) * d + offset});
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

TEMPLATE_TEST_CASE("Line3 - Deduction from Eigen", "[Line3]", SCALAR_TYPES) {
  using T = TestType;

  static_assert(std::same_as<decltype(slp::Line3{Eigen::Vector3<T>::Zero(),
                                                 Eigen::Vector3<T>::UnitZ()}),
                             slp::Line3<T>>);
}

TEMPLATE_TEST_CASE("Line3 - Tangent displacement ignores frame spin", "[Line3]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;
  auto pose = problem.pose3_parameter();
  pose.translation().set_value(Eigen::Vector3<T>{T(0.5), T(-1), T(2)});
  pose.rotation().set_value(Eigen::Quaternion<T>{Eigen::AngleAxis<T>{
      T(0.7), Eigen::Vector3<T>{T(2), T(-1), T(2)} / T(3)}});
  const auto line = pose * slp::Line3<T>{Eigen::Vector3<T>{T(1), T(-2), T(3)},
                                         Eigen::Vector3<T>{T(1), T(2), T(-2)}};

  // Rotating the pose spins the line's frame about its direction
  const auto wrt = pose.tangent_variables();
  const Eigen::MatrixX<T> J =
      slp::Jacobian<T>{line.tangent_displacement(), wrt}.value();
  const Eigen::MatrixX<T> J_d =
      slp::Jacobian<T>{slp::RealVector<T>{line.direction()}, wrt}.value();
  const Eigen::MatrixX<T> J_o =
      slp::Jacobian<T>{line.closest_point_to_origin(), wrt}.value();
  REQUIRE(J.rows() == 4);

  // The tangent coordinates are in an orthonormal basis of the plane orthogonal
  // to the direction d, so these products don't depend on the basis:
  //
  //   the direction's movement: ∂dᵀ∂d
  //   the closest point's movement in the plane: ∂oᵀ(I − ddᵀ)∂o
  const Eigen::Vector3<T> d = line.direction().value();
  const Eigen::MatrixX<T> J_o_plane = J_o - d * (d.transpose() * J_o);
  const Eigen::MatrixX<T> J_tilt = J.topRows(2);
  const Eigen::MatrixX<T> J_offset = J.bottomRows(2);

  CHECK_THAT(Eigen::MatrixX<T>{J_tilt.transpose() * J_tilt},
             WithinAbs(Eigen::MatrixX<T>{J_d.transpose() * J_d}, T(1e-5)));
  CHECK_THAT(
      Eigen::MatrixX<T>{J_offset.transpose() * J_offset},
      WithinAbs(Eigen::MatrixX<T>{J_o_plane.transpose() * J_o_plane}, T(1e-5)));
}
