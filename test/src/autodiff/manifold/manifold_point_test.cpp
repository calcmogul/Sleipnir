// Copyright (c) Sleipnir contributors

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/line2.hpp>
#include <sleipnir/autodiff/line3.hpp>
#include <sleipnir/autodiff/manifold/manifold_point.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/pose2.hpp>
#include <sleipnir/autodiff/pose3.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/rotation2.hpp>
#include <sleipnir/autodiff/rotation3.hpp>
#include <sleipnir/autodiff/similarity2.hpp>
#include <sleipnir/autodiff/similarity3.hpp>
#include <sleipnir/autodiff/unit_vector.hpp>

#include "catch_matchers.hpp"
#include "catch_string_converters.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

TEMPLATE_TEST_CASE(
    "ManifoldPoint - Tangent displacement is zero at current value",
    "[Manifold]", SCALAR_TYPES) {
  using T = TestType;

  const Eigen::Vector2<T> t2{T(1), T(-2)};
  const Eigen::Vector3<T> t3{T(1), T(-2), T(3)};
  const Eigen::Quaternion<T> q{T(0.5), T(-0.5), T(0.5), T(0.5)};

  auto check = [](const slp::ManifoldPoint<T>& point, int size) {
    auto displacement = point.tangent_displacement();
    REQUIRE(displacement.rows() == size);
    for (auto& element : displacement) {
      CHECK_THAT(element.value(), WithinAbs(T(0), rounding_tolerance<T>(4)));
    }
  };

  check(slp::UnitVector<T>{t3}, 2);
  check(slp::Rotation2<T>{T(0.5)}, 1);
  check(slp::Rotation3<T>{q}, 3);
  check(slp::Pose2<T>{t2, T(0.5)}, 3);
  check(slp::Pose3<T>{t3, q}, 6);
  check(slp::Similarity2<T>{t2, T(0.5), T(2)}, 4);
  check(slp::Similarity3<T>{t3, q, T(2)}, 7);
  check(slp::Line2<T>{t2, Eigen::Vector2<T>{T(2), T(1)}}, 2);
  check(slp::Line3<T>{t3, Eigen::Vector3<T>{T(1), T(2), T(-2)}}, 4);
}

TEMPLATE_TEST_CASE(
    "ManifoldPoint - Tangent displacement is relative to value at call",
    "[Manifold]", SCALAR_TYPES) {
  using T = TestType;

  slp::RealVector<T> t(2);
  slp::Real<T> log_scale;
  t.set_value(Eigen::Vector2<T>{T(1), T(-2)});
  log_scale.set_value(T(0.5));

  auto displacement =
      slp::Similarity2<T>{t, slp::Rotation2<T>{T(0.5)}, log_scale}
          .tangent_displacement();
  t.set_value(Eigen::Vector2<T>{T(1.5), T(-3)});
  log_scale.set_value(T(0.75));

  CHECK(displacement[0].value() == T(0.5));
  CHECK(displacement[1].value() == T(-1));
  CHECK_THAT(displacement[2].value(),
             WithinAbs(T(0), rounding_tolerance<T>(4)));
  CHECK(displacement[3].value() == T(0.25));
}
