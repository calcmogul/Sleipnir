// Copyright (c) Sleipnir contributors

#include <cmath>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/optimization/manifold/direction_frame_manifold.hpp>
#include <sleipnir/optimization/solver/util/product_manifold.hpp>

#include "catch_matchers.hpp"
#include "retraction_taylor_order.hpp"
#include "scalar_types.hpp"

namespace {

/// Returns the direction of the frame stored in x.
///
/// @tparam T Scalar type.
/// @param x The frame's quaternion (w, x, y, z).
/// @return The frame's z-axis.
template <typename T>
Eigen::Vector3<T> direction(const Eigen::VectorX<T>& x) {
  return Eigen::Quaternion<T>{x[0], x[1], x[2], x[3]} *
         Eigen::Vector3<T>::UnitZ();
}

}  // namespace

TEMPLATE_TEST_CASE("Manifold - Direction frame retraction tilts the direction",
                   "[Manifold]", SCALAR_TYPES) {
  using T = TestType;
  using std::cos;
  using std::sin;

  // R_q(p) = q exp((p₀, p₁, 0)/2), so retracting the identity by θ about x
  // tilts e_z by θ toward −y
  constexpr slp::DirectionFrameManifold<T> direction_frame;
  slp::ProductManifold<T> manifold;
  manifold.append(direction_frame);
  Eigen::VectorX<T> q{{T(1), T(0), T(0), T(0)}};
  Eigen::VectorX<T> p{{T(1), T(0)}};

  Eigen::VectorX<T> result = manifold.retraction(q, T(0.5), p);

  CHECK_THAT(result.norm(), WithinAbs(T(1), T(1e-6)));
  CHECK_THAT(
      direction(result),
      WithinAbs(Eigen::Vector3<T>{T(0), -sin(T(0.5)), cos(T(0.5))}, T(1e-6)));
}

TEMPLATE_TEST_CASE("Manifold - Direction frame log inverts retraction",
                   "[Manifold]", SCALAR_TYPES) {
  using T = TestType;

  constexpr slp::DirectionFrameManifold<T> direction_frame;
  slp::ProductManifold<T> manifold;
  manifold.append(direction_frame);
  Eigen::VectorX<T> x =
      Eigen::Vector4<T>{T(0.7), T(0.2), T(-0.4), T(0.5)}.normalized();

  Eigen::VectorX<T> p{{T(0.3), T(-0.8)}};
  Eigen::VectorX<T> y = manifold.retraction(x, T(1), p);

  CHECK_THAT(manifold.log(x, y), WithinAbs(p, T(1e-5)));
  CHECK_THAT(manifold.log(x, x),
             WithinAbs(Eigen::VectorX<T>::Zero(2), T(1e-6)));
}

TEMPLATE_TEST_CASE("Manifold - Direction frame log ignores spin", "[Manifold]",
                   SCALAR_TYPES) {
  using T = TestType;

  // Spinning y about its own z-axis doesn't change its direction, so it
  // doesn't change logₓ(y)
  constexpr slp::DirectionFrameManifold<T> direction_frame;
  slp::ProductManifold<T> manifold;
  manifold.append(direction_frame);
  Eigen::VectorX<T> x =
      Eigen::Vector4<T>{T(0.7), T(0.2), T(-0.4), T(0.5)}.normalized();

  Eigen::VectorX<T> p{{T(0.3), T(-0.8)}};
  Eigen::VectorX<T> y = manifold.retraction(x, T(1), p);

  const Eigen::Quaternion<T> q_y{y[0], y[1], y[2], y[3]};
  const Eigen::Quaternion<T> spun =
      q_y * Eigen::Quaternion<T>{
                Eigen::AngleAxis<T>{T(1.2), Eigen::Vector3<T>::UnitZ()}};
  Eigen::VectorX<T> y_spun{{spun.w(), spun.x(), spun.y(), spun.z()}};

  CHECK_THAT(manifold.log(x, y_spun), WithinAbs(p, T(1e-5)));
}

TEMPLATE_TEST_CASE(
    "Manifold - Direction frame retraction Taylor polynomial matches "
    "retraction",
    "[Manifold]", SCALAR_TYPES) {
  using T = TestType;

  Eigen::MatrixX<T> q =
      Eigen::Vector4<T>{T(0.8), T(0.2), T(-0.4), T(0.4)}.normalized();

  CHECK(retraction_taylor_order(slp::DirectionFrameManifold<T>{}, q) > T(2.5));
}
