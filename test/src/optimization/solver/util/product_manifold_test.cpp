// Copyright (c) Sleipnir contributors

#include <cmath>
#include <utility>

#include <Eigen/Core>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/optimization/solver/util/product_manifold.hpp>
#include <sleipnir/optimization/solver/util/so2_manifold.hpp>
#include <sleipnir/optimization/solver/util/so3_manifold.hpp>
#include <sleipnir/optimization/solver/util/sphere_manifold.hpp>

#include "catch_matchers.hpp"
#include "scalar_types.hpp"

namespace {

// Euclidean, sphere S², Euclidean, SO(3), sphere S¹, SO(2)
template <typename T>
slp::ProductManifold<T> make_manifold() {
  slp::ProductManifold<T> manifold;
  manifold.append_euclidean(1);
  manifold.append(slp::sphere_manifold<T>, 3);
  manifold.append_euclidean(2);
  manifold.append(slp::so3_manifold<T>);
  manifold.append(slp::sphere_manifold<T>, 2);
  manifold.append(slp::so2_manifold<T>);
  return manifold;
}

template <typename T>
Eigen::VectorX<T> make_point() {
  Eigen::VectorX<T> x{{T(0.5), T(-0.3), T(0.8), T(0.2), T(1.5), T(-2), T(0.6),
                       T(-0.2), T(0.7), T(0.1), T(-0.9), T(-0.4), T(-0.6),
                       T(0.3)}};
  make_manifold<T>().project(x);
  return x;
}

}  // namespace

TEMPLATE_TEST_CASE("ProductManifold - Dimensions", "[Manifold]", SCALAR_TYPES) {
  using T = TestType;

  slp::ProductManifold<T> euclidean;
  euclidean.append_euclidean(5);
  CHECK(euclidean.is_euclidean());
  CHECK(euclidean.ambient_dimension() == 5);
  CHECK(euclidean.tangent_dimension() == 5);

  auto manifold = make_manifold<T>();
  CHECK_FALSE(manifold.is_euclidean());
  CHECK(manifold.ambient_dimension() == 14);

  // 14 − (3 − 2) − (4 − 3) − (2 − 1) − (2 − 1)
  CHECK(manifold.tangent_dimension() == 10);
}

TEMPLATE_TEST_CASE("ProductManifold - Projection", "[Manifold]", SCALAR_TYPES) {
  using T = TestType;

  auto manifold = make_manifold<T>();
  auto x = make_point<T>();

  CHECK(x[0] == T(0.5));
  CHECK_THAT(x.segment(1, 3).norm(), WithinAbs(T(1), T(1e-6)));
  CHECK(x[4] == T(1.5));
  CHECK(x[5] == T(-2));
  CHECK_THAT(x.segment(6, 4).norm(), WithinAbs(T(1), T(1e-6)));
  CHECK_THAT(x.segment(10, 2).norm(), WithinAbs(T(1), T(1e-6)));
  CHECK_THAT(x.segment(12, 2).norm(), WithinAbs(T(1), T(1e-6)));

  // Zero segments go to the default point
  Eigen::VectorX<T> zero = Eigen::VectorX<T>::Zero(14);
  manifold.project(zero);
  CHECK(zero[1] == T(1));
  CHECK(zero[6] == T(1));
  CHECK(zero[10] == T(1));
  CHECK(zero[12] == T(1));
  CHECK(zero.sum() == T(4));
}

TEMPLATE_TEST_CASE("ProductManifold - Retraction stays on manifold",
                   "[Manifold]", SCALAR_TYPES) {
  using T = TestType;

  auto manifold = make_manifold<T>();
  auto x = make_point<T>();

  Eigen::VectorX<T> p{
      {T(1), T(2), T(-3), T(0.5), T(-1), T(4), T(0.25), T(-2), T(3), T(0.7)}};

  Eigen::VectorX<T> result;
  manifold.retract(x, T(0.5), p, result);

  // Euclidean entries take the step
  CHECK(result[0] == x[0] + T(0.5) * p[0]);
  CHECK(result[4] == x[4] + T(0.5) * p[3]);
  CHECK(result[5] == x[5] + T(0.5) * p[4]);

  CHECK_THAT(result.segment(1, 3).norm(), WithinAbs(T(1), T(1e-6)));
  CHECK_THAT(result.segment(6, 4).norm(), WithinAbs(T(1), T(1e-6)));
  CHECK_THAT(result.segment(10, 2).norm(), WithinAbs(T(1), T(1e-6)));
  CHECK_THAT(result.segment(12, 2).norm(), WithinAbs(T(1), T(1e-6)));

  // Zero step leaves x unchanged
  manifold.retract(x, T(0), p, result);
  CHECK_THAT((result - x).template lpNorm<Eigen::Infinity>(),
             WithinAbs(T(0), T(1e-6)));
}

TEMPLATE_TEST_CASE("ProductManifold - Log inverts retraction", "[Manifold]",
                   SCALAR_TYPES) {
  using T = TestType;
  using std::atan;

  auto manifold = make_manifold<T>();
  auto x = make_point<T>();

  Eigen::VectorX<T> p{{T(1), T(0.2), T(-0.3), T(0.5), T(-1), T(0.4), T(0.25),
                       T(-0.2), T(0.3), T(0.7)}};

  Eigen::VectorX<T> y;
  manifold.retract(x, T(1), p, y);
  Eigen::VectorX<T> log_y = manifold.log(x, y);

  // The sphere's retraction moves through the angle atan(‖p‖) instead of ‖p‖,
  // so the log of a retracted point has the step's direction and length
  // atan(‖p‖)
  Eigen::VectorX<T> expected = p;
  for (const auto& [offset, size] : {std::pair{1, 2}, std::pair{8, 1}}) {
    const T norm = p.segment(offset, size).norm();
    expected.segment(offset, size) *= atan(norm) / norm;
  }

  CHECK_THAT((log_y - expected).template lpNorm<Eigen::Infinity>(),
             WithinAbs(T(0), T(1e-5)));

  // The log of a point is zero
  CHECK_THAT(manifold.log(x, x).template lpNorm<Eigen::Infinity>(),
             WithinAbs(T(0), T(1e-6)));
}
