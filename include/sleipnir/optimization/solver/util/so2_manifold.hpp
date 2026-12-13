// Copyright (c) Sleipnir contributors

#pragma once

#include <cmath>

#include <Eigen/Core>

#include "sleipnir/optimization/solver/util/manifold_base.hpp"
#include "sleipnir/optimization/solver/util/nonlinear_segment.hpp"
#include "sleipnir/util/assert.hpp"

// See docs/algorithms.md#Works_cited for citation definitions.

namespace slp {

/// Unit complex numbers (cos θ, sin θ), which represent SO(2), stored as 2 × 1
/// vectors.
///
/// The retraction is R_z(p) = z exp(ip), which rotates z by p radians.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class SO2Manifold final : public ManifoldBase<Scalar> {
 public:
  using typename ManifoldBase<Scalar>::DenseVector;
  using typename ManifoldBase<Scalar>::DenseMatrix;

  /// The number of rows in a point's matrix.
  static constexpr int ROWS = 2;

  /// The number of columns in a point's matrix.
  static constexpr int COLS = 1;

  int ambient_size([[maybe_unused]] int rows,
                   [[maybe_unused]] int cols) const override {
    slp_assert(rows == ROWS && cols == COLS);
    return ROWS;
  }

  int tangent_size(int, int) const override { return 1; }

  /// Normalizes z. If z is zero, it's set to the identity rotation.
  ///
  /// @param[in] segment The segment being projected.
  /// @param[in,out] x The decision variables.
  void project(const NonlinearSegment<Scalar>& segment,
               DenseVector& x) const override {
    auto z = x.segment(segment.ambient_offset(), 2);
    Scalar norm = z.norm();
    if (norm > Scalar(0)) {
      z /= norm;
    } else {
      z = Eigen::Vector<Scalar, 2>{Scalar(1), Scalar(0)};
    }
  }

  void retract(const NonlinearSegment<Scalar>& segment, const DenseVector& x,
               const DenseVector& p, DenseVector& result) const override {
    using std::cos;
    using std::sin;

    const auto z = x.segment(segment.ambient_offset(), 2);

    // R_z(p) = z exp(ip)
    //
    // See equations (25) and (114) of [6].
    Scalar c = cos(p[segment.tangent_offset()]);
    Scalar s = sin(p[segment.tangent_offset()]);
    result.segment(segment.ambient_offset(), 2) =
        Eigen::Vector<Scalar, 2>{c * z[0] - s * z[1], s * z[0] + c * z[1]}
            .normalized();
  }

  void log(const NonlinearSegment<Scalar>& segment, const DenseVector& x,
           const DenseVector& y, DenseVector& result) const override {
    using std::atan2;

    // R_z(p) = z exp(ip) = y gives exp(ip) = z⁻¹y = z̄y, so p is z̄y's angle
    const auto z = x.segment(segment.ambient_offset(), 2);
    const auto w = y.segment(segment.ambient_offset(), 2);
    result[segment.tangent_offset()] =
        atan2(z[0] * w[1] - z[1] * w[0], z[0] * w[0] + z[1] * w[1]);
  }
};

/// The SO(2) manifold type.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
inline constexpr SO2Manifold<Scalar> so2_manifold{};

}  // namespace slp
