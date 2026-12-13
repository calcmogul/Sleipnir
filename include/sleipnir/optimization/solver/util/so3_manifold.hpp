// Copyright (c) Sleipnir contributors

#pragma once

#include <cmath>
#include <limits>

#include <Eigen/Core>

#include "sleipnir/optimization/solver/util/manifold_base.hpp"
#include "sleipnir/optimization/solver/util/nonlinear_segment.hpp"
#include "sleipnir/util/assert.hpp"

// See docs/algorithms.md#Works_cited for citation definitions.

namespace slp {

/// Unit quaternions (w, x, y, z), which represent SO(3), stored as 4 × 1
/// vectors.
///
/// The retraction is R_q(p) = q exp(p/2), which rotates q by the rotation
/// vector p in the body frame.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class SO3Manifold final : public ManifoldBase<Scalar> {
 public:
  using typename ManifoldBase<Scalar>::DenseVector;
  using typename ManifoldBase<Scalar>::DenseMatrix;

  /// The number of rows in a point's matrix.
  static constexpr int ROWS = 4;

  /// The number of columns in a point's matrix.
  static constexpr int COLS = 1;

  int ambient_size([[maybe_unused]] int rows,
                   [[maybe_unused]] int cols) const override {
    slp_assert(rows == ROWS && cols == COLS);
    return ROWS;
  }

  int tangent_size(int, int) const override { return 3; }

  /// Normalizes q. If q is zero, it's set to the identity rotation.
  ///
  /// @param[in] segment The segment being projected.
  /// @param[in,out] x The decision variables.
  void project(const NonlinearSegment<Scalar>& segment,
               DenseVector& x) const override {
    auto q = x.segment(segment.ambient_offset(), 4);
    Scalar norm = q.norm();
    if (norm > Scalar(0)) {
      q /= norm;
    } else {
      q = Eigen::Vector<Scalar, 4>{Scalar(1), Scalar(0), Scalar(0), Scalar(0)};
    }
  }

  void retract(const NonlinearSegment<Scalar>& segment, const DenseVector& x,
               const DenseVector& p, DenseVector& result) const override {
    using std::cos;
    using std::sin;
    using std::sqrt;

    // R_q(p) = q exp(p/2)
    //
    // exp(φ) = [cos‖φ‖, sin‖φ‖ φ/‖φ‖]
    //
    // See equations (25) and (132) of [6].
    Eigen::Vector<Scalar, 3> φ =
        p.segment(segment.tangent_offset(), 3) / Scalar(2);
    Scalar θ = φ.norm();

    // sin(θ)/θ = 1 − θ²/6 + θ⁴/120 − …, so the first two terms are exact to
    // machine precision when θ⁴/120 < ε
    Scalar sinc;
    if (θ < sqrt(sqrt(std::numeric_limits<Scalar>::epsilon()))) {
      sinc = Scalar(1) - θ * θ / Scalar(6);
    } else {
      sinc = sin(θ) / θ;
    }

    Eigen::Vector<Scalar, 4> r{cos(θ), sinc * φ[0], sinc * φ[1], sinc * φ[2]};
    // ‖qr‖ = ‖q‖‖r‖ = 1, so normalization only removes rounding error
    result.segment(segment.ambient_offset(), 4) =
        (left_product_matrix(x.segment(segment.ambient_offset(), 4)) * r)
            .normalized();
  }

  void log(const NonlinearSegment<Scalar>& segment, const DenseVector& x,
           const DenseVector& y, DenseVector& result) const override {
    using std::atan2;
    using std::sqrt;

    // R_q(p) = q exp(p/2) = y gives exp(p/2) = q⁻¹y = r, so p is r's rotation
    // vector. In the hemisphere r_w ≥ 0, with n = ‖r_u‖ and θ = atan2(n, r_w),
    //
    //   p = 2θ/n r_u
    //
    // which is the geodesic distance 2θ times the unit rotation axis.
    Eigen::Vector<Scalar, 4> q = x.segment(segment.ambient_offset(), 4);
    q.template tail<3>() = -q.template tail<3>();
    Eigen::Vector<Scalar, 4> r =
        left_product_matrix(q) * y.segment(segment.ambient_offset(), 4);
    if (r[0] < Scalar(0)) {
      r = -r;
    }

    // 2θ/n = 2 atan2(n, r_w)/n = 2/r_w (1 − n²/(3r_w²) + …), so the first two
    // terms are exact to machine precision when n⁴/(5r_w⁴) < ε
    Scalar n = r.template tail<3>().norm();
    Scalar k;
    if (n < r[0] * sqrt(sqrt(std::numeric_limits<Scalar>::epsilon()))) {
      k = Scalar(2) / r[0] * (Scalar(1) - n * n / (Scalar(3) * r[0] * r[0]));
    } else {
      k = Scalar(2) * atan2(n, r[0]) / n;
    }
    result.segment(segment.tangent_offset(), 3) = k * r.template tail<3>();
  }

 private:
  /// Returns the matrix L(q) such that qr = L(q)r for quaternions in
  /// (w, x, y, z) order.
  ///
  /// With q = (w, u) and r = (r_w, r_u), the Hamilton product is
  ///
  /// ```
  ///   qr = (wr_w − uᵀr_u, r_w u + wr_u + u × r_u)
  /// ```
  ///
  /// so with u = (x, y, z) and [u]ₓ the cross product matrix,
  ///
  /// ```
  ///   L(q) = [w     −uᵀ   ] = [w  −x  −y  −z]
  ///          [u  wI + [u]ₓ]   [x   w  −z   y]
  ///                           [y   z   w  −x]
  ///                           [z  −y   x   w]
  /// ```
  static Eigen::Matrix<Scalar, 4, 4> left_product_matrix(
      const Eigen::Vector<Scalar, 4>& q) {
    Scalar w = q[0];
    Scalar x = q[1];
    Scalar y = q[2];
    Scalar z = q[3];

    return Eigen::Matrix<Scalar, 4, 4>{
        {w, -x, -y, -z}, {x, w, -z, y}, {y, z, w, -x}, {z, -y, x, w}};
  }
};

/// The SO(3) manifold type.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
inline constexpr SO3Manifold<Scalar> so3_manifold{};

}  // namespace slp
