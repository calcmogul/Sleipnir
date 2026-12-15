// Copyright (c) Sleipnir contributors

#pragma once

#include <cmath>
#include <limits>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/autodiff/rotation3.hpp"
#include "sleipnir/optimization/manifold/manifold.hpp"
#include "sleipnir/optimization/manifold/so3_manifold.hpp"

namespace slp {

/// Directions in ℝ³, each with a basis for the plane orthogonal to it, stored
/// as 4 × 1 unit quaternions (w, x, y, z).
///
/// A quaternion's z-axis is the direction, and its x- and y-axes are the basis.
/// The retraction is R_q(p) = q exp((p₀, p₁, 0)/2), which tilts the direction
/// along a great circle by the angle ‖p‖ without spinning the basis about it,
/// so it's the exponential map of the direction. log() is its inverse for
/// directions, the logarithm map, and ignores the basis.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class DirectionFrameManifold final : public Manifold<Scalar> {
 public:
  using typename Manifold<Scalar>::DenseVector;

  /// The type of decision variables and parameters on this manifold.
  using Point = Rotation3<Scalar>;

  /// The number of rows in a point's matrix.
  static constexpr int ROWS = 4;

  /// The number of columns in a point's matrix.
  static constexpr int COLS = 1;

  int tangent_size([[maybe_unused]] int rows,
                   [[maybe_unused]] int cols) const override {
    return 2;
  }

  void retraction([[maybe_unused]] int rows, [[maybe_unused]] int cols,
                  Eigen::Ref<const DenseVector> x, Scalar α,
                  Eigen::Ref<const DenseVector> p,
                  Eigen::Ref<DenseVector> result) const override {
    using std::cos;
    using std::sin;
    using std::sqrt;

    // R_q(αp) = q exp(φ) with φ = α(p₀, p₁, 0)/2, where
    //
    //   exp(φ) = [cos‖φ‖, sin‖φ‖ φ/‖φ‖]
    Eigen::Vector<Scalar, 2> φ = α / Scalar(2) * p;
    Scalar θ = φ.norm();

    // sin(θ)/θ = 1 − θ²/6 + θ⁴/120 − …, so the first two terms are exact to
    // machine precision when θ⁴/120 < ε
    Scalar sinc;
    if (θ < sqrt(sqrt(std::numeric_limits<Scalar>::epsilon()))) {
      sinc = Scalar(1) - θ * θ / Scalar(6);
    } else {
      sinc = sin(θ) / θ;
    }

    // ‖qr‖ = ‖q‖‖r‖ = 1, so normalization only removes rounding error
    Eigen::Quaternion<Scalar> r{cos(θ), sinc * φ[0], sinc * φ[1], Scalar(0)};
    Eigen::Quaternion<Scalar> q = (quaternion(x) * r).normalized();
    result = Eigen::Vector<Scalar, 4>{q.w(), q.x(), q.y(), q.z()};
  }

  void log([[maybe_unused]] int rows, [[maybe_unused]] int cols,
           Eigen::Ref<const DenseVector> x, Eigen::Ref<const DenseVector> y,
           Eigen::Ref<DenseVector> result) const override {
    using std::atan2;
    using std::sqrt;

    // With v = y's direction in x's frame, n = ‖(v₀, v₁)‖, and
    // θ = atan2(n, v₂), the rotation by θ about (−v₁, v₀)/n takes e_z to v, so
    //
    //   p = θ/n (−v₁, v₀)
    //
    // y's rotation about its own z-axis doesn't change its direction, so it
    // doesn't affect p.
    Eigen::Vector3<Scalar> v =
        quaternion(x).conjugate() *
        (quaternion(y) * Eigen::Vector3<Scalar>::UnitZ());

    // θ/n = atan2(n, v₂)/n = 1/v₂ (1 − n²/(3v₂²) + …), so the first two terms
    // are exact to machine precision when n⁴/(5v₂⁴) < ε
    Scalar n = v.template head<2>().norm();
    Scalar k;
    if (n < v[2] * sqrt(sqrt(std::numeric_limits<Scalar>::epsilon()))) {
      k = (Scalar(1) - n * n / (Scalar(3) * v[2] * v[2])) / v[2];
    } else {
      k = atan2(n, v[2]) / n;
    }
    result = k * Eigen::Vector2<Scalar>{-v[1], v[0]};
  }

  RealMatrix<Scalar> retraction_taylor(
      const RealMatrix<Scalar>& q, const RealVector<Scalar>& p) const override {
    // R_q(p) = q exp((p₀, p₁, 0)/2), where
    //
    //   exp((p₀, p₁, 0)/2) = (1 − ‖p‖²/8, p₀/2, p₁/2, 0) + O(‖p‖³)
    //
    // in (w, x, y, z) order.
    return SO3Manifold<Scalar>::hamilton_product(
        q, Scalar(1) - p.squared_norm() / Scalar(8), p[0] / Scalar(2),
        p[1] / Scalar(2), Real<Scalar>{Scalar(0)});
  }

 private:
  /// Returns the quaternion stored in a point's entries.
  ///
  /// @param x The point's entries in (w, x, y, z) order.
  /// @return The quaternion.
  static Eigen::Quaternion<Scalar> quaternion(Eigen::Ref<const DenseVector> x) {
    return Eigen::Quaternion<Scalar>{x[0], x[1], x[2], x[3]};
  }
};

}  // namespace slp
