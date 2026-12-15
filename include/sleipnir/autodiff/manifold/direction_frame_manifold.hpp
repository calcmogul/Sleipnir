// Copyright (c) Sleipnir contributors

#pragma once

#include <cmath>
#include <limits>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "sleipnir/autodiff/manifold/manifold.hpp"
#include "sleipnir/autodiff/manifold/so3_manifold.hpp"
#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/util/assert.hpp"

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
  using typename Manifold<Scalar>::DenseMatrix;

  /// Constructs the manifold, whose variables have an initial value of the
  /// identity, which is the direction e_z with the basis e_x and e_y.
  DirectionFrameManifold() : Manifold<Scalar>{DenseVector::Unit(4, 0), 2} {}

  DenseMatrix projection(Eigen::Ref<const DenseMatrix> M) const override {
    Scalar norm = M.norm();
    slp_assert(norm > Scalar(0));
    return M / norm;
  }

  DenseMatrix retraction(Eigen::Ref<const DenseMatrix> x, Scalar α,
                         Eigen::Ref<const DenseVector> p) const override {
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
    Eigen::Quaternion<Scalar> q = (quaternion(x.col(0)) * r).normalized();
    return Eigen::Vector<Scalar, 4>{q.w(), q.x(), q.y(), q.z()};
  }

  DenseVector log(Eigen::Ref<const DenseMatrix> x,
                  Eigen::Ref<const DenseMatrix> y) const override {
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
        quaternion(x.col(0)).conjugate() *
        (quaternion(y.col(0)) * Eigen::Vector3<Scalar>::UnitZ());

    // θ/n = atan2(n, v₂)/n = 1/v₂ (1 − n²/(3v₂²) + …), so the first two terms
    // are exact to machine precision when n⁴/(5v₂⁴) < ε
    Scalar n = v.template head<2>().norm();
    Scalar k;
    if (n < v[2] * sqrt(sqrt(std::numeric_limits<Scalar>::epsilon()))) {
      k = (Scalar(1) - n * n / (Scalar(3) * v[2] * v[2])) / v[2];
    } else {
      k = atan2(n, v[2]) / n;
    }
    return k * Eigen::Vector2<Scalar>{-v[1], v[0]};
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
