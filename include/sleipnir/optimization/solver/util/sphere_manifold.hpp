// Copyright (c) Sleipnir contributors

#pragma once

#include <cmath>
#include <limits>

#include "sleipnir/optimization/solver/util/manifold_base.hpp"
#include "sleipnir/optimization/solver/util/nonlinear_segment.hpp"
#include "sleipnir/util/assert.hpp"

// See docs/algorithms.md#Works_cited for citation definitions.

namespace slp {

/// The unit sphere Sⁿ⁻¹ in ℝⁿ, with points stored as n × 1 vectors.
///
/// The retraction is Rₓ(p) = (x + Bp)/‖x + Bp‖, where B is an orthonormal basis
/// for the tangent space at x.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class SphereManifold final : public ManifoldBase<Scalar> {
 public:
  using typename ManifoldBase<Scalar>::DenseVector;
  using typename ManifoldBase<Scalar>::DenseMatrix;

  /// The number of columns in a point's matrix.
  static constexpr int COLS = 1;

  int ambient_size(int rows, [[maybe_unused]] int cols) const override {
    slp_assert(rows >= 2 && cols == COLS);
    return rows;
  }

  int tangent_size(int rows, [[maybe_unused]] int cols) const override {
    return rows - 1;
  }

  /// Normalizes x. If x is zero, it's set to e₁.
  ///
  /// @param[in] segment The segment being projected.
  /// @param[in,out] x The decision variables.
  void project(const NonlinearSegment<Scalar>& segment,
               DenseVector& x) const override {
    auto x_segment =
        x.segment(segment.ambient_offset(), segment.ambient_size());
    Scalar norm = x_segment.norm();
    if (norm > Scalar(0)) {
      x_segment /= norm;
    } else {
      x_segment.setZero();
      x_segment[0] = Scalar(1);
    }
  }

  void retract(const NonlinearSegment<Scalar>& segment, const DenseVector& x,
               const DenseVector& p, DenseVector& result) const override {
    DenseVector x_segment =
        x.segment(segment.ambient_offset(), segment.ambient_size());

    // Rₓ(p) = (x + Bp)/‖x + Bp‖
    //
    // See equation (7.9) of [3].
    result.segment(segment.ambient_offset(), segment.ambient_size()) =
        (x_segment +
         tangent_basis(x_segment) *
             p.segment(segment.tangent_offset(), segment.tangent_size()))
            .normalized();
  }

  void log(const NonlinearSegment<Scalar>& segment, const DenseVector& x,
           const DenseVector& y, DenseVector& result) const override {
    using std::atan2;
    using std::sqrt;

    // With c = xᵀy and n = ‖Bᵀy‖, unit y = cx + BBᵀy, so the geodesic from x to
    // y has length θ = atan2(n, c) and leaves x along BBᵀy/n. In the tangent
    // coordinates p of Rₓ(p),
    //
    //   p = θ/n Bᵀy
    DenseVector x_segment =
        x.segment(segment.ambient_offset(), segment.ambient_size());
    DenseVector y_segment =
        y.segment(segment.ambient_offset(), segment.ambient_size());
    Scalar c = x_segment.dot(y_segment);
    DenseVector Bᵀy = tangent_basis(x_segment).transpose() * y_segment;
    Scalar n = Bᵀy.norm();

    // θ/n = atan2(n, c)/n = 1/c (1 − n²/(3c²) + …), so the first two terms are
    // exact to machine precision when n⁴/(5c⁴) < ε
    Scalar k;
    if (n < c * sqrt(sqrt(std::numeric_limits<Scalar>::epsilon()))) {
      k = (Scalar(1) - n * n / (Scalar(3) * c * c)) / c;
    } else {
      k = atan2(n, c) / n;
    }
    result.segment(segment.tangent_offset(), segment.tangent_size()) = k * Bᵀy;
  }

  /// Returns an orthonormal basis B for the tangent space of the unit sphere at
  /// x.
  ///
  /// The tangent coordinates p of Rₓ(p) are coordinates in this basis.
  ///
  /// @param x The point on the unit sphere.
  /// @return The basis as the columns of a d × (d − 1) matrix.
  static DenseMatrix tangent_basis(const DenseVector& x) {
    using std::abs;

    // Let v = x + sign(x₀)e₀ and P = I − vvᵀ/(1 + |x₀|). Since ‖x‖ = 1,
    //
    //   ‖v‖² = ‖x‖² + 2sign(x₀)x₀ + 1 = 2(1 + |x₀|)
    //
    // so P = I − 2vvᵀ/‖v‖² is a Householder reflection, which is symmetric and
    // orthogonal. v₀ = x₀ + sign(x₀) = sign(x₀)(1 + |x₀|), so P's first column
    // is
    //
    //   Pe₀ = e₀ − v v₀/(1 + |x₀|) = e₀ − sign(x₀)v = −sign(x₀)x
    //
    // P's columns are orthonormal, so its other d − 1 columns are orthonormal
    // and orthogonal to x, and B = P[:, 1:d] is the basis.
    int d = x.rows();

    // v₀ = x₀ + sign(x₀) adds two numbers with the same sign, so it has no
    // cancellation
    Scalar sign = x[0] >= Scalar(0) ? Scalar(1) : Scalar(-1);
    DenseVector v = x;
    v[0] += sign;

    // B = P[:, 1:d] = I[:, 1:d] − v v[1:d]ᵀ/(1 + |x₀|)
    DenseMatrix B =
        -v * v.segment(1, d - 1).transpose() / (Scalar(1) + abs(x[0]));
    B.bottomRows(d - 1).diagonal().array() += Scalar(1);
    return B;
  }
};

/// The unit sphere manifold type.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
inline constexpr SphereManifold<Scalar> sphere_manifold{};

}  // namespace slp
