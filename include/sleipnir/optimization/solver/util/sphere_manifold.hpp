// Copyright (c) Sleipnir contributors

#pragma once

#include <cmath>

#include "sleipnir/optimization/solver/util/manifold_base.hpp"
#include "sleipnir/optimization/solver/util/manifold_block.hpp"
#include "sleipnir/util/assert.hpp"

namespace slp {

/// The unit sphere Sⁿ⁻¹ in ℝⁿ, with points stored as n × 1 vectors.
///
/// The retraction is Rₓ(p) = (x + Bp)/‖x + Bp‖, where B is an orthonormal
/// basis for the tangent space at x.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class SphereManifold final : public ManifoldBase<Scalar> {
 public:
  using typename ManifoldBase<Scalar>::DenseVector;
  using typename ManifoldBase<Scalar>::DenseMatrix;
  using typename ManifoldBase<Scalar>::Triplets;

  int ambient_size(int rows, [[maybe_unused]] int cols) const override {
    slp_assert(rows >= 2 && cols == 1);
    return rows;
  }

  int tangent_size(int rows, [[maybe_unused]] int cols) const override {
    return rows - 1;
  }

  /// Normalizes x. If x is zero, it's set to e₁.
  ///
  /// @param[in] block The block being projected.
  /// @param[in,out] x The decision variables.
  void project(const ManifoldBlock<Scalar>& block,
               DenseVector& x) const override {
    auto x_block = x.segment(block.ambient_offset(), block.ambient_size());
    Scalar norm = x_block.norm();
    if (norm > Scalar(0)) {
      x_block /= norm;
    } else {
      x_block.setZero();
      x_block[0] = Scalar(1);
    }
  }

  void retract(const ManifoldBlock<Scalar>& block, const DenseVector& x,
               const DenseVector& p, DenseVector& result) const override {
    DenseVector x_block =
        x.segment(block.ambient_offset(), block.ambient_size());

    // Rₓ(p) = (x + Bp)/‖x + Bp‖
    result.segment(block.ambient_offset(), block.ambient_size()) =
        (x_block + tangent_basis(x_block) *
                       p.segment(block.tangent_offset(), block.tangent_size()))
            .normalized();
  }

  void append_jacobian(const ManifoldBlock<Scalar>& block, const DenseVector& x,
                       Triplets& triplets) const override {
    // ‖x‖ = 1, Bᵀx = 0, and BᵀB = I, so
    //
    //   ‖x + Bp‖² = xᵀx + 2pᵀBᵀx + pᵀBᵀBp = 1 + ‖p‖²
    //
    // and Rₓ(p) = (x + Bp)/√(1 + ‖p‖²) = x + Bp + O(‖p‖²). Therefore, J = B.
    DenseMatrix B =
        tangent_basis(x.segment(block.ambient_offset(), block.ambient_size()));
    for (int col = 0; col < B.cols(); ++col) {
      for (int row = 0; row < B.rows(); ++row) {
        triplets.emplace_back(block.ambient_offset() + row,
                              block.tangent_offset() + col, B(row, col));
      }
    }
  }

  void append_hessian_correction(const ManifoldBlock<Scalar>& block,
                                 const DenseVector& x, const DenseVector& v,
                                 Triplets& triplets) const override {
    // ‖x + Bp‖ = √(1 + ‖p‖²) (see append_jacobian()), and
    // 1/√(1 + ‖p‖²) = 1 − ‖p‖²/2 + O(‖p‖⁴), so
    //
    //   Rₓ(p) = (x + Bp)(1 − ‖p‖²/2) + O(‖p‖³)
    //          = x + Bp − x‖p‖²/2 + O(‖p‖³)
    //
    // The quadratic term of Rᵢ is −xᵢpᵀp/2, so ∇ₚₚ²Rᵢ = −xᵢI and the
    // (d − 1) × (d − 1) correction is
    //
    //   Σᵢ vᵢ ∇ₚₚ²Rᵢ = −(xᵀv)I
    const Scalar value =
        -x.segment(block.ambient_offset(), block.ambient_size())
             .dot(v.segment(block.ambient_offset(), block.ambient_size()));
    for (int i = 0; i < block.tangent_size(); ++i) {
      triplets.emplace_back(block.tangent_offset() + i,
                            block.tangent_offset() + i, value);
    }
  }

 private:
  /// Returns an orthonormal basis B for the tangent space of the unit sphere
  /// at x.
  static DenseMatrix tangent_basis(const DenseVector& x) {
    using std::abs;

    // Let v = x + sign(x₀)e₀ and P = I − vvᵀ/(1 + |x₀|). Since ‖x‖ = 1,
    //
    //   ‖v‖² = ‖x‖² + 2sign(x₀)x₀ + 1 = 2(1 + |x₀|)
    //
    // so P = I − 2vvᵀ/‖v‖² is a Householder reflection, which is symmetric
    // and orthogonal. v₀ = x₀ + sign(x₀) = sign(x₀)(1 + |x₀|), so P's first
    // column is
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
