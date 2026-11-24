// Copyright (c) Sleipnir contributors

#pragma once

#include <cmath>

#include <Eigen/Core>

#include "sleipnir/optimization/solver/util/manifold_base.hpp"
#include "sleipnir/optimization/solver/util/manifold_block.hpp"
#include "sleipnir/util/assert.hpp"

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
  using typename ManifoldBase<Scalar>::Triplets;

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
  /// @param[in] block The block being projected.
  /// @param[in,out] x The decision variables.
  void project(const ManifoldBlock<Scalar>& block,
               DenseVector& x) const override {
    auto z = x.segment(block.ambient_offset(), 2);
    Scalar norm = z.norm();
    if (norm > Scalar(0)) {
      z /= norm;
    } else {
      z = Eigen::Vector<Scalar, 2>{Scalar(1), Scalar(0)};
    }
  }

  void retract(const ManifoldBlock<Scalar>& block, const DenseVector& x,
               const DenseVector& p, DenseVector& result) const override {
    using std::cos;
    using std::sin;

    const auto z = x.segment(block.ambient_offset(), 2);

    // R_z(p) = z exp(ip)
    Scalar c = cos(p[block.tangent_offset()]);
    Scalar s = sin(p[block.tangent_offset()]);
    result.segment(block.ambient_offset(), 2) =
        Eigen::Vector<Scalar, 2>{c * z[0] - s * z[1], s * z[0] + c * z[1]}
            .normalized();
  }

  void append_jacobian(const ManifoldBlock<Scalar>& block, const DenseVector& x,
                       Triplets& triplets) const override {
    const auto z = x.segment(block.ambient_offset(), 2);

    // R_z(p) = z exp(ip) = z + izp + O(p²), so J = iz. With z = z₀ + iz₁,
    //
    //   iz = −z₁ + iz₀
    //
    //   J = [−z₁]
    //       [ z₀]
    triplets.emplace_back(block.ambient_offset(), block.tangent_offset(),
                          -z[1]);
    triplets.emplace_back(block.ambient_offset() + 1, block.tangent_offset(),
                          z[0]);
  }

  void append_hessian_correction(const ManifoldBlock<Scalar>& block,
                                 const DenseVector& x, const DenseVector& v,
                                 Triplets& triplets) const override {
    const auto z = x.segment(block.ambient_offset(), 2);
    const auto v_block = v.segment(block.ambient_offset(), 2);

    // exp(ip) = cos p + i sin p = 1 + ip − p²/2 + O(p³), so
    //
    //   R_z(p) = z + izp − zp²/2 + O(p³)
    //
    // The quadratic term of Rᵢ is −zᵢp²/2, so ∇ₚₚ²Rᵢ = −zᵢ and the 1 × 1
    // correction is
    //
    //   Σᵢ vᵢ ∇ₚₚ²Rᵢ = −Σᵢ vᵢzᵢ = −zᵀv
    triplets.emplace_back(block.tangent_offset(), block.tangent_offset(),
                          -z.dot(v_block));
  }
};

/// The SO(2) manifold type.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
inline constexpr SO2Manifold<Scalar> so2_manifold{};

}  // namespace slp
