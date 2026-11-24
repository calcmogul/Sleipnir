// Copyright (c) Sleipnir contributors

#pragma once

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <gch/small_vector.hpp>

namespace slp {

template <typename Scalar>
class ManifoldBlock;

/// Base class for manifolds that a block of decision variables can be
/// constrained to.
///
/// A manifold type holds no per-block state, so one instance can serve every
/// block of that type. Each block refers to its type and supplies the point's
/// matrix dimensions, offsets, and sizes (see ManifoldBlock).
///
/// A point x on a block is stored as block.ambient_size() decision variables
/// starting at block.ambient_offset(), and steps p are tangent vectors with
/// block.tangent_size() entries starting at block.tangent_offset(). The
/// retraction Rₓ(p) maps a step back onto the manifold, and must satisfy
/// Rₓ(0) = x and have a Jacobian J = ∂R/∂p at p = 0 of full column rank.
///
/// Functions take the vectors of every block's coordinates and only read or
/// write the given block's.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class ManifoldBase {
 public:
  /// Type alias for dense vector.
  using DenseVector = Eigen::VectorX<Scalar>;
  /// Type alias for dense matrix.
  using DenseMatrix = Eigen::MatrixX<Scalar>;
  /// Type alias for a list of sparse matrix triplets.
  using Triplets = gch::small_vector<Eigen::Triplet<Scalar>>;

  virtual ~ManifoldBase() = default;

  /// Returns the number of decision variables that store a point whose matrix
  /// is rows × cols.
  ///
  /// @param rows The number of rows in the point's matrix.
  /// @param cols The number of columns in the point's matrix.
  /// @return The ambient dimension.
  virtual int ambient_size(int rows, int cols) const = 0;

  /// Returns the dimension of the tangent space at a point whose matrix is
  /// rows × cols.
  ///
  /// @param rows The number of rows in the point's matrix.
  /// @param cols The number of columns in the point's matrix.
  /// @return The dimension of the tangent space.
  virtual int tangent_size(int rows, int cols) const = 0;

  /// Projects x onto the manifold.
  ///
  /// @param[in] block The block being projected.
  /// @param[in,out] x The decision variables.
  virtual void project(const ManifoldBlock<Scalar>& block,
                       DenseVector& x) const = 0;

  /// Computes the retraction Rₓ(p).
  ///
  /// @param[in] block The block being retracted.
  /// @param[in] x The point on the manifold.
  /// @param[in] p The tangent vector.
  /// @param[out] result The retracted point.
  virtual void retract(const ManifoldBlock<Scalar>& block, const DenseVector& x,
                       const DenseVector& p, DenseVector& result) const = 0;

  /// Appends the retraction's block.ambient_size() × block.tangent_size()
  /// Jacobian J = ∂R/∂p at p = 0.
  ///
  /// Every entry in the Jacobian's sparsity pattern is appended, even if it's
  /// zero, so the pattern doesn't depend on x.
  ///
  /// @param[in] block The block.
  /// @param[in] x The point on the manifold.
  /// @param[in,out] triplets The triplets to append to.
  virtual void append_jacobian(const ManifoldBlock<Scalar>& block,
                               const DenseVector& x,
                               Triplets& triplets) const = 0;

  /// Appends the lower triangle of the Hessian correction Σᵢ vᵢ ∇ₚₚ²Rᵢ at
  /// p = 0, where v is the gradient of a function with respect to x.
  ///
  /// Triplets are appended in column-major order. Every entry in the
  /// correction's sparsity pattern is appended, even if it's zero, so the
  /// pattern doesn't depend on x or v.
  ///
  /// @param[in] block The block.
  /// @param[in] x The point on the manifold.
  /// @param[in] v The ambient gradient.
  /// @param[in,out] triplets The triplets to append to.
  virtual void append_hessian_correction(const ManifoldBlock<Scalar>& block,
                                         const DenseVector& x,
                                         const DenseVector& v,
                                         Triplets& triplets) const = 0;
};

}  // namespace slp
