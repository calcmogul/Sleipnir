// Copyright (c) Sleipnir contributors

#pragma once

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <gch/small_vector.hpp>

namespace slp {

template <typename Scalar>
class ManifoldBlock;

/// A manifold that a block of decision variables can be constrained to.
///
/// A manifold type holds no per-block state, so one instance can serve every
/// block of that type. Each block refers to its type and supplies the point's
/// matrix dimensions, ambient offset, and sizes (see ManifoldBlock).
///
/// A point x on a block is stored as block.ambient_size() decision variables,
/// and steps p are tangent vectors with block.tangent_size() entries. The
/// retraction R_x(p) maps a step back onto the manifold, and must satisfy
/// R_x(0) = x and have a Jacobian J = ∂R/∂p at p = 0 of full column rank.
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
  /// @param[in,out] x The block's decision variables.
  virtual void project(const ManifoldBlock<Scalar>& block,
                       Eigen::Ref<DenseVector> x) const = 0;

  /// Computes the retraction R_x(p).
  ///
  /// @param[in] block The block being retracted.
  /// @param[in] x The point on the manifold.
  /// @param[in] p The tangent vector.
  /// @param[out] result The retracted point.
  virtual void retract(const ManifoldBlock<Scalar>& block,
                       Eigen::Ref<const DenseVector> x,
                       Eigen::Ref<const DenseVector> p,
                       Eigen::Ref<DenseVector> result) const = 0;

  /// Appends the retraction's block.ambient_size() × block.tangent_size()
  /// Jacobian J = ∂R/∂p at p = 0.
  ///
  /// Every entry in the Jacobian's sparsity pattern is appended, even if it's
  /// zero, so the pattern doesn't depend on x.
  ///
  /// @param[in] block The block.
  /// @param[in] x The point on the manifold.
  /// @param[in] tangent_offset Index of the block's first tangent coordinate.
  /// @param[in,out] triplets The triplets to append to.
  virtual void append_jacobian(const ManifoldBlock<Scalar>& block,
                               Eigen::Ref<const DenseVector> x,
                               int tangent_offset,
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
  /// @param[in] tangent_offset Index of the block's first tangent coordinate.
  /// @param[in,out] triplets The triplets to append to.
  virtual void append_hessian_correction(const ManifoldBlock<Scalar>& block,
                                         Eigen::Ref<const DenseVector> x,
                                         Eigen::Ref<const DenseVector> v,
                                         int tangent_offset,
                                         Triplets& triplets) const = 0;

  /// Returns the number of complementarity conditions the boundary barrier
  /// function b(x) adds to the KKT conditions.
  ///
  /// The iterates must stay inside the boundary of a manifold whose boundary
  /// dimension is nonzero, which needs the interior-point method's barrier
  /// function.
  ///
  /// @param block The block.
  /// @return The boundary dimension.
  virtual int boundary_dimension(
      [[maybe_unused]] const ManifoldBlock<Scalar>& block) const {
    return 0;
  }

  /// Returns the boundary barrier function b(x).
  ///
  /// @param block The block.
  /// @param x The point on the manifold.
  /// @return The barrier function's value, or ∞ if x is outside the boundary.
  virtual Scalar barrier(
      [[maybe_unused]] const ManifoldBlock<Scalar>& block,
      [[maybe_unused]] Eigen::Ref<const DenseVector> x) const {
    return Scalar(0);
  }

  /// Computes the gradient of b(R_x(p)) with respect to p at p = 0.
  ///
  /// The barrier's Hessian with respect to p must be zero at p = 0.
  ///
  /// @param[in] block The block.
  /// @param[in] x The point on the manifold.
  /// @param[out] g The gradient in tangent coordinates, which is zero on
  ///     entry.
  virtual void barrier_gradient(
      [[maybe_unused]] const ManifoldBlock<Scalar>& block,
      [[maybe_unused]] Eigen::Ref<const DenseVector> x,
      [[maybe_unused]] Eigen::Ref<DenseVector> g) const {}
};

/// A contiguous block of decision variables constrained to a manifold.
///
/// The block represents a point on the manifold, which the user sees as a
/// rows × cols matrix (e.g., an n × 1 unit vector or an n × n SPD matrix). The
/// manifold type maps the matrix dimensions to the number of decision
/// variables, which need not be rows × cols (e.g., a symmetric matrix stores
/// only its lower triangle).
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class ManifoldBlock {
 public:
  /// Constructs a manifold block.
  ///
  /// @param type The manifold type, which must outlive the block.
  /// @param ambient_offset Index of the block's first decision variable.
  /// @param rows The number of rows in the point's matrix.
  /// @param cols The number of columns in the point's matrix.
  ManifoldBlock(const ManifoldBase<Scalar>& type, int ambient_offset, int rows,
                int cols)
      : m_type{&type},
        m_ambient_offset{ambient_offset},
        m_rows{rows},
        m_cols{cols},
        m_ambient_size{type.ambient_size(rows, cols)},
        m_tangent_size{type.tangent_size(rows, cols)} {}

  /// A temporary manifold type would dangle.
  ManifoldBlock(const ManifoldBase<Scalar>&& type, int ambient_offset, int rows,
                int cols) = delete;

  /// Returns the manifold type.
  ///
  /// @return The manifold type.
  const ManifoldBase<Scalar>& type() const { return *m_type; }

  /// Returns the index of the block's first decision variable.
  ///
  /// @return The index of the block's first decision variable.
  int ambient_offset() const { return m_ambient_offset; }

  /// Returns the number of rows in the point's matrix.
  ///
  /// @return The number of rows in the point's matrix.
  int rows() const { return m_rows; }

  /// Returns the number of columns in the point's matrix.
  ///
  /// @return The number of columns in the point's matrix.
  int cols() const { return m_cols; }

  /// Returns the number of decision variables in the block (the ambient
  /// dimension).
  ///
  /// @return The number of decision variables in the block.
  int ambient_size() const { return m_ambient_size; }

  /// Returns the dimension of the block's tangent space.
  ///
  /// @return The dimension of the block's tangent space.
  int tangent_size() const { return m_tangent_size; }

 private:
  const ManifoldBase<Scalar>* m_type;
  int m_ambient_offset;
  int m_rows;
  int m_cols;
  int m_ambient_size;
  int m_tangent_size;
};

}  // namespace slp
