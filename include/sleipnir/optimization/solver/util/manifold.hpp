// Copyright (c) Sleipnir contributors

#pragma once

#include <span>

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <gch/small_vector.hpp>

#include "sleipnir/optimization/solver/util/manifold_base.hpp"
#include "sleipnir/util/assert.hpp"

// See docs/algorithms.md#Manifold_optimization for a derivation of the
// retractions and Hessian corrections used here.

namespace slp {

/// The manifold the decision variables lie on.
///
/// Decision variables outside every block are Euclidean, so the manifold is a
/// product of the blocks' manifolds and a Euclidean space.
///
/// A point x on the manifold is stored as an ambient vector of
/// ambient_dimension() entries. Steps p are tangent vectors with
/// tangent_dimension() entries, and the retraction R_x(p) maps them back onto
/// the manifold. Each tangent coordinate of a Euclidean decision variable is
/// that decision variable, so R_x(p) = x + p in a Euclidean space.
///
/// Optimizing f(x) on the manifold optimizes f(R_x(p)) over p near p = 0. With
/// J = ∂R/∂p the retraction's Jacobian, the chain rule gives
///
/// ```
///   ∂f(R(p))/∂pⱼ = Σᵢ (∂f/∂xᵢ)(∂Rᵢ/∂pⱼ)
///   ∂²f(R(p))/∂pⱼ∂pₖ = Σᵢ Σₗ (∂²f/∂xᵢ∂xₗ)(∂Rᵢ/∂pⱼ)(∂Rₗ/∂pₖ)
///                     + Σᵢ (∂f/∂xᵢ)(∂²Rᵢ/∂pⱼ∂pₖ)
/// ```
///
/// so at p = 0,
///
/// ```
///   ∇ₚf = Jᵀ∇ₓf
///   ∇ₚₚ²f = Jᵀ∇ₓₓ²fJ + Σᵢ (∇ₓf)ᵢ ∇ₚₚ²Rᵢ
/// ```
///
/// Each block's retraction depends only on its own decision variables and
/// tangent coordinates, so J and the second term are block diagonal, with an
/// identity block for each run of Euclidean decision variables. For example,
/// with Euclidean decision variables before and between manifold blocks 1 and
/// 2,
///
/// ```
///       [I          ]                 [0          ]
///       [   J₁      ]                 [   C₁      ]
///   J = [      I    ]   Σᵢ vᵢ∇ₚₚ²Rᵢ = [      0    ]
///       [         J₂]                 [         C₂]
/// ```
///
/// where Jₖ is block k's block.ambient_size() × block.tangent_size() Jacobian
/// and Cₖ is its block.tangent_size() × block.tangent_size() Hessian
/// correction. R_x(p) = x + p for Euclidean decision variables, which has J = I
/// and a zero second derivative. Each block's manifold type supplies its Jₖ and
/// Cₖ (see ManifoldBase).
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class Manifold {
 public:
  /// Type alias for dense vector.
  using DenseVector = Eigen::VectorX<Scalar>;
  /// Type alias for sparse matrix.
  using SparseMatrix = Eigen::SparseMatrix<Scalar>;

  /// Constructs a manifold from manifold blocks.
  ///
  /// The tangent offset of each block and Euclidean run is computed here, so
  /// the layout is fixed for the manifold's lifetime.
  ///
  /// @param ambient_dimension The number of decision variables.
  /// @param blocks The manifold blocks, sorted by ambient offset,
  ///     non-overlapping, and within the decision variables.
  Manifold(int ambient_dimension, std::span<const ManifoldBlock<Scalar>> blocks)
      : m_ambient_dimension{ambient_dimension} {
    m_blocks.reserve(blocks.size());

    int ambient_offset = 0;
    int tangent_offset = 0;
    for (const auto& block : blocks) {
      slp_assert(block.ambient_offset() >= ambient_offset);
      slp_assert(block.tangent_size() >= 1);

      int size = block.ambient_offset() - ambient_offset;
      if (size > 0) {
        m_euclidean_runs.push_back({ambient_offset, tangent_offset, size});
      }
      tangent_offset += size;

      m_blocks.push_back({block, tangent_offset});
      m_boundary_dimension += block.type().boundary_dimension(block);

      ambient_offset = block.ambient_offset() + block.ambient_size();
      tangent_offset += block.tangent_size();
    }
    slp_assert(ambient_offset <= ambient_dimension);

    int size = ambient_dimension - ambient_offset;
    if (size > 0) {
      m_euclidean_runs.push_back({ambient_offset, tangent_offset, size});
    }
    m_tangent_dimension = tangent_offset + size;
  }

  /// Returns true if the manifold is a Euclidean space.
  ///
  /// @return True if the manifold is a Euclidean space.
  bool is_euclidean() const { return m_blocks.empty(); }

  /// Returns the number of decision variables.
  ///
  /// @return The number of decision variables.
  int ambient_dimension() const { return m_ambient_dimension; }

  /// Returns the dimension of the tangent space.
  ///
  /// @return The dimension of the tangent space.
  int tangent_dimension() const { return m_tangent_dimension; }

  /// Projects x onto the manifold.
  ///
  /// @param[in,out] x The point to project.
  void project(DenseVector& x) const {
    slp_assert(x.rows() == m_ambient_dimension);

    for (const auto& [block, tangent_offset] : m_blocks) {
      block.type().project(
          block, x.segment(block.ambient_offset(), block.ambient_size()));
    }
  }

  /// Computes the retraction R_x(αp).
  ///
  /// @param[in] x The point on the manifold.
  /// @param[in] α The step size.
  /// @param[in] p The tangent vector.
  /// @param[out] result The retracted point.
  void retract(const DenseVector& x, Scalar α, const DenseVector& p,
               DenseVector& result) const {
    slp_assert(x.rows() == m_ambient_dimension);
    slp_assert(p.rows() == m_tangent_dimension);

    result.resize(m_ambient_dimension);
    for (const auto& run : m_euclidean_runs) {
      result.segment(run.ambient_offset, run.size) =
          x.segment(run.ambient_offset, run.size) +
          α * p.segment(run.tangent_offset, run.size);
    }
    for (const auto& [block, tangent_offset] : m_blocks) {
      DenseVector p_b = α * p.segment(tangent_offset, block.tangent_size());
      block.type().retract(
          block, x.segment(block.ambient_offset(), block.ambient_size()), p_b,
          result.segment(block.ambient_offset(), block.ambient_size()));
    }
  }

  /// Returns the number of complementarity conditions the boundary barrier
  /// function b(x) adds to the KKT conditions, the sum of the blocks' boundary
  /// dimensions.
  ///
  /// @return The boundary dimension.
  int boundary_dimension() const { return m_boundary_dimension; }

  /// Returns the boundary barrier function b(x), the sum of the blocks'
  /// barrier functions.
  ///
  /// @param x The point on the manifold.
  /// @return The barrier function's value, or ∞ if x is outside a block's
  ///     boundary.
  Scalar barrier(const DenseVector& x) const {
    slp_assert(x.rows() == m_ambient_dimension);

    Scalar b{0};
    for (const auto& [block, tangent_offset] : m_blocks) {
      b += block.type().barrier(
          block, x.segment(block.ambient_offset(), block.ambient_size()));
    }
    return b;
  }

  /// Computes the gradient of the boundary barrier function b(R_x(p)) with
  /// respect to p at p = 0.
  ///
  /// @param[in] x The point on the manifold.
  /// @param[out] g The gradient in tangent coordinates.
  void barrier_gradient(const DenseVector& x, Eigen::Ref<DenseVector> g) const {
    slp_assert(x.rows() == m_ambient_dimension);
    slp_assert(g.rows() == m_tangent_dimension);

    g.setZero();
    for (const auto& [block, tangent_offset] : m_blocks) {
      block.type().barrier_gradient(
          block, x.segment(block.ambient_offset(), block.ambient_size()),
          g.segment(tangent_offset, block.tangent_size()));
    }
  }

  /// Returns the retraction's Jacobian J = ∂R/∂p at p = 0.
  ///
  /// Every entry in the blocks' sparsity patterns is stored, even if it's
  /// zero, so the sparsity pattern doesn't depend on x.
  ///
  /// @param x The point on the manifold.
  /// @return The retraction's Jacobian.
  SparseMatrix jacobian(const DenseVector& x) const {
    slp_assert(x.rows() == m_ambient_dimension);

    gch::small_vector<Eigen::Triplet<Scalar>> triplets;
    triplets.reserve(m_ambient_dimension);

    for (const auto& run : m_euclidean_runs) {
      for (int i = 0; i < run.size; ++i) {
        triplets.emplace_back(run.ambient_offset + i, run.tangent_offset + i,
                              Scalar(1));
      }
    }
    for (const auto& [block, tangent_offset] : m_blocks) {
      block.type().append_jacobian(
          block, x.segment(block.ambient_offset(), block.ambient_size()),
          tangent_offset, triplets);
    }

    SparseMatrix J{m_ambient_dimension, m_tangent_dimension};
    J.setFromTriplets(triplets.begin(), triplets.end());
    return J;
  }

  /// Returns the Hessian correction Σᵢ vᵢ ∇ₚₚ²Rᵢ at p = 0, where v is the
  /// gradient of a function with respect to x.
  ///
  /// Only the lower triangle is returned. Every entry in the blocks' sparsity
  /// patterns is stored, even if it's zero, so the sparsity pattern doesn't
  /// depend on x or v.
  ///
  /// @param x The point on the manifold.
  /// @param v The ambient gradient.
  /// @return The lower triangle of the Hessian correction.
  SparseMatrix hessian_correction(const DenseVector& x,
                                  const DenseVector& v) const {
    slp_assert(x.rows() == m_ambient_dimension);
    slp_assert(v.rows() == m_ambient_dimension);

    gch::small_vector<Eigen::Triplet<Scalar>> triplets;
    for (const auto& [block, tangent_offset] : m_blocks) {
      block.type().append_hessian_correction(
          block, x.segment(block.ambient_offset(), block.ambient_size()),
          v.segment(block.ambient_offset(), block.ambient_size()),
          tangent_offset, triplets);
    }

    // The blocks are diagonal blocks in increasing order, and each appends
    // its triplets in column-major order, so all of them are sorted
    SparseMatrix C{m_tangent_dimension, m_tangent_dimension};
    C.setFromSortedTriplets(triplets.begin(), triplets.end());
    return C;
  }

 private:
  /// A manifold block and the index of its first tangent coordinate.
  struct Block {
    ManifoldBlock<Scalar> block;
    int tangent_offset;
  };

  /// A run of consecutive Euclidean decision variables.
  struct EuclideanRun {
    int ambient_offset;
    int tangent_offset;
    int size;
  };

  int m_ambient_dimension;
  int m_tangent_dimension;
  gch::small_vector<Block> m_blocks;
  gch::small_vector<EuclideanRun> m_euclidean_runs;
  int m_boundary_dimension = 0;
};

}  // namespace slp
