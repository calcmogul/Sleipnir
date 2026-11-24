// Copyright (c) Sleipnir contributors

#pragma once

#include <concepts>
#include <span>

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <gch/small_vector.hpp>

#include "sleipnir/optimization/solver/util/manifold_base.hpp"
#include "sleipnir/optimization/solver/util/manifold_block.hpp"
#include "sleipnir/util/assert.hpp"

// See docs/algorithms.md#Manifold_optimization for a derivation of the
// retractions and Hessian corrections used here.

namespace slp {

/// A manifold type whose points have a fixed shape, given by its ROWS and COLS.
template <typename Type>
concept FixedShapeManifold = requires {
  Type::ROWS;
  Type::COLS;
};

/// The manifold the decision variables lie on.
///
/// Decision variables outside every block are Euclidean, so the manifold is a
/// product of the blocks' manifolds and a Euclidean space.
///
/// A point x on the manifold is stored as an ambient vector of
/// ambient_dimension() entries. Steps p are tangent vectors with
/// tangent_dimension() entries, and the retraction Rₓ(p) maps them back onto
/// the manifold. Each tangent coordinate of a Euclidean decision variable is
/// that decision variable, so Rₓ(p) = x + p in a Euclidean space.
///
/// Optimizing f(x) on the manifold optimizes f(Rₓ(p)) over p near p = 0. With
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
/// correction. Rₓ(p) = x + p for Euclidean decision variables, which has J = I
/// and a zero second derivative. Each block's manifold type supplies its Jₖ and
/// Cₖ (see ManifoldBase).
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class ProductManifold {
 public:
  /// Type alias for dense vector.
  using DenseVector = Eigen::VectorX<Scalar>;
  /// Type alias for sparse matrix.
  using SparseMatrix = Eigen::SparseMatrix<Scalar>;

  /// Constructs a Euclidean space.
  ///
  /// Append manifold blocks and Euclidean decision variables to build a
  /// product manifold.
  ///
  /// @param dimension The Euclidean space's dimension.
  explicit ProductManifold(int dimension = 0) { append_euclidean(dimension); }

  /// Appends Euclidean decision variables.
  ///
  /// @param dimension The number of decision variables.
  /// @pre dimension ≥ 0.
  void append_euclidean(int dimension) {
    slp_assert(dimension >= 0);

    if (dimension == 0) {
      return;
    }

    // Extend the last Euclidean run if it ends at the last decision variable
    if (!m_euclidean_runs.empty() &&
        m_euclidean_runs.back().ambient_offset + m_euclidean_runs.back().size ==
            m_ambient_dimension) {
      m_euclidean_runs.back().size += dimension;
    } else {
      m_euclidean_runs.push_back(
          {m_ambient_dimension, m_tangent_dimension, dimension});
    }
    m_ambient_dimension += dimension;
    m_tangent_dimension += dimension;
  }

  /// Appends a block of decision variables constrained to a manifold.
  ///
  /// Manifold types whose points have a fixed shape use append(const Type&)
  /// instead.
  ///
  /// @tparam Type The manifold type.
  /// @param type The manifold type, which must outlive this manifold.
  /// @param rows The number of rows in the point's matrix.
  /// @param cols The number of columns in the point's matrix.
  /// @pre The block's tangent size is at least 1.
  template <typename Type>
    requires std::derived_from<Type, ManifoldBase<Scalar>> &&
             (!FixedShapeManifold<Type>)
  void append(const Type& type, int rows, int cols) {
    const auto& block = m_blocks.emplace_back(type, m_ambient_dimension,
                                              m_tangent_dimension, rows, cols);
    slp_assert(block.tangent_size() >= 1);

    m_ambient_dimension += block.ambient_size();
    m_tangent_dimension += block.tangent_size();
  }

  /// A temporary manifold type would dangle.
  template <typename Type>
    requires std::derived_from<Type, ManifoldBase<Scalar>> &&
                 (!FixedShapeManifold<Type>)
  void append(const Type&& type, int rows, int cols) = delete;

  /// Appends a block of decision variables constrained to a manifold whose
  /// points have a fixed shape.
  ///
  /// @tparam Type The manifold type, whose ROWS and COLS give the shape of a
  ///     point's matrix.
  /// @param type The manifold type, which must outlive this manifold.
  template <FixedShapeManifold Type>
  void append(const Type& type) {
    const auto& block = m_blocks.emplace_back(
        type, m_ambient_dimension, m_tangent_dimension, Type::ROWS, Type::COLS);
    slp_assert(block.tangent_size() >= 1);

    m_ambient_dimension += block.ambient_size();
    m_tangent_dimension += block.tangent_size();
  }

  /// A temporary manifold type would dangle.
  template <FixedShapeManifold Type>
  void append(const Type&& type) = delete;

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

  /// Returns the manifold blocks in order of ambient offset.
  ///
  /// @return The manifold blocks.
  std::span<const ManifoldBlock<Scalar>> blocks() const { return m_blocks; }

  /// Projects x onto the manifold.
  ///
  /// @param[in,out] x The point to project.
  /// @pre x.rows() = ambient_dimension().
  void project(DenseVector& x) const {
    slp_assert(x.rows() == m_ambient_dimension);

    for (const auto& block : m_blocks) {
      block.type().project(block, x);
    }
  }

  /// Computes the retraction Rₓ(αp).
  ///
  /// @param[in] x The point on the manifold.
  /// @param[in] α The step size.
  /// @param[in] p The tangent vector.
  /// @param[out] result The retracted point.
  /// @pre x.rows() = ambient_dimension().
  /// @pre p.rows() = tangent_dimension().
  void retract(const DenseVector& x, Scalar α, const DenseVector& p,
               DenseVector& result) const {
    slp_assert(x.rows() == m_ambient_dimension);
    slp_assert(p.rows() == m_tangent_dimension);

    DenseVector αp = α * p;

    result.resize(m_ambient_dimension);
    for (const auto& run : m_euclidean_runs) {
      result.segment(run.ambient_offset, run.size) =
          x.segment(run.ambient_offset, run.size) +
          αp.segment(run.tangent_offset, run.size);
    }
    for (const auto& block : m_blocks) {
      block.type().retract(block, x, αp, result);
    }
  }

  /// Returns the retraction's Jacobian J = ∂R/∂p at p = 0.
  ///
  /// Every entry in the blocks' sparsity patterns is stored, even if it's
  /// zero, so the sparsity pattern doesn't depend on x.
  ///
  /// @param x The point on the manifold.
  /// @pre x.rows() = ambient_dimension().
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
    for (const auto& block : m_blocks) {
      block.type().append_jacobian(block, x, triplets);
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
  /// @pre x.rows() = ambient_dimension().
  /// @pre v.rows() = ambient_dimension().
  /// @return The lower triangle of the Hessian correction.
  SparseMatrix hessian_correction(const DenseVector& x,
                                  const DenseVector& v) const {
    slp_assert(x.rows() == m_ambient_dimension);
    slp_assert(v.rows() == m_ambient_dimension);

    gch::small_vector<Eigen::Triplet<Scalar>> triplets;
    for (const auto& block : m_blocks) {
      block.type().append_hessian_correction(block, x, v, triplets);
    }

    // The blocks are diagonal blocks in increasing order, and each appends
    // its triplets in column-major order, so all of them are sorted
    SparseMatrix C{m_tangent_dimension, m_tangent_dimension};
    C.setFromSortedTriplets(triplets.begin(), triplets.end());
    return C;
  }

 private:
  /// A run of consecutive Euclidean decision variables.
  struct EuclideanRun {
    int ambient_offset;
    int tangent_offset;
    int size;
  };

  int m_ambient_dimension = 0;
  int m_tangent_dimension = 0;
  gch::small_vector<ManifoldBlock<Scalar>> m_blocks;
  gch::small_vector<EuclideanRun> m_euclidean_runs;
};

}  // namespace slp
