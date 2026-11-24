// Copyright (c) Sleipnir contributors

#pragma once

#include "sleipnir/optimization/solver/util/manifold_base.hpp"

namespace slp {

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
  /// @param tangent_offset Index of the block's first tangent coordinate.
  /// @param rows The number of rows in the point's matrix.
  /// @param cols The number of columns in the point's matrix.
  ManifoldBlock(const ManifoldBase<Scalar>& type, int ambient_offset,
                int tangent_offset, int rows, int cols)
      : m_type{&type},
        m_ambient_offset{ambient_offset},
        m_tangent_offset{tangent_offset},
        m_rows{rows},
        m_cols{cols},
        m_ambient_size{type.ambient_size(rows, cols)},
        m_tangent_size{type.tangent_size(rows, cols)} {}

  /// A temporary manifold type would dangle.
  ManifoldBlock(const ManifoldBase<Scalar>&& type, int ambient_offset,
                int tangent_offset, int rows, int cols) = delete;

  /// Returns the manifold type.
  ///
  /// @return The manifold type.
  const ManifoldBase<Scalar>& type() const { return *m_type; }

  /// Returns the index of the block's first decision variable.
  ///
  /// @return The index of the block's first decision variable.
  int ambient_offset() const { return m_ambient_offset; }

  /// Returns the index of the block's first tangent coordinate.
  ///
  /// @return The index of the block's first tangent coordinate.
  int tangent_offset() const { return m_tangent_offset; }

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
  int m_tangent_offset;
  int m_rows;
  int m_cols;
  int m_ambient_size;
  int m_tangent_size;
};

}  // namespace slp
