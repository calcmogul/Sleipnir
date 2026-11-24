// Copyright (c) Sleipnir contributors

#pragma once

#include "sleipnir/optimization/solver/util/manifold_base.hpp"

namespace slp {

/// A contiguous segment of decision variables constrained to a nonlinear
/// manifold, which is one factor of a ProductManifold.
///
/// The segment represents a point on the manifold, which the user sees as a
/// rows × cols matrix. The manifold type maps the matrix dimensions to the
/// number of decision variables.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class NonlinearSegment {
 public:
  /// Constructs a nonlinear segment.
  ///
  /// @param type The manifold type, which must outlive the segment.
  /// @param ambient_offset Index of the segment's first decision variable.
  /// @param tangent_offset Index of the segment's first tangent coordinate.
  /// @param rows The number of rows in the point's matrix.
  /// @param cols The number of columns in the point's matrix.
  NonlinearSegment(const ManifoldBase<Scalar>& type, int ambient_offset,
                   int tangent_offset, int rows, int cols)
      : m_type{&type},
        m_ambient_offset{ambient_offset},
        m_tangent_offset{tangent_offset},
        m_rows{rows},
        m_cols{cols},
        m_ambient_size{type.ambient_size(rows, cols)},
        m_tangent_size{type.tangent_size(rows, cols)} {}

  /// A temporary manifold type would dangle.
  NonlinearSegment(const ManifoldBase<Scalar>&& type, int ambient_offset,
                   int tangent_offset, int rows, int cols) = delete;

  /// Returns the manifold type.
  ///
  /// @return The manifold type.
  const ManifoldBase<Scalar>& type() const { return *m_type; }

  /// Returns the index of the segment's first decision variable.
  ///
  /// @return The index of the segment's first decision variable.
  int ambient_offset() const { return m_ambient_offset; }

  /// Returns the index of the segment's first tangent coordinate.
  ///
  /// @return The index of the segment's first tangent coordinate.
  int tangent_offset() const { return m_tangent_offset; }

  /// Returns the number of rows in the point's matrix.
  ///
  /// @return The number of rows in the point's matrix.
  int rows() const { return m_rows; }

  /// Returns the number of columns in the point's matrix.
  ///
  /// @return The number of columns in the point's matrix.
  int cols() const { return m_cols; }

  /// Returns the number of decision variables in the segment
  /// (the ambient dimension).
  ///
  /// @return The number of decision variables in the segment.
  int ambient_size() const { return m_ambient_size; }

  /// Returns the dimension of the segment's tangent space.
  ///
  /// @return The dimension of the segment's tangent space.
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
