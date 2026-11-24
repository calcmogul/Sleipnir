// Copyright (c) Sleipnir contributors

#pragma once

#include <Eigen/Core>

namespace slp {

template <typename Scalar>
class NonlinearSegment;

/// Base class for manifolds that a segment of decision variables can be
/// constrained to.
///
/// A manifold type holds no per-segment state, so one instance can serve every
/// segment of that type. Each segment refers to its type and supplies the
/// point's matrix dimensions, offsets, and sizes (see NonlinearSegment).
///
/// A point x on a segment is stored as segment.ambient_size() decision
/// variables starting at segment.ambient_offset(), and steps p are tangent
/// vectors with segment.tangent_size() entries starting at
/// segment.tangent_offset(). The retraction Rₓ(p) maps a step back onto the
/// manifold, and must satisfy Rₓ(0) = x and have a Jacobian J = ∂R/∂p at p = 0
/// of full column rank.
///
/// Functions take the vectors of every segment's coordinates and only read or
/// write the given segment's.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class ManifoldBase {
 public:
  /// Type alias for dense vector.
  using DenseVector = Eigen::VectorX<Scalar>;
  /// Type alias for dense matrix.
  using DenseMatrix = Eigen::MatrixX<Scalar>;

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
  /// @param[in] segment The segment being projected.
  /// @param[in,out] x The decision variables.
  virtual void project(const NonlinearSegment<Scalar>& segment,
                       DenseVector& x) const = 0;

  /// Computes the retraction Rₓ(p).
  ///
  /// @param[in] segment The segment being retracted.
  /// @param[in] x The point on the manifold.
  /// @param[in] p The tangent vector.
  /// @param[out] result The retracted point.
  virtual void retract(const NonlinearSegment<Scalar>& segment,
                       const DenseVector& x, const DenseVector& p,
                       DenseVector& result) const = 0;

  /// Computes the log map logₓ(y), the tangent vector at x whose length is the
  /// geodesic distance from x to y and that points along the geodesic toward y,
  /// in the tangent coordinates of Rₓ(p).
  ///
  /// @param[in] segment The segment.
  /// @param[in] x The point on the manifold the tangent space is at.
  /// @param[in] y The other point on the manifold.
  /// @param[out] result The tangent vectors of every segment.
  virtual void log(const NonlinearSegment<Scalar>& segment,
                   const DenseVector& x, const DenseVector& y,
                   DenseVector& result) const = 0;
};

}  // namespace slp
