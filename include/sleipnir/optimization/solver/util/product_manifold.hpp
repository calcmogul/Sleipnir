// Copyright (c) Sleipnir contributors

#pragma once

#include <concepts>
#include <span>

#include <Eigen/Core>
#include <gch/small_vector.hpp>

#include "sleipnir/optimization/solver/util/manifold_base.hpp"
#include "sleipnir/optimization/solver/util/nonlinear_segment.hpp"
#include "sleipnir/util/assert.hpp"

// See docs/algorithms.md#Manifold_optimization for a derivation of the
// retractions and log maps used here.

namespace slp {

/// A manifold type whose points have a fixed number of rows, given by its ROWS.
template <typename Type>
concept FixedRowsManifold = requires { Type::ROWS; };

/// A manifold type whose points have a fixed number of columns, given by its
/// COLS.
template <typename Type>
concept FixedColsManifold = requires { Type::COLS; };

/// The manifold the decision variables lie on.
///
/// Decision variables outside every segment are Euclidean, so the manifold is a
/// product of the segments' manifolds and a Euclidean space. The manifold
/// starts empty; append() adds nonlinear segments and append_euclidean() adds
/// Euclidean decision variables.
///
/// A point x on the manifold is stored as an ambient vector of
/// ambient_dimension() entries. Steps p are tangent vectors with
/// tangent_dimension() entries, and the retraction Rₓ(p) maps them back onto
/// the manifold. Each tangent coordinate of a Euclidean decision variable is
/// that decision variable, so Rₓ(p) = x + p in a Euclidean space.
///
/// Optimizing f(x) on the manifold optimizes f(Rₓ(p)) over p near p = 0, so
/// matrix callbacks take derivatives with respect to the tangent coordinates p
/// at p = 0.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class ProductManifold {
 public:
  /// Type alias for dense vector.
  using DenseVector = Eigen::VectorX<Scalar>;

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

  /// Appends a segment of decision variables constrained to a manifold whose
  /// points have a fixed shape.
  ///
  /// @tparam Type The manifold type, whose ROWS and COLS give the shape of a
  ///     point's matrix.
  /// @param type The manifold type, which must outlive this manifold.
  template <typename Type>
    requires std::derived_from<Type, ManifoldBase<Scalar>> &&
             FixedRowsManifold<Type> && FixedColsManifold<Type>
  void append(const Type& type) {
    append_segment(type, Type::ROWS, Type::COLS);
  }

  /// Appends a segment of decision variables constrained to a manifold whose
  /// points have no fixed shape.
  ///
  /// @tparam Type The manifold type.
  /// @param type The manifold type, which must outlive this manifold.
  /// @param rows The number of rows in the point's matrix.
  /// @param cols The number of columns in the point's matrix.
  /// @pre The segment's tangent size is at least 1.
  template <typename Type>
    requires std::derived_from<Type, ManifoldBase<Scalar>> &&
             (!FixedRowsManifold<Type>) && (!FixedColsManifold<Type>)
  void append(const Type& type, int rows, int cols) {
    append_segment(type, rows, cols);
  }

  /// Appends a segment of decision variables constrained to a manifold whose
  /// points have a fixed number of columns.
  ///
  /// @tparam Type The manifold type, whose COLS gives the number of columns in
  ///     a point's matrix.
  /// @param type The manifold type, which must outlive this manifold.
  /// @param rows The number of rows in the point's matrix.
  /// @pre The segment's tangent size is at least 1.
  template <FixedColsManifold Type>
    requires std::derived_from<Type, ManifoldBase<Scalar>> &&
             (!FixedRowsManifold<Type>)
  void append(const Type& type, int rows) {
    append_segment(type, rows, Type::COLS);
  }

  /// Appends a segment of decision variables constrained to a manifold whose
  /// points have a fixed number of rows.
  ///
  /// @tparam Type The manifold type, whose ROWS gives the number of rows in a
  ///     point's matrix.
  /// @param type The manifold type, which must outlive this manifold.
  /// @param cols The number of columns in the point's matrix.
  /// @pre The segment's tangent size is at least 1.
  template <FixedRowsManifold Type>
    requires std::derived_from<Type, ManifoldBase<Scalar>> &&
             (!FixedColsManifold<Type>)
  void append(const Type& type, int cols) {
    append_segment(type, Type::ROWS, cols);
  }

  /// A temporary manifold type would dangle.
  template <typename Type, typename... Dimensions>
    requires std::derived_from<Type, ManifoldBase<Scalar>>
  void append(const Type&& type, Dimensions... dimensions) = delete;

  /// Returns true if the manifold is a Euclidean space.
  ///
  /// @return True if the manifold is a Euclidean space.
  bool is_euclidean() const { return m_nonlinear_segments.empty(); }

  /// Returns the number of decision variables.
  ///
  /// @return The number of decision variables.
  int ambient_dimension() const { return m_ambient_dimension; }

  /// Returns the dimension of the tangent space.
  ///
  /// @return The dimension of the tangent space.
  int tangent_dimension() const { return m_tangent_dimension; }

  /// Returns the nonlinear segments in order of ambient offset.
  ///
  /// @return The nonlinear segments.
  std::span<const NonlinearSegment<Scalar>> nonlinear_segments() const {
    return m_nonlinear_segments;
  }

  /// Projects x onto the manifold.
  ///
  /// @param[in,out] x The point to project.
  /// @pre x.rows() = ambient_dimension().
  void project(DenseVector& x) const {
    slp_assert(x.rows() == m_ambient_dimension);

    for (const auto& segment : m_nonlinear_segments) {
      segment.type().project(segment, x);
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
    for (const auto& segment : m_nonlinear_segments) {
      segment.type().retract(segment, x, αp, result);
    }
  }

  /// Returns the log map logₓ(y), the tangent vector at x whose length is the
  /// geodesic distance from x to y and that points along the geodesic toward y,
  /// in the tangent coordinates of Rₓ(p).
  ///
  /// @param x The point on the manifold the tangent space is at.
  /// @param y The other point on the manifold.
  /// @return The tangent vector.
  DenseVector log(const DenseVector& x, const DenseVector& y) const {
    slp_assert(x.rows() == m_ambient_dimension);
    slp_assert(y.rows() == m_ambient_dimension);

    DenseVector result{m_tangent_dimension};
    for (const auto& run : m_euclidean_runs) {
      result.segment(run.tangent_offset, run.size) =
          y.segment(run.ambient_offset, run.size) -
          x.segment(run.ambient_offset, run.size);
    }
    for (const auto& segment : m_nonlinear_segments) {
      segment.type().log(segment, x, y, result);
    }
    return result;
  }

  /// A run of consecutive Euclidean decision variables.
  struct EuclideanRun {
    /// Index of the run's first decision variable.
    int ambient_offset;
    /// Index of the run's first tangent coordinate.
    int tangent_offset;
    /// The number of decision variables in the run.
    int size;
  };

  /// Returns the runs of Euclidean decision variables in order of ambient
  /// offset.
  ///
  /// @return The runs of Euclidean decision variables.
  std::span<const EuclideanRun> euclidean_runs() const {
    return m_euclidean_runs;
  }

 private:
  /// Appends a segment of decision variables constrained to a manifold.
  ///
  /// @param type The manifold type, which must outlive this manifold.
  /// @param rows The number of rows in the point's matrix.
  /// @param cols The number of columns in the point's matrix.
  /// @pre The segment's tangent size is at least 1.
  void append_segment(const ManifoldBase<Scalar>& type, int rows, int cols) {
    const auto& segment = m_nonlinear_segments.emplace_back(
        type, m_ambient_dimension, m_tangent_dimension, rows, cols);
    slp_assert(segment.tangent_size() >= 1);

    m_ambient_dimension += segment.ambient_size();
    m_tangent_dimension += segment.tangent_size();
  }

  int m_ambient_dimension = 0;
  int m_tangent_dimension = 0;
  gch::small_vector<EuclideanRun> m_euclidean_runs;
  gch::small_vector<NonlinearSegment<Scalar>> m_nonlinear_segments;
};

}  // namespace slp
