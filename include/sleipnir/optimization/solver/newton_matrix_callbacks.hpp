// Copyright (c) Sleipnir contributors

#pragma once

#include <functional>

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include "sleipnir/optimization/solver/util/problem_scaling.hpp"
#include "sleipnir/optimization/solver/util/product_manifold.hpp"

namespace slp {

/// Matrix callbacks for the Newton's method solver.
///
/// The callbacks take the decision variables x as a point in the ambient space
/// of the manifold. Those that return gradients, Hessians, or Jacobians return
/// them with respect to the coordinates p of the manifold's tangent space at x,
/// as derivatives of f(Rₓ(p)) and c(Rₓ(p)) at p = 0, where Rₓ(p) is the
/// manifold's retraction. For Euclidean decision variables, these are
/// derivatives with respect to x.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
struct NewtonMatrixCallbacks {
  /// Type alias for dense vector.
  using DenseVector = Eigen::VectorX<Scalar>;
  /// Type alias for sparse matrix.
  using SparseMatrix = Eigen::SparseMatrix<Scalar>;
  /// Type alias for sparse vector.
  using SparseVector = Eigen::SparseVector<Scalar>;

  /// The manifold the decision variables x lie on. Its ambient dimension is the
  /// number of decision variables.
  ProductManifold<Scalar> manifold;

  /// Cost function value f(x) getter.
  ///
  /// <table>
  ///   <tr>
  ///     <th>Variable</th>
  ///     <th>Rows</th>
  ///     <th>Columns</th>
  ///   </tr>
  ///   <tr>
  ///     <td>x</td>
  ///     <td>manifold.ambient_dimension()</td>
  ///     <td>1</td>
  ///   </tr>
  ///   <tr>
  ///     <td>f(x)</td>
  ///     <td>1</td>
  ///     <td>1</td>
  ///   </tr>
  /// </table>
  std::function<Scalar(const DenseVector& x)> f;

  /// Cost function gradient ∇f(x) getter.
  ///
  /// <table>
  ///   <tr>
  ///     <th>Variable</th>
  ///     <th>Rows</th>
  ///     <th>Columns</th>
  ///   </tr>
  ///   <tr>
  ///     <td>x</td>
  ///     <td>manifold.ambient_dimension()</td>
  ///     <td>1</td>
  ///   </tr>
  ///   <tr>
  ///     <td>∇f(x)</td>
  ///     <td>manifold.tangent_dimension()</td>
  ///     <td>1</td>
  ///   </tr>
  /// </table>
  std::function<SparseVector(const DenseVector& x)> g;

  /// Lagrangian Hessian ∇ₓₓ²L(x) getter.
  ///
  /// L(x) = f(x)
  ///
  /// Only the lower triangle is used.
  ///
  /// <table>
  ///   <tr>
  ///     <th>Variable</th>
  ///     <th>Rows</th>
  ///     <th>Columns</th>
  ///   </tr>
  ///   <tr>
  ///     <td>x</td>
  ///     <td>manifold.ambient_dimension()</td>
  ///     <td>1</td>
  ///   </tr>
  ///   <tr>
  ///     <td>∇ₓₓ²L(x)</td>
  ///     <td>manifold.tangent_dimension()</td>
  ///     <td>manifold.tangent_dimension()</td>
  ///   </tr>
  /// </table>
  std::function<SparseMatrix(const DenseVector& x)> H;

  /// Automatic problem scaling factors. Used to scale the cost and tolerance
  /// inside the Newton solver.
  ProblemScaling<Scalar> scaling;
};

}  // namespace slp
