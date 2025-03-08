// Copyright (c) Sleipnir contributors

#pragma once

#include <Eigen/SparseCore>

#include "sleipnir/optimization/solver/detail/all_finite.hpp"

namespace slp::detail {

/// The cost function gradient and equality constraint Jacobian evaluated at a
/// Sequential Quadratic Programming iterate's decision variables.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
struct SQPFirstDerivatives {
  /// The cost function gradient ∇f(x).
  Eigen::SparseVector<Scalar> g;

  /// The equality constraint Jacobian Aₑ(x).
  Eigen::SparseMatrix<Scalar> A_e;

  /// Returns whether every value is finite.
  ///
  /// @return Whether every value is finite.
  bool all_finite() const {
    return detail::all_finite(g) && detail::all_finite(A_e);
  }
};

/// The cost function gradient and constraint Jacobians evaluated at an
/// interior-point method iterate's decision variables.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
struct IPMFirstDerivatives {
  /// The cost function gradient ∇f(x).
  Eigen::SparseVector<Scalar> g;

  /// The equality constraint Jacobian Aₑ(x).
  Eigen::SparseMatrix<Scalar> A_e;

  /// The inequality constraint Jacobian Aᵢ(x).
  Eigen::SparseMatrix<Scalar> A_i;

  /// Returns whether every value is finite.
  ///
  /// @return Whether every value is finite.
  bool all_finite() const {
    return detail::all_finite(g) && detail::all_finite(A_e) &&
           detail::all_finite(A_i);
  }
};

/// The cost function gradient and constraint Jacobians evaluated at an
/// augmented Lagrangian method iterate's decision variables.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
struct ALFirstDerivatives {
  /// The cost function gradient ∇f(x).
  Eigen::SparseVector<Scalar> g;

  /// The equality constraint Jacobian Aₑ(x).
  Eigen::SparseMatrix<Scalar> A_e;

  /// The inequality constraint Jacobian Aᵢ(x).
  Eigen::SparseMatrix<Scalar> A_i;

  /// Returns whether every value is finite.
  ///
  /// @return Whether every value is finite.
  bool all_finite() const {
    return detail::all_finite(g) && detail::all_finite(A_e) &&
           detail::all_finite(A_i);
  }
};

}  // namespace slp::detail
