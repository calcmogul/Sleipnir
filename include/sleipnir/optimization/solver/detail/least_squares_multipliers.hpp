// Copyright (c) Sleipnir contributors

#pragma once

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include "sleipnir/optimization/solver/detail/kkt_system.hpp"

namespace slp::detail {

/// Returns the Lagrange multipliers that minimize the stationarity error
/// ‖∇f − Aᵀλ‖₂.
///
/// @tparam Scalar Scalar type.
/// @param g The cost function gradient ∇f.
/// @param A The constraint Jacobian.
/// @return The Lagrange multipliers λ.
template <typename Scalar>
Eigen::VectorX<Scalar> least_squares_multipliers(
    const Eigen::SparseVector<Scalar>& g,
    const Eigen::SparseMatrix<Scalar>& A) {
  using DenseVector = Eigen::VectorX<Scalar>;
  using SparseMatrix = Eigen::SparseMatrix<Scalar>;

  // λ solves the Newton-KKT system with H = I, y = 0, and cₑ = 0.
  //
  //   [I  Aᵀ][ r] = −[∇f]
  //   [A  0 ][−λ]    [ 0]
  //
  // The first row gives the residual r = −(∇f − Aᵀλ), and the second row, Ar =
  // 0, is the least-squares problem's optimality condition.
  SparseMatrix I{g.rows(), g.rows()};
  I.setIdentity();
  const DenseVector zero = DenseVector::Zero(A.rows());

  SQPKKTSystem<Scalar> system{I, A};
  system.build(I, A);
  system.factorize();
  return system.solve(g, A, zero, zero).p_y;
}

}  // namespace slp::detail
