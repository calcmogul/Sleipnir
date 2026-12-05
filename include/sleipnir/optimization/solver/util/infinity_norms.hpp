// Copyright (c) Sleipnir contributors

#pragma once

#include <algorithm>
#include <cmath>

#include <Eigen/Core>
#include <Eigen/SparseCore>

namespace slp {

/// Computes the row-wise infinity norm of a sparse matrix.
///
/// @param mat Sparse matrix.
/// @return A dense vector where each element is the infinity norm of the
///         corresponding row of the sparse matrix.
template <typename Derived>
auto rowwise_infinity_norm(const Eigen::SparseCompressedBase<Derived>& mat)
    -> Eigen::VectorX<typename Derived::Scalar> {
  using Scalar = typename Derived::Scalar;
  using DenseVector = Eigen::VectorX<Scalar>;

  DenseVector norms = DenseVector::Zero(mat.rows());
  for (int k = 0; k < mat.outerSize(); ++k) {
    for (typename Derived::InnerIterator it{mat, k}; it; ++it) {
      using std::abs;
      norms[it.row()] = std::max(norms[it.row()], abs(it.value()));
    }
  }

  return norms;
}

/// Computes the infinity norm of a sparse symmetric matrix, which is its
/// largest absolute row sum.
///
/// @param lower The sparse symmetric matrix's lower triangle.
/// @return The infinity norm of the sparse symmetric matrix.
template <typename Derived>
auto symmetric_infinity_norm(const Eigen::SparseCompressedBase<Derived>& lower)
    -> typename Derived::Scalar {
  using Scalar = typename Derived::Scalar;

  if (lower.rows() == 0) {
    return Scalar(0);
  }

  return (lower.derived().cwiseAbs().template selfadjointView<Eigen::Lower>() *
          Eigen::VectorX<Scalar>::Ones(lower.rows()))
      .maxCoeff();
}

}  // namespace slp
