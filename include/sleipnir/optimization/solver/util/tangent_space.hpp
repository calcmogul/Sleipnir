// Copyright (c) Sleipnir contributors

#pragma once

#include <optional>

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include "sleipnir/optimization/solver/ipm_matrix_callbacks.hpp"
#include "sleipnir/optimization/solver/newton_matrix_callbacks.hpp"
#include "sleipnir/optimization/solver/sqp_matrix_callbacks.hpp"
#include "sleipnir/optimization/solver/util/product_manifold.hpp"

namespace slp {

/// The tangent space of the manifold the decision variables lie on.
///
/// It converts matrix callbacks that take derivatives with respect to the
/// ambient decision variables x into matrix callbacks that take derivatives
/// with respect to the tangent vector p of the retraction Rₓ(p) at p = 0.
///
/// The tangent space is Euclidean, so the tangent callbacks' manifold is a
/// Euclidean space. If the ambient callbacks' manifold is already Euclidean,
/// they're used as is. The tangent callbacks reference this object and the
/// ambient callbacks, so both must outlive them.
///
/// @tparam Scalar Scalar type.
/// @tparam Callbacks Matrix callbacks type (NewtonMatrixCallbacks,
///     SQPMatrixCallbacks, or IPMMatrixCallbacks).
template <typename Scalar, template <typename> typename Callbacks>
class TangentSpace {
 public:
  /// Type alias for dense vector.
  using DenseVector = Eigen::VectorX<Scalar>;
  /// Type alias for sparse matrix.
  using SparseMatrix = Eigen::SparseMatrix<Scalar>;
  /// Type alias for sparse vector.
  using SparseVector = Eigen::SparseVector<Scalar>;

  /// Constructs a TangentSpace.
  ///
  /// @param ambient Matrix callbacks in the ambient space.
  explicit TangentSpace(const Callbacks<Scalar>& ambient) : m_ambient{ambient} {
    const auto& manifold = m_ambient.manifold;
    if (manifold.is_euclidean()) {
      // J = I in Euclidean space
      m_J.value = SparseMatrix{manifold.ambient_dimension(),
                               manifold.ambient_dimension()};
      m_J.value.setIdentity();
    } else {
      m_tangent.emplace(tangent_callbacks(m_ambient));
    }
  }

  TangentSpace(const TangentSpace&) = delete;
  TangentSpace& operator=(const TangentSpace&) = delete;

  /// Returns the matrix callbacks in the tangent space.
  ///
  /// @return The matrix callbacks in the tangent space.
  const Callbacks<Scalar>& callbacks() const {
    return m_tangent ? *m_tangent : m_ambient;
  }

  /// Returns the retraction's Jacobian J = ∂R/∂p at p = 0.
  ///
  /// @param x The point on the manifold.
  /// @return The retraction's Jacobian.
  const SparseMatrix& retraction_jacobian(const DenseVector& x) {
    if (!m_tangent) {
      return m_J.value;
    }
    return cached(m_J, x, [this](const DenseVector& x) {
      return m_ambient.manifold.jacobian(x);
    });
  }

 private:
  /// Returns Newton matrix callbacks in the tangent space.
  NewtonMatrixCallbacks<Scalar> tangent_callbacks(
      const NewtonMatrixCallbacks<Scalar>& ambient) {
    return NewtonMatrixCallbacks<Scalar>{
        ProductManifold<Scalar>{ambient.manifold.tangent_dimension()},
        ambient.f,
        [this, &ambient](const DenseVector& x) -> SparseVector {
          return gradient(x, ambient.g);
        },
        [this, &ambient](const DenseVector& x) -> SparseMatrix {
          DenseVector v = cached(m_g, x, ambient.g).toDense();
          return hessian(x, ambient.H(x), v);
        },
        ambient.scaling};
  }

  /// Returns SQP matrix callbacks in the tangent space.
  SQPMatrixCallbacks<Scalar> tangent_callbacks(
      const SQPMatrixCallbacks<Scalar>& ambient) {
    return SQPMatrixCallbacks<Scalar>{
        ProductManifold<Scalar>{ambient.manifold.tangent_dimension()},
        ambient.num_equality_constraints,
        ambient.f,
        [this, &ambient](const DenseVector& x) -> SparseVector {
          return gradient(x, ambient.g);
        },
        [this, &ambient](const DenseVector& x,
                         const DenseVector& y) -> SparseMatrix {
          // ∇ₓL = ∇f − Aₑᵀy
          DenseVector v = cached(m_g, x, ambient.g).toDense();
          v -= cached(m_A_e, x, ambient.A_e).transpose() * y;
          return hessian(x, ambient.H(x, y), v);
        },
        [this, &ambient](const DenseVector& x,
                         const DenseVector& y) -> SparseMatrix {
          // −Aₑᵀy
          DenseVector v = -(cached(m_A_e, x, ambient.A_e).transpose() * y);
          return hessian(x, ambient.H_c(x, y), v);
        },
        ambient.c_e,
        [this, &ambient](const DenseVector& x) -> SparseMatrix {
          return jacobian(x, m_A_e, ambient.A_e);
        },
        ambient.scaling};
  }

  /// Returns interior-point method matrix callbacks in the tangent space.
  IPMMatrixCallbacks<Scalar> tangent_callbacks(
      const IPMMatrixCallbacks<Scalar>& ambient) {
    return IPMMatrixCallbacks<Scalar>{
        ProductManifold<Scalar>{ambient.manifold.tangent_dimension()},
        ambient.num_equality_constraints,
        ambient.num_inequality_constraints,
        ambient.f,
        [this, &ambient](const DenseVector& x) -> SparseVector {
          return gradient(x, ambient.g);
        },
        [this, &ambient](const DenseVector& x, const DenseVector& y,
                         const DenseVector& z) -> SparseMatrix {
          // ∇ₓL = ∇f − Aₑᵀy − Aᵢᵀz
          DenseVector v = cached(m_g, x, ambient.g).toDense();
          v -= cached(m_A_e, x, ambient.A_e).transpose() * y;
          v -= cached(m_A_i, x, ambient.A_i).transpose() * z;
          return hessian(x, ambient.H(x, y, z), v);
        },
        [this, &ambient](const DenseVector& x, const DenseVector& y,
                         const DenseVector& z) -> SparseMatrix {
          // −Aₑᵀy − Aᵢᵀz
          DenseVector v = -(cached(m_A_e, x, ambient.A_e).transpose() * y);
          v -= cached(m_A_i, x, ambient.A_i).transpose() * z;
          return hessian(x, ambient.H_c(x, y, z), v);
        },
        ambient.c_e,
        [this, &ambient](const DenseVector& x) -> SparseMatrix {
          return jacobian(x, m_A_e, ambient.A_e);
        },
        ambient.c_i,
        [this, &ambient](const DenseVector& x) -> SparseMatrix {
          return jacobian(x, m_A_i, ambient.A_i);
        },
        ambient.scaling};
  }

  /// A value computed at a point x.
  template <typename T>
  struct Cache {
    DenseVector x;
    T value;
  };

  const Callbacks<Scalar>& m_ambient;
  std::optional<Callbacks<Scalar>> m_tangent;

  // The Hessian correction needs the ambient gradient and constraint
  // Jacobians, which the solvers usually just evaluated at the same x, so
  // they're cached by x
  Cache<SparseMatrix> m_J;
  Cache<SparseVector> m_g;
  Cache<SparseMatrix> m_A_e;
  Cache<SparseMatrix> m_A_i;

  /// Returns cache's value at x, calling f(x) to update it if it's stale.
  template <typename T, typename F>
  static const T& cached(Cache<T>& cache, const DenseVector& x, F&& f) {
    if (cache.x.size() == 0 || cache.x != x) {
      cache.value = f(x);
      cache.x = x;
    }
    return cache.value;
  }

  /// Returns Jᵀ∇f.
  template <typename F>
  SparseVector gradient(const DenseVector& x, F&& g) {
    const auto& ambient_g = cached(m_g, x, g);
    return retraction_jacobian(x).transpose() * ambient_g;
  }

  /// Returns AJ, the Jacobian of c(Rₓ(p)) at p = 0 by the chain rule, where
  /// A is the ambient constraint Jacobian ∂c/∂x.
  template <typename F>
  SparseMatrix jacobian(const DenseVector& x, Cache<SparseMatrix>& cache,
                        F&& A) {
    const auto& ambient_A = cached(cache, x, A);
    return ambient_A * retraction_jacobian(x);
  }

  /// Returns the lower triangle of JᵀHJ + Σᵢ vᵢ∇ₚₚ²Rᵢ, where H is a lower
  /// triangular ambient Hessian and v is the gradient of the same function.
  SparseMatrix hessian(const DenseVector& x, const SparseMatrix& H,
                       const DenseVector& v) {
    const auto& J = retraction_jacobian(x);

    SparseMatrix JᵀHJ =
        J.transpose() * H.template selfadjointView<Eigen::Lower>() * J;
    return JᵀHJ.template triangularView<Eigen::Lower>() +
           m_ambient.manifold.hessian_correction(x, v);
  }
};

}  // namespace slp
