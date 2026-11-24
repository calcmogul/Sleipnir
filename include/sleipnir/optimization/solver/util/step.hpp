// Copyright (c) Sleipnir contributors

#pragma once

#include <algorithm>
#include <limits>

#include <Eigen/Core>

namespace slp {

/// Returns true if the change from the current iterate to a trial iterate is
/// negligible relative to the current iterate.
///
/// The change is negligible if
///
/// ```
///   ‖(trial − current)/(1 + |current|)‖_∞ < 10ε
/// ```
///
/// where the absolute value and division are elementwise.
///
/// @param current The current iterate.
/// @param trial The trial iterate.
/// @return True if the change is negligible.
template <typename Scalar>
bool is_negligible_change(const Eigen::VectorX<Scalar>& current,
                          const Eigen::VectorX<Scalar>& trial) {
  return ((trial - current).array().abs() / (Scalar(1) + current.array().abs()))
             .matrix()
             .template lpNorm<Eigen::Infinity>() <
         Scalar(10) * std::numeric_limits<Scalar>::epsilon();
}

/// Newton's method step direction.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
struct NewtonStep {
  /// Type alias for dense vector.
  using DenseVector = Eigen::VectorX<Scalar>;

  /// Decision variable primal step.
  DenseVector p_x;

  /// Returns the infinity norm of the primal step.
  ///
  /// @return The infinity norm of the primal step.
  Scalar primal_inf_norm() const {
    return p_x.template lpNorm<Eigen::Infinity>();
  }
};

/// Sequential quadratic programming step direction.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
struct SQPStep {
  /// Type alias for dense vector.
  using DenseVector = Eigen::VectorX<Scalar>;

  /// Decision variable primal step.
  DenseVector p_x;
  /// Equality constraint dual step.
  DenseVector p_y;

  /// Returns the infinity norm of the primal step.
  ///
  /// @return The infinity norm of the primal step.
  Scalar primal_inf_norm() const {
    return p_x.template lpNorm<Eigen::Infinity>();
  }

  /// Returns the infinity norm of the dual step.
  ///
  /// @return The infinity norm of the dual step.
  Scalar dual_inf_norm() const {
    return p_y.template lpNorm<Eigen::Infinity>();
  }
};

/// Interior-point method step direction.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
struct IPMStep {
  /// Type alias for dense vector.
  using DenseVector = Eigen::VectorX<Scalar>;

  /// Decision variable primal step.
  DenseVector p_x;
  /// Inequality constraint slack variable primal step.
  DenseVector p_s;
  /// Equality constraint dual step.
  DenseVector p_y;
  /// Inequality constraint dual step.
  DenseVector p_z;

  /// Returns the infinity norm of the primal step.
  ///
  /// @return The infinity norm of the primal step.
  Scalar primal_inf_norm() const {
    return std::max(p_x.template lpNorm<Eigen::Infinity>(),
                    p_s.template lpNorm<Eigen::Infinity>());
  }

  /// Returns the infinity norm of the dual step.
  ///
  /// @return The infinity norm of the dual step.
  Scalar dual_inf_norm() const {
    return std::max(p_y.template lpNorm<Eigen::Infinity>(),
                    p_z.template lpNorm<Eigen::Infinity>());
  }
};

}  // namespace slp
