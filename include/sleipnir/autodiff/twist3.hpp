// Copyright (c) Sleipnir contributors

#pragma once

#include <type_traits>
#include <utility>

#include "sleipnir/autodiff/detail/sleipnir_base.hpp"
#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/autodiff/matrix_fwd.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/autodiff/slice.hpp"
#include "sleipnir/autodiff/submatrix.hpp"
#include "sleipnir/util/assert.hpp"
#include "sleipnir/util/concepts.hpp"

namespace slp {

template <typename Scalar>
class Pose3;

/// A 3D twist of autodiff expressions.
///
/// A twist is a displacement or a velocity, expressed in the frame of the pose
/// it moves. It has a linear part (dx, dy, dz) and an angular part
/// (rx, ry, rz), a rotation vector.
///
/// A displacement is a change in pose along a screw motion, with its angular
/// part in radians. exp() returns the pose reached by moving along the
/// displacement from the identity, and Pose3::log() is its inverse.
///
/// A velocity is a displacement per second, with its angular part in rad/s.
/// Multiply it by a duration to get a displacement before calling exp(). For
/// example, pose * (velocity * dt).exp() integrates a constant velocity for dt.
///
/// @tparam Scalar_ Scalar type.
template <typename Scalar_>
class Twist3 : public detail::SleipnirBase {
 public:
  /// Scalar type alias.
  using Scalar = Scalar_;

  /// Constructs a twist from its linear and angular parts.
  ///
  /// @param linear The linear part (dx, dy, dz).
  /// @param angular The angular part (rx, ry, rz).
  /// @pre linear is 3x1.
  /// @pre angular is 3x1.
  Twist3(RealVector<Scalar> linear, RealVector<Scalar> angular)
      : m_linear{std::move(linear)}, m_angular{std::move(angular)} {
    slp_assert(m_linear.rows() == 3);
    slp_assert(m_angular.rows() == 3);
  }

  /// Returns the linear part (dx, dy, dz).
  ///
  /// @return The linear part.
  Submatrix<RealVector<Scalar>, Dynamic, 1> linear() {
    return m_linear[slp::all];
  }

  /// Returns the linear part (dx, dy, dz).
  ///
  /// @return The linear part.
  const RealVector<Scalar>& linear() const { return m_linear; }

  /// Returns the angular part (rx, ry, rz).
  ///
  /// @return The angular part.
  Submatrix<RealVector<Scalar>, Dynamic, 1> angular() {
    return m_angular[slp::all];
  }

  /// Returns the angular part (rx, ry, rz).
  ///
  /// @return The angular part.
  const RealVector<Scalar>& angular() const { return m_angular; }

  /// Returns the pose reached by moving along this twist from the identity.
  ///
  /// This is the exponential map of SE(3). Its value and derivatives are
  /// accurate for all twists, including those with zero angular part.
  ///
  /// @return The pose.
  Pose3<Scalar> exp() const;

 private:
  RealVector<Scalar> m_linear;
  RealVector<Scalar> m_angular;
};

// @cond Suppress Doxygen
template <RealMatrixLike Linear, RealMatrixLike Angular>
Twist3(const Linear&, const Angular&)
    -> Twist3<detail::operand_scalar_t<Linear, Angular>>;
// @endcond

/// Scales a twist.
///
/// @param lhs The twist.
/// @param rhs The factor.
/// @return The scaled twist.
template <typename Scalar>
Twist3<Scalar> operator*(const Twist3<Scalar>& lhs,
                         const std::type_identity_t<Real<Scalar>>& rhs) {
  return Twist3{lhs.linear() * rhs, lhs.angular() * rhs};
}

/// Scales a twist.
///
/// @param lhs The factor.
/// @param rhs The twist.
/// @return The scaled twist.
template <typename Scalar>
Twist3<Scalar> operator*(const std::type_identity_t<Real<Scalar>>& lhs,
                         const Twist3<Scalar>& rhs) {
  return rhs * lhs;
}

/// Adds two twists.
///
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return The sum.
template <typename Scalar>
Twist3<Scalar> operator+(const Twist3<Scalar>& lhs, const Twist3<Scalar>& rhs) {
  return Twist3{lhs.linear() + rhs.linear(), lhs.angular() + rhs.angular()};
}

/// Subtracts two twists.
///
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return The difference.
template <typename Scalar>
Twist3<Scalar> operator-(const Twist3<Scalar>& lhs, const Twist3<Scalar>& rhs) {
  return Twist3{lhs.linear() - rhs.linear(), lhs.angular() - rhs.angular()};
}

/// Negates a twist.
///
/// @param twist The twist.
/// @return The negated twist.
template <typename Scalar>
Twist3<Scalar> operator-(const Twist3<Scalar>& twist) {
  return Twist3{-twist.linear(), -twist.angular()};
}

/// Equality operator that returns an equality constraint for two twists.
///
/// The constraint is that the linear parts are equal and the angular parts are
/// equal.
///
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
/// @return The equality constraint.
template <typename Scalar>
EqualityConstraints<Scalar> operator==(const Twist3<Scalar>& lhs,
                                       const Twist3<Scalar>& rhs) {
  return {lhs.linear() == rhs.linear(), lhs.angular() == rhs.angular()};
}

}  // namespace slp
