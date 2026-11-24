// Copyright (c) Sleipnir contributors

#pragma once

#include <type_traits>
#include <utility>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/autodiff/rotation3.hpp"
#include "sleipnir/autodiff/sleipnir_base.hpp"
#include "sleipnir/autodiff/trig_series.hpp"
#include "sleipnir/autodiff/twist3.hpp"
#include "sleipnir/util/assert.hpp"

// See docs/algorithms.md#Works_cited for citation definitions.

namespace slp {

/// A 3D pose of autodiff expressions, which represents a rigid transform in
/// SE(3).
///
/// A pose is a translation t and a rotation R. It maps a point p in its own
/// frame to Rp + t in the parent frame.
///
/// Poses are created by Problem::pose3_decision_variable(), from constants, and
/// from a translation and a Rotation3.
///
/// @tparam Scalar_ Scalar type.
template <typename Scalar_>
class Pose3 : public SleipnirBase {
 public:
  /// Scalar type alias.
  using Scalar = Scalar_;

  /// Constructs a constant pose.
  ///
  /// @param translation The translation.
  /// @param rotation The rotation. It's normalized, so it must have nonzero
  ///     norm.
  Pose3(const Eigen::Vector3<Scalar>& translation,
        const Eigen::Quaternion<Scalar>& rotation)
      : m_translation{translation}, m_rotation{rotation} {}

  /// Constructs a pose from a translation and a rotation.
  ///
  /// @param translation The translation.
  /// @param rotation The rotation.
  /// @pre translation is 3D.
  Pose3(RealVector<Scalar> translation, Rotation3<Scalar> rotation)
      : m_translation{std::move(translation)}, m_rotation{std::move(rotation)} {
    slp_assert(m_translation.rows() == 3);
  }

  /// Returns the translation.
  ///
  /// @return The translation.
  RealVector<Scalar>& translation() { return m_translation; }

  /// Returns the translation.
  ///
  /// @return The translation.
  const RealVector<Scalar>& translation() const { return m_translation; }

  /// Returns the rotation.
  ///
  /// @return The rotation.
  Rotation3<Scalar>& rotation() { return m_rotation; }

  /// Returns the rotation.
  ///
  /// @return The rotation.
  const Rotation3<Scalar>& rotation() const { return m_rotation; }

  /// Returns the inverse pose.
  ///
  /// It maps points in the parent frame to this pose's frame.
  ///
  /// @return The inverse pose.
  Pose3 inverse() const {
    Rotation3<Scalar> rotation = m_rotation.inverse();
    RealVector<Scalar> translation = -(rotation * m_translation);
    return Pose3{std::move(translation), std::move(rotation)};
  }

  /// Returns this pose relative to another pose.
  ///
  /// The result is this pose expressed in the other pose's frame, other⁻¹ *
  /// this. It's often used as the error between a pose and a reference.
  ///
  /// @param other The pose whose frame the result is expressed in.
  /// @return This pose relative to the other pose.
  Pose3 relative_to(const Pose3& other) const {
    return other.inverse() * *this;
  }

  /// Returns the twist that moves from the identity to this pose.
  ///
  /// This is the inverse of Twist3::exp(), and the logarithm map of SE(3). The
  /// twist's angular part is the rotation's to_vector(), whose angle is in
  /// [0, π].
  ///
  /// @return The twist.
  Twist3<Scalar> log() const {
    // With φ = the rotation vector, θ = ‖φ‖, and Φ = the cross product matrix
    // of φ, the linear part is V⁻¹t, where
    //
    //   V⁻¹ = I − Φ/2 + (1 − (θ/2) cot(θ/2))/θ² Φ²
    //
    // See equation (85) of [7].
    RealVector<Scalar> φ = m_rotation.to_vector();
    Real<Scalar> c = detail::one_minus_half_theta_cot_half_theta_over_theta_sq(
        φ.squared_norm());
    const auto& t = m_translation;
    RealVector<Scalar> φ_t = cross(φ, t);

    RealVector<Scalar> linear = t - Scalar(0.5) * φ_t + c * cross(φ, φ_t);
    return Twist3{std::move(linear), std::move(φ)};
  }

  /// Returns the 4x4 homogeneous transformation matrix.
  ///
  /// @return The 4x4 homogeneous transformation matrix.
  RealMatrix<Scalar> to_matrix() const {
    const auto R = m_rotation.to_matrix();
    const auto& t = m_translation;

    return RealMatrix<Scalar>{{R[0, 0], R[0, 1], R[0, 2], t[0]},
                              {R[1, 0], R[1, 1], R[1, 2], t[1]},
                              {R[2, 0], R[2, 1], R[2, 2], t[2]},
                              {0, 0, 0, 1}};
  }

 private:
  RealVector<Scalar> m_translation;
  Rotation3<Scalar> m_rotation;
};

template <typename Derived>
Pose3(const Eigen::MatrixBase<Derived>&,
      const Eigen::Quaternion<typename Derived::Scalar>&)
    -> Pose3<typename Derived::Scalar>;

/// Transforms a 3D point.
///
/// The result is Rp + t, where p is the point, and R and t are the pose's
/// rotation and translation.
///
/// @param lhs The pose.
/// @param rhs The point.
/// @pre rhs is 3D.
/// @return The transformed point.
template <typename Scalar>
RealVector<Scalar> operator*(
    const Pose3<Scalar>& lhs,
    const std::type_identity_t<RealVector<Scalar>>& rhs) {
  return lhs.rotation() * rhs + lhs.translation();
}

/// Composes two poses.
///
/// lhs * rhs transforms by rhs, then by lhs. If rhs is a pose in lhs's frame,
/// the result is that pose in lhs's parent frame.
///
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return The composed pose.
template <typename Scalar>
Pose3<Scalar> operator*(const Pose3<Scalar>& lhs, const Pose3<Scalar>& rhs) {
  return Pose3{lhs * rhs.translation(), lhs.rotation() * rhs.rotation()};
}

/// Equality operator that returns an equality constraint for two poses.
///
/// The constraint is that the translations are equal and the rotations are
/// equal. See Rotation3's operator==.
///
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
/// @return The equality constraint.
template <typename Scalar>
EqualityConstraints<Scalar> operator==(const Pose3<Scalar>& lhs,
                                       const Pose3<Scalar>& rhs) {
  return {lhs.translation() == rhs.translation(),
          lhs.rotation() == rhs.rotation()};
}

template <typename Scalar>
Pose3<Scalar> Twist3<Scalar>::exp() const {
  // With θ = ‖ω‖ for the angular part ω, and Ω = the cross product matrix of ω,
  // the translation is Vv, where
  //
  //   V = I + (1 − cos θ)/θ² Ω + (θ − sin θ)/θ³ Ω²
  //
  // See equation (76) of [7].
  const auto& v = m_linear;
  const auto& ω = m_angular;
  Real<Scalar> θ_sq = ω.squared_norm();
  RealVector<Scalar> ω_v = cross(ω, v);

  return Pose3{
      v + detail::one_minus_cos_over_theta_sq(θ_sq) * ω_v +
          detail::theta_minus_sin_over_theta_cubed(θ_sq) * cross(ω, ω_v),
      Rotation3{ω}};
}

}  // namespace slp
