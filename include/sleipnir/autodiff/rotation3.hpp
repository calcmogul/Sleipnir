// Copyright (c) Sleipnir contributors

#pragma once

#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "sleipnir/autodiff/detail/trig_series.hpp"
#include "sleipnir/autodiff/manifold/manifold_point.hpp"
#include "sleipnir/autodiff/manifold/manifold_variable.hpp"
#include "sleipnir/autodiff/manifold/so3_manifold.hpp"
#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/autodiff/unit_vector.hpp"
#include "sleipnir/util/assert.hpp"

// See docs/algorithms.md#Works_cited for citation definitions.

namespace slp {

template <typename Scalar>
class Line3;

/// A 3D rotation of autodiff expressions.
///
/// The rotation is stored as a unit quaternion with components ordered
/// (w, x, y, z), where w is the scalar part.
///
/// Rotations are created by Problem::rotation3_decision_variable(), which keeps
/// them unit-length during the solve, from constant Eigen quaternions, and by
/// composition and inversion.
///
/// q and −q represent the same rotation.
///
/// A rotation's tangent coordinates are a rotation vector in its own frame.
///
/// @tparam Scalar_ Scalar type.
template <typename Scalar_>
class Rotation3 : public ManifoldPoint<Scalar_> {
 public:
  /// Scalar type alias.
  using Scalar = Scalar_;

  /// Constructs a constant rotation from a quaternion, which is normalized.
  ///
  /// @param q The value.
  /// @pre q has nonzero norm.
  explicit Rotation3(const Eigen::Quaternion<Scalar>& q)
      : Rotation3{Real{q.w() / q.norm()}, Real{q.x() / q.norm()},
                  Real{q.y() / q.norm()}, Real{q.z() / q.norm()}} {
    slp_assert(q.norm() > Scalar(0));
  }

  /// Constructs a rotation from a rotation vector
  /// (axis times angle in radians).
  ///
  /// This is the inverse of to_vector() for angles in [0, π]. It's the
  /// exponential map of SO(3). Its value and derivatives are accurate for all
  /// rotation vectors, including zero.
  ///
  /// @param rvec The rotation vector. Must be 3x1.
  explicit Rotation3(const RealVector<Scalar>& rvec)
      : Rotation3{from_rotation_vector(rvec)} {}

  /// Constructs a rotation of decision variables or parameters.
  ///
  /// @param variable The variable.
  explicit Rotation3(ManifoldVariable<SO3Manifold<Scalar>> variable)
      : m_w{variable.expression()[0]},
        m_x{variable.expression()[1]},
        m_y{variable.expression()[2]},
        m_z{variable.expression()[3]},
        m_variable{std::move(variable)} {}

  /// Returns the scalar component w.
  ///
  /// @return The scalar component w.
  const Real<Scalar>& w() const { return m_w; }

  /// Returns the vector component x.
  ///
  /// @return The vector component x.
  const Real<Scalar>& x() const { return m_x; }

  /// Returns the vector component y.
  ///
  /// @return The vector component y.
  const Real<Scalar>& y() const { return m_y; }

  /// Returns the vector component z.
  ///
  /// @return The vector component z.
  const Real<Scalar>& z() const { return m_z; }

  /// Returns the rotation's value as a unit quaternion.
  ///
  /// @return The quaternion's value.
  Eigen::Quaternion<Scalar> value() {
    return Eigen::Quaternion<Scalar>{m_w.value(), m_x.value(), m_y.value(),
                                     m_z.value()};
  }

  /// Sets the rotation's value to a quaternion, which is normalized.
  ///
  /// @param q The value.
  /// @pre q has nonzero norm.
  void set_value(const Eigen::Quaternion<Scalar>& q) {
    Eigen::Vector4<Scalar> values{q.w(), q.x(), q.y(), q.z()};

    if (m_variable) {
      m_variable->set_value(values);
    } else {
      Scalar norm = q.norm();
      slp_assert(norm > Scalar(0));
      m_w.set_value(values[0] / norm);
      m_x.set_value(values[1] / norm);
      m_y.set_value(values[2] / norm);
      m_z.set_value(values[3] / norm);
    }
  }

  /// Returns the inverse rotation.
  ///
  /// For a unit quaternion, this is the conjugate.
  ///
  /// @return The inverse rotation.
  Rotation3 inverse() const { return Rotation3{m_w, -m_x, -m_y, -m_z}; }

  /// Returns this rotation relative to another rotation.
  ///
  /// The result is the rotation that takes the other rotation to this one in
  /// the other rotation's frame, other⁻¹ * this. Its to_vector() is the
  /// rotation vector from the other rotation to this one.
  ///
  /// @param other The rotation this one is expressed relative to.
  /// @return This rotation relative to the other rotation.
  Rotation3 relative_to(const Rotation3& other) const {
    return other.inverse() * *this;
  }

  /// Returns the 3x3 rotation matrix.
  ///
  /// @return The 3x3 rotation matrix.
  RealMatrix<Scalar> to_matrix() const {
    const auto& [w, x, y, z] = components();

    return {
        {Scalar(1) - Scalar(2) * (y * y + z * z), Scalar(2) * (x * y - w * z),
         Scalar(2) * (x * z + w * y)},
        {Scalar(2) * (x * y + w * z), Scalar(1) - Scalar(2) * (x * x + z * z),
         Scalar(2) * (y * z - w * x)},
        {Scalar(2) * (x * z - w * y), Scalar(2) * (y * z + w * x),
         Scalar(1) - Scalar(2) * (x * x + y * y)}};
  }

  /// Returns the rotation vector (axis times angle in radians).
  ///
  /// The angle is in [0, π]. The rotation vector is discontinuous at π, where
  /// the axis flips, so it's meant for rotations well below π, like residuals
  /// between nearby rotations. Its value, gradient, and Hessian are accurate
  /// near the identity.
  ///
  /// @return The rotation vector.
  RealVector<Scalar> to_vector() const {
    // Use the hemisphere w ≥ 0 so the angle is in [0, π]
    Real<Scalar> sign =
        if_else(m_w >= Scalar(0), Real{Scalar(1)}, Real{Scalar(-1)});
    Real<Scalar> w = sign * m_w;
    Real<Scalar> x = sign * m_x;
    Real<Scalar> y = sign * m_y;
    Real<Scalar> z = sign * m_z;

    // For q = (w, u) with n = ‖u‖, the rotation vector is 2 atan2(n, w)/n u
    //
    // See equation (133) of [4].
    Real<Scalar> k =
        Scalar(2) * detail::atan2_over_norm(x * x + y * y + z * z, w);

    return {{k * x}, {k * y}, {k * z}};
  }

  RealVector<Scalar> tangent_displacement() const override {
    // Twice the vector part of the quaternion relative to the current value
    // matches the rotation vector to first order
    const auto relative = relative_to(Rotation3{Rotation3{*this}.value()});
    return RealVector<Scalar>{{Scalar(2) * relative.x()},
                              {Scalar(2) * relative.y()},
                              {Scalar(2) * relative.z()}};
  }

  RealVector<Scalar> tangent_variables() const override {
    slp_assert(m_variable);
    return m_variable->tangent_variables();
  }

 private:
  // Line3 wraps its direction frame's unit quaternion without normalizing
  friend class Line3<Scalar>;

  // The Hamilton product of unit quaternions is unit-length, so it's wrapped
  // without normalizing
  template <typename S>
  friend Rotation3<S> operator*(const Rotation3<S>& lhs,
                                const Rotation3<S>& rhs);

  // The components. If m_variable has a value, they're copies of its
  // expressions. They're stored separately because constants and results of
  // operations have components but no m_variable.
  Real<Scalar> m_w;
  Real<Scalar> m_x;
  Real<Scalar> m_y;
  Real<Scalar> m_z;

  // The decision variable or parameter, if the rotation is one
  std::optional<ManifoldVariable<SO3Manifold<Scalar>>> m_variable;

  Rotation3(Real<Scalar> w, Real<Scalar> x, Real<Scalar> y, Real<Scalar> z)
      : m_w{std::move(w)},
        m_x{std::move(x)},
        m_y{std::move(y)},
        m_z{std::move(z)} {}

  static Rotation3 from_rotation_vector(const RealVector<Scalar>& rvec) {
    slp_assert(rvec.rows() == 3);

    // For θ = ‖φ‖, the quaternion is (cos(θ/2), sin(θ/2)/θ φ). These are
    // functions of (θ/2)² = φᵀφ/4.
    Real<Scalar> half_angle_sq = rvec.squared_norm() / Scalar(4);
    Real<Scalar> k = Scalar(0.5) * detail::sin_over_theta(half_angle_sq);
    return Rotation3{detail::cos_of_sqrt(half_angle_sq), k * rvec[0],
                     k * rvec[1], k * rvec[2]};
  }

  std::tuple<const Real<Scalar>&, const Real<Scalar>&, const Real<Scalar>&,
             const Real<Scalar>&>
  components() const {
    return {m_w, m_x, m_y, m_z};
  }
};

/// Composes two rotations with the Hamilton product.
///
/// lhs * rhs rotates by rhs, then by lhs.
///
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return The composed rotation.
template <typename Scalar>
Rotation3<Scalar> operator*(const Rotation3<Scalar>& lhs,
                            const Rotation3<Scalar>& rhs) {
  const auto& [w1, x1, y1, z1] = lhs.components();
  const auto& [w2, x2, y2, z2] = rhs.components();

  return Rotation3{w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                   w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                   w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                   w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2};
}

/// Rotates a 3D vector.
///
/// @param lhs The rotation.
/// @param rhs The vector.
/// @pre rhs is 3D.
/// @return The rotated vector.
template <typename Scalar>
RealVector<Scalar> operator*(
    const Rotation3<Scalar>& lhs,
    const std::type_identity_t<RealVector<Scalar>>& rhs) {
  const auto& v = rhs;
  slp_assert(v.rows() == 3);

  const auto& w = lhs.w();
  const auto& x = lhs.x();
  const auto& y = lhs.y();
  const auto& z = lhs.z();

  // For a unit quaternion q = (w, u),
  //
  //   q (0, v) q* = v + w t + u × t
  //
  // where t = 2u × v.
  Real<Scalar> t_x = Scalar(2) * (y * v[2] - z * v[1]);
  Real<Scalar> t_y = Scalar(2) * (z * v[0] - x * v[2]);
  Real<Scalar> t_z = Scalar(2) * (x * v[1] - y * v[0]);

  return {{v[0] + w * t_x + (y * t_z - z * t_y)},
          {v[1] + w * t_y + (z * t_x - x * t_z)},
          {v[2] + w * t_z + (x * t_y - y * t_x)}};
}

/// Rotates a 3D unit vector.
///
/// @param lhs The rotation.
/// @param rhs The unit vector.
/// @pre rhs is 3D.
/// @return The rotated unit vector.
template <typename Scalar>
UnitVector<Scalar> operator*(const Rotation3<Scalar>& lhs,
                             const UnitVector<Scalar>& rhs) {
  return UnitVector<Scalar>{lhs * RealVector<Scalar>{rhs}};
}

/// Equality operator that returns an equality constraint for two rotations.
///
/// The constraint is that the rotation vector of lhs relative to rhs is zero.
/// Its only solution is lhs = rhs (as rotations, so q and −q are both
/// solutions), and it's well-conditioned for rotations up to π apart.
///
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
/// @return The equality constraint.
template <typename Scalar>
EqualityConstraints<Scalar> operator==(const Rotation3<Scalar>& lhs,
                                       const Rotation3<Scalar>& rhs) {
  return lhs.relative_to(rhs).to_vector() == Scalar(0);
}

}  // namespace slp
