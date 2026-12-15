// Copyright (c) Sleipnir contributors

#pragma once

#include <optional>
#include <utility>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "sleipnir/autodiff/manifold/direction_frame_manifold.hpp"
#include "sleipnir/autodiff/manifold/manifold_point.hpp"
#include "sleipnir/autodiff/manifold/manifold_variable.hpp"
#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/autodiff/pose3.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/autodiff/rotation3.hpp"
#include "sleipnir/autodiff/unit_vector.hpp"
#include "sleipnir/util/assert.hpp"

namespace slp {

template <typename Scalar>
class Problem;

/// A 3D line of autodiff expressions.
///
/// Lines are created by Problem::line3_decision_variable(), from constants, and
/// by transforming lines by poses. A line has no orientation, so a direction
/// and its negation describe the same line.
///
/// A line's tangent coordinates are in an orthonormal basis of the plane
/// orthogonal to its direction. They're the angles its direction tilts by about
/// the basis vectors, then the components of its closest point's movement along
/// them. The basis isn't unique, so for derivatives in x, y, and z, use
/// direction() and closest_point_to_origin() instead.
///
/// @tparam Scalar_ Scalar type.
template <typename Scalar_>
class Line3 : public ManifoldPoint<Scalar_> {
 public:
  /// Scalar type alias.
  using Scalar = Scalar_;

  /// Constructs a constant line through a point.
  ///
  /// @param point A point on the line.
  /// @param direction The line's direction, which is normalized.
  /// @pre direction has nonzero norm.
  Line3(const Eigen::Vector3<Scalar>& point,
        const Eigen::Vector3<Scalar>& direction)
      : m_rotation{frame_of(direction)},
        m_offset{offset_of(point, direction)} {}

  /// Returns the line's unit direction.
  ///
  /// @return The line's unit direction.
  UnitVector<Scalar> direction() const {
    return m_rotation * UnitVector<Scalar>{Eigen::Vector3<Scalar>::UnitZ()};
  }

  /// Returns the line's closest point to the origin.
  ///
  /// @return The line's closest point to the origin.
  RealVector<Scalar> closest_point_to_origin() const {
    return m_rotation * RealVector<Scalar>{{m_offset[0]}, {m_offset[1]}, {0}};
  }

  /// Returns the line's moment p × d, where p is any point on the line and d is
  /// its unit direction.
  ///
  /// This is the moment about the origin of a unit force acting along the line.
  /// It's normal to the plane through the line and the origin, so it's
  /// orthogonal to every point on the line. Its norm is the line's distance
  /// from the origin.
  ///
  /// @return The line's moment.
  RealVector<Scalar> moment() const {
    // (a, b, 0) × (0, 0, 1) = (b, −a, 0)
    return m_rotation * RealVector<Scalar>{{m_offset[1]}, {-m_offset[0]}, {0}};
  }

  /// Returns a point's distance from the line.
  ///
  /// The distance isn't differentiable on the line.
  ///
  /// @param point The point.
  /// @pre point has 3 rows.
  /// @return The point's distance from the line.
  Real<Scalar> distance(const RealVector<Scalar>& point) const {
    slp_assert(point.rows() == 3);

    // In the line's frame, the line is the points (a, b, z) for offset (a, b)
    RealVector<Scalar> p = m_rotation.inverse() * point;
    return RealVector<Scalar>{{p[0] - m_offset[0]}, {p[1] - m_offset[1]}}
        .norm();
  }

  /// Sets the line's value.
  ///
  /// @param point A point on the line.
  /// @param direction The line's direction.
  /// @pre direction has nonzero norm.
  void set_value(const Eigen::Vector3<Scalar>& point,
                 const Eigen::Vector3<Scalar>& direction) {
    Eigen::Quaternion<Scalar> q = frame_of(direction);
    if (m_frame) {
      m_frame->set_value(Eigen::Vector4<Scalar>{q.w(), q.x(), q.y(), q.z()});
    } else {
      m_rotation.set_value(q);
    }
    m_offset.set_value(offset_of(point, direction));
  }

  RealVector<Scalar> tangent_displacement() const override {
    // Let r be the direction frame relative to its current value. A small
    // rotation vector φ moves e_z to (φ₁, −φ₀, 1), so the direction's tilt is
    // (−d₁, d₀) for d = re_z.
    //
    // Transforming a line can also spin its frame about the direction. That
    // doesn't move the line, so the offset's displacement is the closest
    // point's instead of the change in m_offset.
    const auto r = m_rotation.relative_to(
        Rotation3<Scalar>{Rotation3<Scalar>{m_rotation}.value()});
    const Eigen::VectorX<Scalar> offset = RealVector<Scalar>{m_offset}.value();
    RealVector<Scalar> d = r * RealVector<Scalar>{{0}, {0}, {1}};
    RealVector<Scalar> p =
        r * RealVector<Scalar>{{m_offset[0]}, {m_offset[1]}, {0}};
    return RealVector<Scalar>{
        {-d[1]}, {d[0]}, {p[0] - offset[0]}, {p[1] - offset[1]}};
  }

  RealVector<Scalar> tangent_variables() const override {
    slp_assert(m_frame);
    return block<Scalar>({{m_frame->tangent_variables()}, {m_offset}});
  }

 private:
  // Problem::line3_decision_variable() and Problem::line3_parameter() construct
  // lines from a direction frame and an offset
  friend class Problem<Scalar>;

  // A transformed line is wrapped from its transformed rotation and offset
  template <typename S>
  friend Line3<S> operator*(const Pose3<S>& lhs, const Line3<S>& rhs);

  // Equality compares the rotations and offsets
  template <typename S>
  friend EqualityConstraints<S> operator==(const Line3<S>& lhs,
                                           const Line3<S>& rhs);

  // The direction frame. If m_frame has a value, its components are copies of
  // m_frame's expressions.
  Rotation3<Scalar> m_rotation;
  RealVector<Scalar> m_offset;

  // The direction frame's decision variable or parameter, if the line is one
  std::optional<ManifoldVariable<DirectionFrameManifold<Scalar>>> m_frame;

  Line3(Rotation3<Scalar> rotation, RealVector<Scalar> offset)
      : m_rotation{std::move(rotation)}, m_offset{std::move(offset)} {}

  Line3(ManifoldVariable<DirectionFrameManifold<Scalar>> frame,
        RealVector<Scalar> offset)
      : m_rotation{frame.expression()[0], frame.expression()[1],
                   frame.expression()[2], frame.expression()[3]},
        m_offset{std::move(offset)},
        m_frame{std::move(frame)} {}

  /// Returns a rotation whose z-axis is a direction.
  ///
  /// @param direction The direction.
  /// @pre direction has nonzero norm.
  /// @return The rotation.
  static Eigen::Quaternion<Scalar> frame_of(
      const Eigen::Vector3<Scalar>& direction) {
    slp_assert(direction.norm() > Scalar(0));
    return Eigen::Quaternion<Scalar>::FromTwoVectors(
        Eigen::Vector3<Scalar>::UnitZ(), direction);
  }

  /// Returns the offset of the line through a point with a direction.
  ///
  /// The offset is the point's x and y components in frame_of(direction).
  ///
  /// @param point A point on the line.
  /// @param direction The line's direction.
  /// @pre direction has nonzero norm.
  /// @return The offset.
  static Eigen::Vector2<Scalar> offset_of(
      const Eigen::Vector3<Scalar>& point,
      const Eigen::Vector3<Scalar>& direction) {
    return (frame_of(direction).conjugate() * point).template head<2>();
  }
};

template <typename Derived1, typename Derived2>
Line3(const Eigen::MatrixBase<Derived1>&, const Eigen::MatrixBase<Derived2>&)
    -> Line3<typename Derived1::Scalar>;

/// Transforms a 3D line.
///
/// The result contains the transformed points of the line.
///
/// @param lhs The pose.
/// @param rhs The line.
/// @return The transformed line.
template <typename Scalar>
Line3<Scalar> operator*(const Pose3<Scalar>& lhs, const Line3<Scalar>& rhs) {
  // The rotated line's offset changes by the translation's components along
  // its x- and y-axes
  Rotation3<Scalar> rotation = lhs.rotation() * rhs.m_rotation;
  RealVector<Scalar> t = rotation.inverse() * lhs.translation();
  return Line3{
      std::move(rotation),
      RealVector<Scalar>{{rhs.m_offset[0] + t[0]}, {rhs.m_offset[1] + t[1]}}};
}

/// Equality operator that returns an equality constraint for two lines.
///
/// The constraint is four equations in rhs's frame: lhs's direction has no
/// components along rhs's x- and y-axes, and neither does the difference of
/// the lines' closest points to the origin. Its only solutions are equal lines,
/// with either sign of direction.
///
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
/// @return The equality constraint.
template <typename Scalar>
EqualityConstraints<Scalar> operator==(const Line3<Scalar>& lhs,
                                       const Line3<Scalar>& rhs) {
  // With r = lhs's rotation relative to rhs's, lhs's direction in rhs's frame
  // is r's z-axis, and its closest point is r(a₁, b₁, 0)
  Rotation3<Scalar> r = lhs.m_rotation.relative_to(rhs.m_rotation);
  RealVector<Scalar> d = r * RealVector<Scalar>{{0}, {0}, {1}};
  RealVector<Scalar> p =
      r * RealVector<Scalar>{{lhs.m_offset[0]}, {lhs.m_offset[1]}, {0}};
  return RealVector<Scalar>{{d[0]},
                            {d[1]},
                            {p[0] - rhs.m_offset[0]},
                            {p[1] - rhs.m_offset[1]}} == Scalar(0);
}

}  // namespace slp
