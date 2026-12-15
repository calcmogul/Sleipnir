// Copyright (c) Sleipnir contributors

#pragma once

#include <cmath>
#include <utility>

#include <Eigen/Core>

#include "sleipnir/autodiff/manifold/manifold_point.hpp"
#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/autodiff/pose2.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/autodiff/rotation2.hpp"
#include "sleipnir/autodiff/unit_vector.hpp"
#include "sleipnir/util/assert.hpp"

namespace slp {

template <typename Scalar>
class Problem;

/// A 2D line of autodiff expressions.
///
/// Lines are created by Problem::line2_decision_variable(), from constants, and
/// by transforming lines by poses. A line has no orientation, so a direction
/// and its negation describe the same line.
///
/// A line's tangent coordinates are the angle its direction rotates by, then
/// the change in its signed distance from the origin.
///
/// @tparam Scalar_ Scalar type.
template <typename Scalar_>
class Line2 : public ManifoldPoint<Scalar_> {
 public:
  /// Scalar type alias.
  using Scalar = Scalar_;

  /// Constructs a constant line through a point.
  ///
  /// @param point A point on the line.
  /// @param direction The line's direction, which is normalized.
  /// @pre direction has nonzero norm.
  Line2(const Eigen::Vector2<Scalar>& point,
        const Eigen::Vector2<Scalar>& direction)
      : m_rotation{angle_of(direction)},
        m_offset{offset_of(point, direction)} {}

  /// Returns the line's unit direction.
  ///
  /// @return The line's unit direction.
  UnitVector<Scalar> direction() const {
    return m_rotation * UnitVector<Scalar>{Eigen::Vector2<Scalar>::UnitX()};
  }

  /// Returns the line's closest point to the origin.
  ///
  /// @return The line's closest point to the origin.
  RealVector<Scalar> closest_point_to_origin() const {
    return {{-m_offset * m_rotation.sin()}, {m_offset * m_rotation.cos()}};
  }

  /// Returns a point's signed distance from the line.
  ///
  /// The distance is positive to the left of direction() and negative to its
  /// right.
  ///
  /// @param point The point.
  /// @pre point has 2 rows.
  /// @return The point's signed distance from the line.
  Real<Scalar> signed_distance(const RealVector<Scalar>& point) const {
    slp_assert(point.rows() == 2);

    // The line is the points p with n · p = ρ, where n = (−sin θ, cos θ) is
    // its direction rotated by 90° and ρ is its offset
    return -m_rotation.sin() * point[0] + m_rotation.cos() * point[1] -
           m_offset;
  }

  /// Returns a point's distance from the line.
  ///
  /// The distance isn't differentiable on the line. For constraints and costs
  /// that can reach zero distance, use signed_distance().
  ///
  /// @param point The point.
  /// @pre point has 2 rows.
  /// @return The point's distance from the line.
  Real<Scalar> distance(const RealVector<Scalar>& point) const {
    return abs(signed_distance(point));
  }

  /// Sets the line's value.
  ///
  /// @param point A point on the line.
  /// @param direction The line's direction.
  /// @pre direction has nonzero norm.
  void set_value(const Eigen::Vector2<Scalar>& point,
                 const Eigen::Vector2<Scalar>& direction) {
    m_rotation.set_value(angle_of(direction));
    m_offset.set_value(offset_of(point, direction));
  }

  RealVector<Scalar> tangent_displacement() const override {
    const Scalar offset = Real<Scalar>{m_offset}.value();
    return block<Scalar>({{m_rotation.tangent_displacement()},
                          {RealVector<Scalar>{m_offset - offset}}});
  }

  RealVector<Scalar> tangent_variables() const override {
    return block<Scalar>(
        {{m_rotation.tangent_variables()}, {RealVector<Scalar>{m_offset}}});
  }

 private:
  // Problem::line2_decision_variable() wraps its rotation and offset
  friend class Problem<Scalar>;

  // A transformed line is wrapped from its transformed rotation and offset
  template <typename S>
  friend Line2<S> operator*(const Pose2<S>& lhs, const Line2<S>& rhs);

  // Equality compares the rotations and offsets
  template <typename S>
  friend EqualityConstraints<S> operator==(const Line2<S>& lhs,
                                           const Line2<S>& rhs);

  Rotation2<Scalar> m_rotation;
  Real<Scalar> m_offset;

  Line2(Rotation2<Scalar> rotation, Real<Scalar> offset)
      : m_rotation{std::move(rotation)}, m_offset{std::move(offset)} {}

  /// Returns the angle of a direction.
  ///
  /// @param direction The direction.
  /// @pre direction has nonzero norm.
  /// @return The angle in radians.
  static Scalar angle_of(const Eigen::Vector2<Scalar>& direction) {
    using std::atan2;

    slp_assert(direction.norm() > Scalar(0));
    return atan2(direction.y(), direction.x());
  }

  /// Returns the signed offset of the line through a point with a direction.
  ///
  /// The offset is the point's component along the direction rotated by 90°.
  ///
  /// @param point A point on the line.
  /// @param direction The line's direction.
  /// @pre direction has nonzero norm.
  /// @return The signed offset.
  static Scalar offset_of(const Eigen::Vector2<Scalar>& point,
                          const Eigen::Vector2<Scalar>& direction) {
    Eigen::Vector2<Scalar> d = direction.normalized();
    return d.x() * point.y() - d.y() * point.x();
  }
};

template <typename Derived1, typename Derived2>
Line2(const Eigen::MatrixBase<Derived1>&, const Eigen::MatrixBase<Derived2>&)
    -> Line2<typename Derived1::Scalar>;

/// Transforms a 2D line.
///
/// The result contains the transformed points of the line.
///
/// @param lhs The pose.
/// @param rhs The line.
/// @return The transformed line.
template <typename Scalar>
Line2<Scalar> operator*(const Pose2<Scalar>& lhs, const Line2<Scalar>& rhs) {
  // The rotated line's offset changes by the translation's component along
  // its y-axis
  Rotation2<Scalar> rotation = lhs.rotation() * rhs.m_rotation;
  const auto& t = lhs.translation();
  Real<Scalar> offset =
      rhs.m_offset - rotation.sin() * t[0] + rotation.cos() * t[1];
  return Line2{std::move(rotation), std::move(offset)};
}

/// Equality operator that returns an equality constraint for two lines.
///
/// The constraint is two equations in rhs's frame: lhs's direction has no
/// component along rhs's y-axis, and neither does the difference of the lines'
/// closest points to the origin. Its only solutions are equal lines, with
/// either sign of direction.
///
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
/// @return The equality constraint.
template <typename Scalar>
EqualityConstraints<Scalar> operator==(const Line2<Scalar>& lhs,
                                       const Line2<Scalar>& rhs) {
  // With r = lhs's rotation relative to rhs's, lhs's direction in rhs's frame
  // is (cos r, sin r), and its closest point is ρ₁(−sin r, cos r)
  Rotation2<Scalar> r = lhs.m_rotation.relative_to(rhs.m_rotation);
  return RealVector<Scalar>{
             {r.sin()}, {lhs.m_offset * r.cos() - rhs.m_offset}} == Scalar(0);
}

}  // namespace slp
