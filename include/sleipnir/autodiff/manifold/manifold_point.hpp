// Copyright (c) Sleipnir contributors

#pragma once

#include "sleipnir/autodiff/detail/sleipnir_base.hpp"
#include "sleipnir/autodiff/matrix.hpp"

namespace slp {

/// Base class for points on manifolds, like unit vectors, rotations, poses,
/// similarity transforms, and lines.
///
/// A manifold is a set that looks flat up close, like the surface of a sphere.
/// The tangent space at a point's current value X̄ is the flat space that
/// approximates the manifold there. For a sphere, it's the plane that touches
/// the sphere at X̄. A small move away from X̄ is a vector in the tangent space
/// with one entry per degree of freedom: two for a point on a sphere and three
/// for a 3D rotation.
///
/// Derivatives are defined in terms of small moves, so they use these vectors.
/// The derivative of a point X with respect to a point Y is a matrix that maps
/// a small move of Y to the resulting small move of X. Computing it takes one
/// map in each direction between the manifold and the tangent space.
///
/// For the input Y, a retraction R turns a vector p into a point: Y = R(p),
/// where R(0) = Ȳ. tangent_variables() returns p. Only decision variables and
/// parameters have a p, because they're defined as R(p).
///
/// For the output X, a chart φ turns a point into a vector: ξ = φ(X), where
/// φ(X̄) = 0. tangent_displacement() returns ξ. Every point has a ξ, because ξ
/// is computed from the point itself.
///
/// The derivative is the Jacobian ∂ξ/∂p. For example, let A and B be 3D
/// rotation decision variables and X = AB. X has no p of its own, but its ξ
/// depends on the p of A and the p of B. The derivative of X with respect to A
/// is Bᵀ, and the derivative of X with respect to B is the identity matrix.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class ManifoldPoint : public detail::SleipnirBase {
 public:
  virtual ~ManifoldPoint() = default;

  /// Returns this point's displacement ξ = φ(X) from its current value, as a
  /// vector in the tangent space there.
  ///
  /// It's an expression of the variables the point depends on, and it's zero at
  /// the current value. Differentiate it to get the point's derivative.
  ///
  /// @return The displacement.
  virtual RealVector<Scalar> tangent_displacement() const = 0;

  /// Returns the tangent variables p that move this point along its manifold.
  ///
  /// Differentiate with respect to them to get a derivative with respect to
  /// this point. Translations and log scales are their own tangent variables.
  ///
  /// @pre The point is a decision variable or parameter.
  /// @return The tangent variables.
  virtual RealVector<Scalar> tangent_variables() const = 0;
};

}  // namespace slp
