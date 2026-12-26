// Copyright (c) Sleipnir contributors

#pragma once

#include <type_traits>

#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/optimization/control/detail/state_components.hpp"
#include "sleipnir/util/concepts.hpp"

// See docs/algorithms.md#Works_cited for citation definitions.

namespace slp {

/// Integrates the dynamics dx/dt = f(x, u) over a timestep with 4th-order
/// Runge-Kutta.
///
/// The state can be a scalar, vector, rotation, pose, twist, or tuple of them.
/// f returns the state's derivative, which is a tuple if the state is. The
/// derivative of each type is:
///
/// <ul>
///   <li>Scalar, vector, or twist: the same type</li>
///   <li>Rotation2: the angular velocity in rad/s</li>
///   <li>Rotation3: the angular velocity in rad/s in the rotation's own frame,
///     as a 3x1 vector</li>
///   <li>Pose2: the velocity in the pose's own frame, as a Twist2</li>
///   <li>Pose3: the velocity in the pose's own frame, as a Twist3</li>
/// </ul>
///
/// For a position and velocity in the world frame, use a vector and a rotation
/// instead of a pose.
///
/// @param f The dynamics f(x, u).
/// @param x The state at the start of the timestep.
/// @param u The input, which is held constant over the timestep.
/// @param dt The timestep in seconds.
/// @return The state at the end of the timestep.
template <typename F, typename State, typename Input, RealScalarLike Time>
auto rk4(F&& f, const State& x, const Input& u, const Time& dt) {
  // This is a Runge-Kutta-Munthe-Kaas method. The commutators keep it 4th-order
  // for states whose displacements don't commute, like 3D rotations. For other
  // states, it's the classical Runge-Kutta method.
  //
  // See the method after equation (16) of [6]. The commutators have the
  // opposite sign here because displacements are applied on the right instead
  // of the left.
  const Real h{dt};
  using Scalar = typename std::decay_t<decltype(h)>::Scalar;
  using Components = detail::StateComponents<State>;

  // Returns x ⊕ (k + c[a, b]), where [a, b] is the commutator of a and b
  auto displace_corrected = [](const auto& x, const auto& k, const auto& c,
                               const auto& a, const auto& b) {
    if constexpr (requires { detail::commutator(x, a, b); }) {
      return detail::displace(x, k + c * detail::commutator(x, a, b));
    } else {
      return detail::displace(x, k);
    }
  };

  const auto k1 = f(x, u);
  const auto k2 = f(Components::map(
                        [&](const auto& x, const auto& k1) {
                          return detail::displace(x, k1 * (h / Scalar(2)));
                        },
                        x, k1),
                    u);
  const auto k3 = f(Components::map(
                        [&](const auto& x, const auto& k1, const auto& k2) {
                          return displace_corrected(x, k2 * (h / Scalar(2)),
                                                    h * h / Scalar(8), k1, k2);
                        },
                        x, k1, k2),
                    u);
  const auto k4 = f(Components::map(
                        [&](const auto& x, const auto& k3) {
                          return detail::displace(x, k3 * h);
                        },
                        x, k3),
                    u);

  return Components::map(
      [&](const auto& x, const auto& k1, const auto& k2, const auto& k3,
          const auto& k4) {
        return displace_corrected(
            x, (k1 + k2 * Scalar(2) + k3 * Scalar(2) + k4) * (h / Scalar(6)),
            h * h / Scalar(12), k1, k4);
      },
      x, k1, k2, k3, k4);
}

}  // namespace slp
