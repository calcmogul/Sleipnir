// Copyright (c) Sleipnir contributors

#pragma once

#include <chrono>
#include <tuple>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/pose3.hpp>
#include <sleipnir/autodiff/twist3.hpp>

#include "rk4.hpp"

template <typename Scalar>
class QuadrotorUtil {
 public:
  // Mellinger, D. and Kumar, V. "Minimum Snap Trajectory Generation and Control
  // for Quadrotors", 2011. https://doi.org/10.1109/ICRA.2011.5980409
  //
  // The world frame's z-axis points up. The body frame's origin is the center
  // of mass. Rotors 1 to 4 are on its +x, +y, −x, and −y axes, and they thrust
  // along its z-axis e_z.
  //
  // p = position in the world frame
  // R = rotation from the body frame to the world frame
  // v = linear velocity in the body frame
  // ω = angular velocity in the body frame
  // u = [u₁, u₂, u₃, u₄]ᵀ, the thrust of each rotor
  //
  // Let F be the net thrust and τ be the torque in the body frame. Equation (2)
  // gives them in terms of rotor speeds. Let c = k_M/k_F, the drag torque per
  // unit of thrust. Since uᵢ = k_F ωᵢ² and the drag torque is k_M ωᵢ² = cuᵢ,
  //
  // F = [1  1  1  1]u
  //
  //     [ 0   L  0  −L]
  // τ = [−L   0  L   0]u
  //     [ c  −c  c  −c]
  //
  // Equation (3) is Newton's second law in the world frame.
  //
  // mp̈ = −mge_z + FRe_z
  //
  // Write it in terms of v. Since ṗ = Rv and Ṙ = R[ω]ₓ,
  //
  // p̈ = Rv̇ + Ṙv
  // p̈ = R(v̇ + ω × v)
  // mR(v̇ + ω × v) = −mge_z + FRe_z
  // v̇ = F/m e_z − gRᵀe_z − ω × v
  //
  // Equation (4) is Euler's equation in the body frame, where J is the moment
  // of inertia.
  //
  // ω̇ = J⁻¹(τ − ω × Jω)

  static constexpr Scalar m{0.5};  // Mass (kg)
  static constexpr Scalar L{
      0.17};  // Distance from rotors to center of mass (m)
  static constexpr Scalar c{0.016};  // Rotor drag torque per unit of thrust (m)
  static constexpr Scalar g{9.806};  // Acceleration due to gravity (m/s²)

  // Moment of inertia (kg-m²)
  static constexpr Eigen::Matrix3<Scalar> J{
      {Scalar(0.005), Scalar(0), Scalar(0)},
      {Scalar(0), Scalar(0.006), Scalar(0)},
      {Scalar(0), Scalar(0), Scalar(0.009)}};
  static constexpr Eigen::Matrix3<Scalar> J_inv{
      {Scalar(1) / Scalar(0.005), Scalar(0), Scalar(0)},
      {Scalar(0), Scalar(1) / Scalar(0.006), Scalar(0)},
      {Scalar(0), Scalar(0), Scalar(1) / Scalar(0.009)}};

  // F = B_F u
  static constexpr Eigen::RowVector4<Scalar> B_F{Scalar(1), Scalar(1),
                                                 Scalar(1), Scalar(1)};

  // τ = B_τ u
  static constexpr Eigen::Matrix<Scalar, 3, 4> B_τ{
      {Scalar(0), L, Scalar(0), -L},
      {-L, Scalar(0), L, Scalar(0)},
      {c, -c, c, -c}};

  static constexpr Scalar hover_thrust = m * g / Scalar(4);  // N

  // x = {pose (p, R), velocity (v, ω)}
  using State = std::tuple<slp::Pose3<Scalar>, slp::Twist3<Scalar>>;

  // ẋ = {(v, ω), (v̇, ω̇)}
  static std::tuple<slp::Twist3<Scalar>, slp::Twist3<Scalar>> dynamics(
      const State& x, const slp::RealVector<Scalar>& u) {
    const auto& [pose, velocity] = x;
    const auto& R = pose.rotation();
    const auto& v = velocity.linear();
    const auto& ω = velocity.angular();
    const Eigen::Vector3<Scalar> e_z = Eigen::Vector3<Scalar>::UnitZ();

    // v̇ = F/m e_z − gRᵀe_z − ω × v
    slp::RealVector<Scalar> v_dot =
        e_z * (B_F / m * u) - g * (R.inverse() * e_z) - cross(ω, v);

    // ω̇ = J⁻¹(τ − ω × Jω)
    slp::RealVector<Scalar> ω_dot = J_inv * (B_τ * u - cross(ω, J * ω));

    return {velocity, slp::Twist3{v_dot, ω_dot}};
  }

  // Integrates the dynamics from x for dt with many small timesteps. It stores
  // the rotation as a quaternion in a plain vector, so it's independent of
  // slp::rk4().
  static State simulate(const State& x, const Eigen::Vector4<Scalar>& u,
                        Scalar dt) {
    auto [pose, velocity] = x;

    Eigen::Vector<Scalar, 13> y;
    y << pose.translation().value(),
        pose.rotation().value().coeffsScalarFirst(), velocity.linear().value(),
        velocity.angular().value();

    constexpr int steps = 100;
    for (int i = 0; i < steps; ++i) {
      y = rk4(dynamics_scalar, y, u,
              std::chrono::duration<Scalar>{dt / Scalar(steps)});
    }

    return {
        slp::Pose3<Scalar>{Eigen::Vector3<Scalar>{y.template segment<3>(0)},
                           Eigen::Quaternion<Scalar>{y[3], y[4], y[5], y[6]}},
        slp::Twist3<Scalar>{Eigen::Vector3<Scalar>{y.template segment<3>(7)},
                            Eigen::Vector3<Scalar>{y.template segment<3>(10)}}};
  }

  // Returns the largest entry of the difference between two states
  static Scalar distance(const State& a, const State& b) {
    auto pose = std::get<0>(a).relative_to(std::get<0>(b)).log();
    auto velocity = std::get<1>(a) - std::get<1>(b);

    Eigen::Vector<Scalar, 12> error;
    error << pose.linear().value(), pose.angular().value(),
        velocity.linear().value(), velocity.angular().value();
    return error.template lpNorm<Eigen::Infinity>();
  }

 private:
  // x = [p, q, v, ω]ᵀ, where q is the quaternion (w, x, y, z) of R
  static Eigen::Vector<Scalar, 13> dynamics_scalar(
      const Eigen::Vector<Scalar, 13>& x, const Eigen::Vector4<Scalar>& u) {
    const Eigen::Quaternion<Scalar> q{x[3], x[4], x[5], x[6]};
    const Eigen::Vector3<Scalar> v = x.template segment<3>(7);
    const Eigen::Vector3<Scalar> ω = x.template segment<3>(10);
    const Eigen::Vector3<Scalar> e_z = Eigen::Vector3<Scalar>::UnitZ();

    Eigen::Vector<Scalar, 13> xdot;

    // ṗ = Rv
    xdot.template segment<3>(0) = q * v;

    // q̇ = 1/2 q ⊗ (0, ω)
    xdot.template segment<4>(3) =
        Scalar(0.5) *
        (q * Eigen::Quaternion<Scalar>{Scalar(0), ω[0], ω[1], ω[2]})
            .coeffsScalarFirst();

    // v̇ = F/m e_z − gRᵀe_z − ω × v
    xdot.template segment<3>(7) =
        B_F.dot(u) / m * e_z - g * (q.conjugate() * e_z) - ω.cross(v);

    // ω̇ = J⁻¹(τ − ω × Jω)
    xdot.template segment<3>(10) = J_inv * (B_τ * u - ω.cross(J * ω));

    return xdot;
  }
};
