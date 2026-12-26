import numpy as np
import numpy.typing as npt
from rk4 import rk4
from scipy.spatial.transform import Rotation
from sleipnir.autodiff import Pose3, RealMatrix, Twist3, cross

# Mellinger, D. and Kumar, V. "Minimum Snap Trajectory Generation and Control
# for Quadrotors", 2011. https://doi.org/10.1109/ICRA.2011.5980409
#
# The world frame's z-axis points up. The body frame's origin is the center of
# mass. Rotors 1 to 4 are on its +x, +y, −x, and −y axes, and they thrust along
# its z-axis e_z.
#
# p = position in the world frame
# R = rotation from the body frame to the world frame
# v = linear velocity in the body frame
# ω = angular velocity in the body frame
# u = [u₁, u₂, u₃, u₄]ᵀ, the thrust of each rotor
#
# Let F be the net thrust and τ be the torque in the body frame. Equation (2)
# gives them in terms of rotor speeds. Let c = k_M/k_F, the drag torque per unit
# of thrust. Since uᵢ = k_F ωᵢ² and the drag torque is k_M ωᵢ² = cuᵢ,
#
# F = [1  1  1  1]u
#
#     [ 0   L  0  −L]
# τ = [−L   0  L   0]u
#     [ c  −c  c  −c]
#
# Equation (3) is Newton's second law in the world frame.
#
# mp̈ = −mge_z + FRe_z
#
# Write it in terms of v. Since ṗ = Rv and Ṙ = R[ω]ₓ,
#
# p̈ = Rv̇ + Ṙv
# p̈ = R(v̇ + ω × v)
# mR(v̇ + ω × v) = −mge_z + FRe_z
# v̇ = F/m e_z − gRᵀe_z − ω × v
#
# Equation (4) is Euler's equation in the body frame, where J is the moment of
# inertia.
#
# ω̇ = J⁻¹(τ − ω × Jω)

m = 0.5  # Mass (kg)
L = 0.17  # Distance from rotors to center of mass (m)
c = 0.016  # Rotor drag torque per unit of thrust (m)
g = 9.806  # Acceleration due to gravity (m/s²)
J = np.diag([0.005, 0.006, 0.009])  # Moment of inertia (kg-m²)
J_inv = np.linalg.inv(J)

# F = B_F u
B_F = np.array([[1.0, 1.0, 1.0, 1.0]])

# τ = B_τ u
B_τ = np.array([[0.0, L, 0.0, -L], [-L, 0.0, L, 0.0], [c, -c, c, -c]])

hover_thrust = m * g / 4.0  # N

e_z = np.array([[0.0], [0.0], [1.0]])

# x = (pose (p, R), velocity (v, ω))
type QuadrotorState = tuple[Pose3, Twist3]


def quadrotor_dynamics(x: QuadrotorState, u: RealMatrix) -> tuple[Twist3, Twist3]:
    pose, velocity = x
    R = pose.rotation()
    v = velocity.linear()
    ω = velocity.angular()

    # v̇ = F/m e_z − gRᵀe_z − ω × v
    v_dot = e_z @ (B_F / m @ u) - g * (R.inverse() @ e_z) - cross(ω, v)

    # ω̇ = J⁻¹(τ − ω × Jω)
    ω_dot = J_inv @ (B_τ @ u - cross(ω, J @ ω))

    # ẋ = ((v, ω), (v̇, ω̇))
    return velocity, Twist3(v_dot, ω_dot)


def quadrotor_dynamics_double(
    x: npt.NDArray[np.float64], u: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    # x = [p, q, v, ω]ᵀ, where q is the quaternion (w, x, y, z) of R
    q_w = x[3, 0]
    q_v = x[4:7, :]
    R = Rotation.from_quat(x[3:7, 0], scalar_first=True).as_matrix()
    v = x[7:10, :]
    ω = x[10:, :]

    xdot = np.empty((13, 1))

    # ṗ = Rv
    xdot[:3, :] = R @ v

    # q̇ = 1/2 q ⊗ (0, ω)
    xdot[3:4, :] = -0.5 * q_v.T @ ω
    xdot[4:7, :] = 0.5 * (q_w * ω + np.cross(q_v, ω, axis=0))

    # v̇ = F/m e_z − gRᵀe_z − ω × v
    xdot[7:10, :] = B_F @ u / m * e_z - g * R.T @ e_z - np.cross(ω, v, axis=0)

    # ω̇ = J⁻¹(τ − ω × Jω)
    xdot[10:, :] = J_inv @ (B_τ @ u - np.cross(ω, J @ ω, axis=0))

    return xdot


def simulate_quadrotor(
    x: QuadrotorState, u: npt.NDArray[np.float64], dt: float, steps: int
) -> QuadrotorState:
    """
    Integrates the dynamics from x for dt with many small timesteps. It stores
    the rotation as a quaternion in a plain vector, so it's independent of
    sleipnir.optimization.rk4().
    """
    pose, velocity = x
    y = np.vstack(
        [
            pose.translation().value(),
            pose.rotation().value().reshape(4, 1),
            velocity.linear().value(),
            velocity.angular().value(),
        ]
    )

    for _ in range(steps):
        y = rk4(quadrotor_dynamics_double, y, u, dt / steps)

    return Pose3(y[:3, :], y[3:7, 0]), Twist3(y[7:10, :], y[10:, :])


def quadrotor_distance(a: QuadrotorState, b: QuadrotorState) -> float:
    """
    Returns the largest entry of the difference between two states.
    """
    pose = a[0].relative_to(b[0]).log()
    velocity = a[1] - b[1]
    return max(
        np.abs(part.value()).max()
        for part in (
            pose.linear(),
            pose.angular(),
            velocity.linear(),
            velocity.angular(),
        )
    )
