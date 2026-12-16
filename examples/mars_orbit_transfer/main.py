#!/usr/bin/env python

"""
Finds the minimum-time low-thrust transfer from Earth's orbit to Mars's orbit.

Units are AU and TU = year/2π, so the Sun's gravitational parameter is 1. The
thrust and mass flow rate are from Bryson and Ho's maximum-radius orbit transfer.
Earth's orbit is a circle in the ecliptic, and Mars's orbit is its J2000 ellipse,
inclined 1.85° to the ecliptic. The departure longitude is free, and the arrival
point can be anywhere on Mars's orbit.
"""

import math
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation
from sleipnir.autodiff import (
    Real,
    RealMatrix,
    RealSubmatrix,
    UnitVector,
    block,
    cos,
    cross,
    sin,
    sqrt,
)
from sleipnir.optimization import ExitStatus, Problem

DAYS_PER_TU = 365.25 / (2 * math.pi)


def main() -> None:
    # Thrust (AU/TU² at the initial mass) and mass flow rate (initial masses/TU)
    T = 0.1405
    m_dot = 0.0749

    # Mars's orbital elements
    a_M = 1.52371034
    e_M = 0.09339410
    i_M = math.radians(1.84969142)
    Ω_M = math.radians(49.55953891)
    ϖ_M = math.radians(336.05637041)

    # Perifocal basis: p̂ toward perihelion, n̂ along the angular momentum
    R = Rotation.from_euler("ZXZ", [Ω_M, i_M, ϖ_M - Ω_M]).as_matrix()
    p_hat = R[:, 0:1]
    q_hat = R[:, 1:2]
    n_hat = R[:, 2:3]
    h_M = math.sqrt(a_M * (1 - e_M**2)) * n_hat

    N = 50

    problem = Problem()
    X = problem.real_decision_variable(6, N + 1)
    U = [problem.unit_vector_decision_variable(3) for _ in range(N)]
    t_f = problem.real_decision_variable()
    λ_0 = problem.real_decision_variable()

    def f(x: RealMatrix | RealSubmatrix, u: UnitVector, t: Real | float) -> RealMatrix:
        r = x[:3, :]
        v = x[3:, :]
        r2 = r.squared_norm()
        return block([[v], [-r / (r2 * sqrt(r2)) + T / (1 - m_dot * t) * u]])

    def f_value(x: np.ndarray, t: float) -> np.ndarray:
        r = x[:3]
        v = x[3:]
        u = v / np.linalg.norm(v)
        return np.concatenate(
            (v, -r / np.linalg.norm(r) ** 3 + T / (1 - m_dot * t) * u)
        )

    # Initial guess: depart at λ₀ = 0 and thrust along the velocity for 3.3 TU
    t_f_guess = 3.3
    t_f.set_value(t_f_guess)
    h_guess = t_f_guess / N
    x = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    for k in range(N):
        X[:, k : k + 1].set_value(x.reshape(-1, 1))
        U[k].set_value(x[3:] / np.linalg.norm(x[3:]))
        t = k * h_guess
        k1 = f_value(x, t)
        k2 = f_value(x + h_guess / 2 * k1, t + h_guess / 2)
        k3 = f_value(x + h_guess / 2 * k2, t + h_guess / 2)
        k4 = f_value(x + h_guess * k3, t + h_guess)
        x = x + h_guess / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    X[:, N : N + 1].set_value(x.reshape(-1, 1))

    # Dynamics constraints - RK4 integration
    h = t_f / N
    for k in range(N):
        x_k = X[:, k : k + 1]
        t = k * h
        k1 = f(x_k, U[k], t)
        k2 = f(x_k + h / 2 * k1, U[k], t + h / 2)
        k3 = f(x_k + h / 2 * k2, U[k], t + h / 2)
        k4 = f(x_k + h * k3, U[k], t + h)
        problem.subject_to(
            X[:, k + 1 : k + 2] == x_k + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        )

    # Depart from Earth's orbit at longitude λ₀
    problem.subject_to(X[0, 0] == cos(λ_0))
    problem.subject_to(X[1, 0] == sin(λ_0))
    problem.subject_to(X[2, 0] == 0.0)
    problem.subject_to(X[3, 0] == -sin(λ_0))
    problem.subject_to(X[4, 0] == cos(λ_0))
    problem.subject_to(X[5, 0] == 0.0)

    # Arrive on Mars's orbit: same angular momentum and eccentricity vectors
    r_f = X[:3, N : N + 1]
    v_f = X[3:, N : N + 1]
    problem.subject_to(cross(r_f, v_f) == h_M)
    e_f = cross(v_f, h_M) - r_f / r_f.norm()
    problem.subject_to(e_f.T @ p_hat == e_M)
    problem.subject_to(e_f.T @ q_hat == 0.0)

    problem.subject_to(t_f >= 0.0)
    problem.minimize(t_f)

    if problem.solve(diagnostics=True) != ExitStatus.SUCCESS:
        sys.exit(1)

    X_value = X.value()
    U_value = np.column_stack([u.value() for u in U])
    times = np.linspace(0.0, t_f.value() * DAYS_PER_TU, N + 1)

    print(f"Transfer time = {t_f.value() * DAYS_PER_TU:.1f} days")
    print(f"Departure longitude = {math.degrees(λ_0.value()):.1f}°")
    print(f"Arrival radius = {np.linalg.norm(X_value[:3, N]):.4f} AU")

    plt.figure()
    ax = plt.gca()
    ax.set_title("Thrust Elevation vs Time")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Elevation above ecliptic (deg)")
    ax.step(times[:-1], np.degrees(np.arcsin(U_value[2, :])), where="post")

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection="3d")
    ax.set_title("Earth to Mars Transfer (out-of-plane axis exaggerated)")
    ax.set_xlabel("x (AU)")
    ax.set_ylabel("y (AU)")
    ax.set_zlabel("z (AU)")

    # Sun
    ax.scatter(0, 0, 0, color="gold", s=100, label="Sun")

    # Earth's and Mars's orbits
    θs = np.linspace(0, 2 * math.pi, 200)
    ax.plot(np.cos(θs), np.sin(θs), np.zeros_like(θs), "--", label="Earth's orbit")
    r_M = a_M * (1 - e_M**2) / (1 + e_M * np.cos(θs))
    mars = p_hat * r_M * np.cos(θs) + q_hat * r_M * np.sin(θs)
    ax.plot(mars[0], mars[1], mars[2], "--", label="Mars's orbit")

    # Spacecraft trajectory and thrust directions
    ax.plot(X_value[0], X_value[1], X_value[2], label="Trajectory")
    ax.quiver(
        X_value[0, :-1:5],
        X_value[1, :-1:5],
        X_value[2, :-1:5],
        U_value[0, ::5],
        U_value[1, ::5],
        U_value[2, ::5],
        length=0.2,
        arrow_length_ratio=0.3,
        color="gray",
        label="Thrust",
    )
    ax.scatter(*X_value[:3, 0], color="tab:blue", label="Departure")
    ax.scatter(*X_value[:3, N], color="tab:red", label="Arrival")

    ax.set_box_aspect((1, 1, 0.3))
    ax.legend(loc="upper left")

    plt.show()


if __name__ == "__main__":
    main()
