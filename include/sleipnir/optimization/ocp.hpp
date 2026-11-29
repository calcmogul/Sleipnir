// Copyright (c) Sleipnir contributors

#pragma once

#include <stdint.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <utility>

#include "sleipnir/autodiff/expression_type.hpp"
#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/optimization/ocp/dynamics_type.hpp"
#include "sleipnir/optimization/ocp/timestep_method.hpp"
#include "sleipnir/optimization/ocp/transcription_method.hpp"
#include "sleipnir/optimization/problem.hpp"
#include "sleipnir/util/assert.hpp"
#include "sleipnir/util/concepts.hpp"
#include "sleipnir/util/empty.hpp"
#include "sleipnir/util/function_ref.hpp"
#include "sleipnir/util/symbol_exports.hpp"

namespace slp {

/// This class allows the user to pose and solve a constrained optimal control
/// problem (OCP) in a variety of ways.
///
/// The system is transcribed by one of four methods (direct transcription,
/// direct collocation, single-shooting, or Radau collocation) and additional
/// constraints can be added.
///
/// In direct transcription, each state is a decision variable constrained to
/// the integrated dynamics of the previous state. In direct collocation, the
/// trajectory is modeled as a series of cubic polynomials where the centerpoint
/// slope is constrained. In single-shooting, states depend explicitly as a
/// function of all previous states and all previous inputs. In Radau
/// collocation, the trajectory within each step is modeled as a cubic
/// polynomial that satisfies the dynamics at the step's three Radau IIA
/// collocation points, with the step's input held constant.
///
/// Direct transcription and single-shooting integrate explicit ODEs using RK4,
/// which is unstable when the timestep exceeds about 2.8 times the system's
/// fastest time constant. Radau collocation is stable for any timestep and
/// damps modes too fast for the timestep to resolve, so it suits stiff
/// systems, like a motor whose current settles much faster than its velocity.
///
/// For explicit ODEs, the function must be in the form dx/dt = f(t, x, u).
/// For discrete state transition functions, the function must be in the form
/// xₖ₊₁ = f(t, xₖ, uₖ).
///
/// Direct collocation and Radau collocation require an explicit ODE. Direct
/// transcription and single-shooting can use either an ODE or state transition
/// function.
///
/// https://underactuated.mit.edu/trajopt.html goes into more detail on each
/// transcription method.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class OCP : public Problem<Scalar> {
 public:
  /// Builds an optimization problem using a system evolution function (explicit
  /// ODE or discrete state transition function).
  ///
  /// @param num_states The number of system states.
  /// @param num_inputs The number of system inputs.
  /// @param dt The timestep for fixed-step integration.
  /// @param num_steps The number of control points.
  /// @param dynamics Function representing an explicit or implicit ODE, or a
  ///     discrete state transition function.
  ///     <ul>
  ///       <li>Explicit: dx/dt = f(x, u, *)</li>
  ///       <li>Implicit: f([x dx/dt]', u, *) = 0</li>
  ///       <li>State transition: xₖ₊₁ = f(xₖ, uₖ)</li>
  ///     </ul>
  /// @param dynamics_type The type of system evolution function.
  /// @param timestep_method The timestep method.
  /// @param transcription_method The transcription method.
  OCP(int num_states, int num_inputs, std::chrono::duration<Scalar> dt,
      int num_steps,
      function_ref<RealVector<Scalar>(const RealVector<Scalar>& x,
                                      const RealVector<Scalar>& u)>
          dynamics,
      DynamicsType dynamics_type = DynamicsType::EXPLICIT_ODE,
      TimestepMethod timestep_method = TimestepMethod::FIXED,
      TranscriptionMethod transcription_method =
          TranscriptionMethod::DIRECT_TRANSCRIPTION)
      : OCP{num_states,
            num_inputs,
            dt,
            num_steps,
            [=]([[maybe_unused]] const Real<Scalar>& t,
                const RealVector<Scalar>& x, const RealVector<Scalar>& u,
                [[maybe_unused]] const Real<Scalar>& dt) -> RealVector<Scalar> {
              return dynamics(x, u);
            },
            dynamics_type,
            timestep_method,
            transcription_method} {}

  /// Builds an optimization problem using a system evolution function (explicit
  /// ODE or discrete state transition function).
  ///
  /// @param num_states The number of system states.
  /// @param num_inputs The number of system inputs.
  /// @param dt The timestep for fixed-step integration.
  /// @param num_steps The number of control points.
  /// @param dynamics Function representing an explicit or implicit ODE, or a
  ///     discrete state transition function.
  ///     <ul>
  ///       <li>Explicit: dx/dt = f(t, x, u, *)</li>
  ///       <li>Implicit: f(t, [x dx/dt]', u, *) = 0</li>
  ///       <li>State transition: xₖ₊₁ = f(t, xₖ, uₖ, dt)</li>
  ///     </ul>
  /// @param dynamics_type The type of system evolution function.
  /// @param timestep_method The timestep method.
  /// @param transcription_method The transcription method.
  OCP(int num_states, int num_inputs, std::chrono::duration<Scalar> dt,
      int num_steps,
      function_ref<RealVector<Scalar>(
          const Real<Scalar>& t, const RealVector<Scalar>& x,
          const RealVector<Scalar>& u, const Real<Scalar>& dt)>
          dynamics,
      DynamicsType dynamics_type = DynamicsType::EXPLICIT_ODE,
      TimestepMethod timestep_method = TimestepMethod::FIXED,
      TranscriptionMethod transcription_method =
          TranscriptionMethod::DIRECT_TRANSCRIPTION)
      : m_num_steps{num_steps},
        m_dynamics{std::move(dynamics)},
        m_dynamics_type{dynamics_type},
        m_transcription_method{transcription_method} {
    // u is num_steps + 1 so that the final constraint function evaluation works
    m_U = this->real_decision_variable(num_inputs, m_num_steps + 1);

    if (timestep_method == TimestepMethod::FIXED) {
      m_DT = RealRowVector<Scalar>{m_num_steps + 1};
      for (int i = 0; i < num_steps + 1; ++i) {
        m_DT[0, i] = dt.count();
      }
    } else if (timestep_method == TimestepMethod::VARIABLE_SINGLE) {
      Real single_dt = this->real_decision_variable();
      single_dt.set_value(dt.count());

      // Set the member variable matrix to track the decision variable
      m_DT = RealRowVector<Scalar>{m_num_steps + 1};
      for (int i = 0; i < num_steps + 1; ++i) {
        m_DT[0, i] = single_dt;
      }
    } else if (timestep_method == TimestepMethod::VARIABLE) {
      m_DT = this->real_decision_variable(1, m_num_steps + 1);
      for (int i = 0; i < num_steps + 1; ++i) {
        m_DT[0, i].set_value(dt.count());
      }
    }

    if (transcription_method == TranscriptionMethod::DIRECT_TRANSCRIPTION) {
      m_X = this->real_decision_variable(num_states, m_num_steps + 1);
      constrain_direct_transcription();
    } else if (transcription_method ==
               TranscriptionMethod::DIRECT_COLLOCATION) {
      m_X = this->real_decision_variable(num_states, m_num_steps + 1);
      constrain_direct_collocation();
    } else if (transcription_method == TranscriptionMethod::SINGLE_SHOOTING) {
      // In single-shooting the states aren't decision variables, but instead
      // depend on the input and previous states. The initial state is a
      // parameter.
      m_X = RealMatrix<Scalar>{detail::empty, num_states, m_num_steps + 1};
      m_X.col(0) = this->real_parameter(num_states);
      constrain_single_shooting();
    } else if (transcription_method == TranscriptionMethod::RADAU_COLLOCATION) {
      m_X = this->real_decision_variable(num_states, m_num_steps + 1);
      constrain_radau_collocation();
    }
  }

  /// Constrains the initial state.
  ///
  /// @param initial_state the initial state to constrain to.
  template <typename T>
    requires RealScalarLike<T> || RealVectorLike<T>
  void constrain_initial_state(const T& initial_state) {
    auto x_0 = this->initial_state();

    // Broadcast scalars to the initial state's shape
    RealVector<Scalar> x_0_value;
    if constexpr (RealScalarLike<T>) {
      x_0_value = RealVector<Scalar>{detail::empty, x_0.rows(), 1};
      for (auto& elem : x_0_value) {
        elem = initial_state;
      }
    } else {
      x_0_value = RealVector<Scalar>{initial_state};
    }

    // In single-shooting, the initial state is a parameter, so if the requested
    // value is constant, set the parameter's value instead of adding a
    // constraint
    if (m_transcription_method == TranscriptionMethod::SINGLE_SHOOTING &&
        std::ranges::all_of(x_0_value, [](const auto& elem) {
          return elem.type() == ExpressionType::CONSTANT;
        })) {
      x_0.set_value(x_0_value.value());
    } else {
      this->subject_to(x_0 == x_0_value);
    }
  }

  /// Constrains the final state.
  ///
  /// @param final_state the final state to constrain to.
  template <typename T>
    requires RealScalarLike<T> || RealVectorLike<T>
  void constrain_final_state(const T& final_state) {
    this->subject_to(this->final_state() == final_state);
  }

  /// Sets the constraint evaluation function. This function is called
  /// `num_steps+1` times, with the corresponding state and input
  /// vectors.
  ///
  /// With Radau collocation, it's also called at the two interior collocation
  /// points of each step, in time order, with the collocation polynomial's
  /// state and the step's input, so state constraints also hold at those
  /// points.
  ///
  /// @param callback The callback f(x, u) where x is the state and u is the
  ///     input vector.
  void for_each_step(const function_ref<void(const RealVector<Scalar>& x,
                                             const RealVector<Scalar>& u)>
                         callback) {
    for (int i = 0; i < m_num_steps + 1; ++i) {
      auto x = X().col(i);
      auto u = U().col(i);
      callback(x, u);

      if (m_transcription_method == TranscriptionMethod::RADAU_COLLOCATION &&
          i < m_num_steps) {
        for (int j = 0; j < 2; ++j) {
          auto x_stage = m_stage_X.col(2 * i + j);
          callback(x_stage, u);
        }
      }
    }
  }

  /// Sets the constraint evaluation function. This function is called
  /// `num_steps+1` times, with the corresponding state and input
  /// vectors.
  ///
  /// With Radau collocation, it's also called at the two interior collocation
  /// points of each step, in time order, with the collocation point's time,
  /// the collocation polynomial's state, the step's input, and the step's
  /// timestep duration, so state constraints also hold at those points.
  ///
  /// @param callback The callback f(t, x, u, dt) where t is time, x is the
  ///     state vector, u is the input vector, and dt is the timestep duration.
  void for_each_step(const function_ref<
                     void(const Real<Scalar>& t, const RealVector<Scalar>& x,
                          const RealVector<Scalar>& u, const Real<Scalar>& dt)>
                         callback) {
    Real<Scalar> time{0};

    for (int i = 0; i < m_num_steps + 1; ++i) {
      auto x = X().col(i);
      auto u = U().col(i);
      auto dt = this->dt()[0, i];
      callback(time, x, u, dt);

      if (m_transcription_method == TranscriptionMethod::RADAU_COLLOCATION &&
          i < m_num_steps) {
        auto c = radau_collocation_points();
        for (int j = 0; j < 2; ++j) {
          auto x_stage = m_stage_X.col(2 * i + j);
          callback(time + c[j] * dt, x_stage, u, dt);
        }
      }

      time += dt;
    }
  }

  /// Sets a lower bound on the input.
  ///
  /// @param lower_bound The lower bound that inputs must always be above. Must
  ///     be shaped (num_inputs)x1.
  template <typename T>
    requires RealScalarLike<T> || RealVectorLike<T>
  void set_lower_input_bound(const T& lower_bound) {
    for (int i = 0; i < m_num_steps + 1; ++i) {
      this->subject_to(U().col(i) >= lower_bound);
    }
  }

  /// Sets an upper bound on the input.
  ///
  /// @param upper_bound The upper bound that inputs must always be below. Must
  ///     be shaped (num_inputs)x1.
  template <typename T>
    requires RealScalarLike<T> || RealVectorLike<T>
  void set_upper_input_bound(const T& upper_bound) {
    for (int i = 0; i < m_num_steps + 1; ++i) {
      this->subject_to(U().col(i) <= upper_bound);
    }
  }

  /// Sets a lower bound on the timestep.
  ///
  /// @param min_timestep The minimum timestep.
  void set_min_timestep(std::chrono::duration<Scalar> min_timestep) {
    this->subject_to(dt() >= min_timestep.count());
  }

  /// Sets an upper bound on the timestep.
  ///
  /// @param max_timestep The maximum timestep.
  void set_max_timestep(std::chrono::duration<Scalar> max_timestep) {
    this->subject_to(dt() <= max_timestep.count());
  }

  /// Gets the state variables. After the problem is solved, this will contain
  /// the optimized trajectory.
  ///
  /// Shaped (num_states)x(num_steps+1).
  ///
  /// @return The state variable matrix.
  RealMatrix<Scalar>& X() { return m_X; }

  /// Gets the input variables. After the problem is solved, this will contain
  /// the inputs corresponding to the optimized trajectory.
  ///
  /// Shaped (num_inputs)x(num_steps+1), although the last input step is unused
  /// in the trajectory.
  ///
  /// @return The input variable matrix.
  RealMatrix<Scalar>& U() { return m_U; }

  /// Gets the timestep variables. After the problem is solved, this will
  /// contain the timesteps corresponding to the optimized trajectory.
  ///
  /// Shaped 1x(num_steps+1), although the last timestep is unused in the
  /// trajectory.
  ///
  /// @return The timestep variable row vector.
  RealRowVector<Scalar>& dt() { return m_DT; }

  /// Gets the initial state in the trajectory.
  ///
  /// @return The initial state of the trajectory.
  RealVector<Scalar> initial_state() { return m_X.col(0); }

  /// Gets the final state in the trajectory.
  ///
  /// @return The final state of the trajectory.
  RealVector<Scalar> final_state() { return m_X.col(m_num_steps); }

 private:
  int m_num_steps;

  function_ref<RealVector<Scalar>(
      const Real<Scalar>& t, const RealVector<Scalar>& x,
      const RealVector<Scalar>& u, const Real<Scalar>& dt)>
      m_dynamics;
  DynamicsType m_dynamics_type;
  TranscriptionMethod m_transcription_method;

  RealMatrix<Scalar> m_X;
  RealMatrix<Scalar> m_U;
  RealRowVector<Scalar> m_DT;

  // States at the two interior collocation points of each step for Radau
  // collocation, shaped (num_states)x(2 * num_steps)
  RealMatrix<Scalar> m_stage_X;

  /// Returns the three-stage Radau IIA collocation points on [0, 1].
  ///
  /// @return The collocation points.
  static std::array<Scalar, 3> radau_collocation_points() {
    using std::sqrt;
    return {(Scalar(4) - sqrt(Scalar(6))) / Scalar(10),
            (Scalar(4) + sqrt(Scalar(6))) / Scalar(10), Scalar(1)};
  }

  /// Performs 4th order Runge-Kutta integration of dx/dt = f(t, x, u) for dt.
  ///
  /// @param f The function to integrate. It must take two arguments x and u.
  /// @param x The initial value of x.
  /// @param u The value u held constant over the integration period.
  /// @param t0 The initial time.
  /// @param dt The time over which to integrate.
  template <typename F, typename State, typename Input, typename Time>
  State rk4(F&& f, State x, Input u, Time t0, Time dt) {
    auto halfdt = dt * Scalar(0.5);
    State k1 = f(t0, x, u, dt);
    State k2 = f(t0 + halfdt, x + k1 * halfdt, u, dt);
    State k3 = f(t0 + halfdt, x + k2 * halfdt, u, dt);
    State k4 = f(t0 + dt, x + k3 * dt, u, dt);

    return x + (k1 + k2 * Scalar(2) + k3 * Scalar(2) + k4) * (dt / Scalar(6));
  }

  /// Applies direct collocation dynamics constraints.
  ///
  /// @pre The dynamics type is explicit ODE.
  void constrain_direct_collocation() {
    slp_assert(m_dynamics_type == DynamicsType::EXPLICIT_ODE);

    Real<Scalar> time{0};

    // Derivation at https://mec560sbu.github.io/2016/09/30/direct_collocation/
    for (int i = 0; i < m_num_steps; ++i) {
      Real h = dt()[0, i];

      auto& f = m_dynamics;

      auto t_begin = time;
      auto t_end = t_begin + h;

      auto x_begin = X().col(i);
      auto x_end = X().col(i + 1);

      auto u_begin = U().col(i);
      auto u_end = U().col(i + 1);

      auto xdot_begin = f(t_begin, x_begin, u_begin, h);
      auto xdot_end = f(t_end, x_end, u_end, h);
      auto xdot_c = Scalar(-3) / (Scalar(2) * h) * (x_begin - x_end) -
                    Scalar(0.25) * (xdot_begin + xdot_end);

      auto t_c = t_begin + Scalar(0.5) * h;
      auto x_c = Scalar(0.5) * (x_begin + x_end) +
                 h / Scalar(8) * (xdot_begin - xdot_end);
      auto u_c = Scalar(0.5) * (u_begin + u_end);

      this->subject_to(xdot_c == f(t_c, x_c, u_c, h));

      time += h;
    }
  }

  /// Applies Radau collocation dynamics constraints.
  ///
  /// @pre The dynamics type is explicit ODE.
  void constrain_radau_collocation() {
    slp_assert(m_dynamics_type == DynamicsType::EXPLICIT_ODE);

    // The polynomial through the step's start state and the states at its
    // three collocation points has derivative Σₘ Dⱼₘ xₘ / h at collocation
    // point j, where D is the differentiation matrix of the Lagrange basis on
    // the nodes {0, c₁, c₂, c₃} computed from barycentric weights
    auto c = radau_collocation_points();
    std::array<Scalar, 4> nodes{Scalar(0), c[0], c[1], c[2]};

    std::array<Scalar, 4> weights;
    for (int k = 0; k < 4; ++k) {
      weights[k] = Scalar(1);
      for (int m = 0; m < 4; ++m) {
        if (m != k) {
          weights[k] /= nodes[k] - nodes[m];
        }
      }
    }

    std::array<std::array<Scalar, 4>, 4> D;
    for (int j = 0; j < 4; ++j) {
      D[j][j] = Scalar(0);
      for (int k = 0; k < 4; ++k) {
        if (k != j) {
          D[j][k] = weights[k] / weights[j] / (nodes[j] - nodes[k]);
          D[j][j] -= D[j][k];
        }
      }
    }

    // Each interior collocation state is the line between the step's endpoint
    // states plus a decision variable offset, so it starts at that line's
    // value when the offset starts at zero
    auto offsets = this->real_decision_variable(m_X.rows(), 2 * m_num_steps);
    m_stage_X = RealMatrix<Scalar>{detail::empty, m_X.rows(), 2 * m_num_steps};

    Real<Scalar> time{0};

    for (int i = 0; i < m_num_steps; ++i) {
      Real h = dt()[0, i];

      auto x_begin = X().col(i);
      auto x_end = X().col(i + 1);
      auto u = U().col(i);

      for (int j = 0; j < 2; ++j) {
        m_stage_X.col(2 * i + j) = (Scalar(1) - c[j]) * x_begin + c[j] * x_end +
                                   offsets.col(2 * i + j);
      }

      std::array<RealVector<Scalar>, 4> x_nodes{
          x_begin, m_stage_X.col(2 * i), m_stage_X.col(2 * i + 1), x_end};

      for (int j = 1; j < 4; ++j) {
        RealVector<Scalar> h_xdot = D[j][0] * x_nodes[0];
        for (int k = 1; k < 4; ++k) {
          h_xdot += D[j][k] * x_nodes[k];
        }

        this->subject_to(h_xdot / h ==
                         m_dynamics(time + c[j - 1] * h, x_nodes[j], u, h));
      }

      time += h;
    }
  }

  /// Applies direct transcription dynamics constraints.
  void constrain_direct_transcription() {
    Real<Scalar> time{0};

    for (int i = 0; i < m_num_steps; ++i) {
      auto x_begin = X().col(i);
      auto x_end = X().col(i + 1);
      auto u = U().col(i);
      Real dt = this->dt()[0, i];

      if (m_dynamics_type == DynamicsType::EXPLICIT_ODE) {
        this->subject_to(x_end ==
                         rk4<const decltype(m_dynamics)&, RealVector<Scalar>,
                             RealVector<Scalar>, Real<Scalar>>(
                             m_dynamics, x_begin, u, time, dt));
      } else if (m_dynamics_type == DynamicsType::DISCRETE) {
        this->subject_to(x_end == m_dynamics(time, x_begin, u, dt));
      }

      time += dt;
    }
  }

  /// Applies single shooting dynamics constraints.
  void constrain_single_shooting() {
    Real<Scalar> time{0};

    for (int i = 0; i < m_num_steps; ++i) {
      auto x_begin = X().col(i);
      auto x_end = X().col(i + 1);
      auto u = U().col(i);
      Real dt = this->dt()[0, i];

      if (m_dynamics_type == DynamicsType::EXPLICIT_ODE) {
        x_end = rk4<const decltype(m_dynamics)&, RealVector<Scalar>,
                    RealVector<Scalar>, Real<Scalar>>(m_dynamics, x_begin, u,
                                                      time, dt);
      } else if (m_dynamics_type == DynamicsType::DISCRETE) {
        x_end = m_dynamics(time, x_begin, u, dt);
      }

      time += dt;
    }
  }
};

extern template class EXPORT_TEMPLATE_DECLARE(SLEIPNIR_DLLEXPORT) OCP<double>;

}  // namespace slp
