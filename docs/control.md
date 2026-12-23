# Control

Optimal control finds the inputs that drive a system from one state to another at the lowest cost while obeying its dynamics and limits. In the following sections, let N be the number of timesteps and dt be the timestep duration. xₖ is the state at timestep k, and uₖ is the input held from timestep k to timestep k + 1.

## Problem formulation

Optimal control problems use decision variables for the states and inputs, and constraints for the dynamics.

```
           N−1
     min    Σ  ℓ(xₖ, uₖ) + ℓ_f(x_N)
     x,u   k=0
subject to xₖ₊₁ = f(xₖ, uₖ)
           x₀ = x_initial
           state and input limits
```

ℓ is the cost of each timestep, and ℓ_f is the cost of the final state.

The snippets below move a double integrator 2 m, starting and ending at rest. Its state is [position; velocity], its input is acceleration, and both velocity and acceleration are limited to ±1.

### States and inputs

Store each timestep's state and input in a column of a matrix. There are N + 1 states but only N inputs, because no input is applied after the last state.
<div class="lang-cpp">

```cpp
constexpr int N = 100;
constexpr double dt = 0.05;  // s
constexpr double r = 2.0;    // m

slp::Problem<double> problem;

auto X = problem.real_decision_variable(2, N + 1);
auto U = problem.real_decision_variable(1, N);
```

</div>
<div class="lang-py">

```py
import numpy as np
from sleipnir.optimization import Problem, bounds

N = 100
dt = 0.05  # s
r = 2.0  # m

problem = Problem()

X = problem.real_decision_variable(2, N + 1)
U = problem.real_decision_variable(1, N)
```

</div>

### Dynamics

Constrain each state to the result of applying the previous timestep's input to the previous state.
<div class="lang-cpp">

```cpp
for (int k = 0; k < N; ++k) {
  auto p = X[0, k];
  auto v = X[1, k];
  auto a = U[0, k];

  // pₖ₊₁ = pₖ + vₖdt + 1/2aₖdt²
  problem.subject_to(X[0, k + 1] == p + v * dt + 0.5 * a * dt * dt);

  // vₖ₊₁ = vₖ + aₖdt
  problem.subject_to(X[1, k + 1] == v + a * dt);
}
```

</div>
<div class="lang-py">

```py
for k in range(N):
    p = X[0, k]
    v = X[1, k]
    a = U[0, k]

    # pₖ₊₁ = pₖ + vₖdt + 1/2aₖdt²
    problem.subject_to(X[0, k + 1] == p + v * dt + 0.5 * a * dt**2)

    # vₖ₊₁ = vₖ + aₖdt
    problem.subject_to(X[1, k + 1] == v + a * dt)
```

</div>

Integrate nonlinear dynamics dx/dt = f(x, u) with `rk4()`.

### Boundary conditions and limits

Constrain the first state to where the system starts, and the last state to where it should end. Limits apply at every timestep.
<div class="lang-cpp">

```cpp
// Start and end at rest
problem.subject_to(X.col(0) == Eigen::Vector2d{{0.0}, {0.0}});
problem.subject_to(X.col(N) == Eigen::Vector2d{{r}, {0.0}});

// Limit velocity and acceleration
problem.subject_to(slp::bounds(-1.0, X.row(1), 1.0));
problem.subject_to(slp::bounds(-1.0, U, 1.0));
```

</div>
<div class="lang-py">

```py
# Start and end at rest
problem.subject_to(X[:, 0] == np.array([[0.0], [0.0]]))
problem.subject_to(X[:, N] == np.array([[r], [0.0]]))

# Limit velocity and acceleration
problem.subject_to(bounds(-1.0, X[1, :], 1.0))
problem.subject_to(bounds(-1.0, U, 1.0))
```

</div>

The solver only enforces limits at the timesteps, so the system can slightly exceed them in between. This matters most for obstacles, which a fast trajectory can step over. Use a shorter timestep or enlarge the obstacle.

## Cost function

### Tracking a reference

Minimize the sum of squared errors between the state and a reference.
<div class="lang-cpp">

```cpp
slp::Real J = 0.0;
for (int k = 0; k < N + 1; ++k) {
  J += slp::pow(r - X[0, k], 2);
}
problem.minimize(J);

problem.solve();

double acceleration = U.value(0, 0);
```

</div>
<div class="lang-py">

```py
problem.minimize(sum((r - X[0, k]) ** 2 for k in range(N + 1)))

problem.solve()

acceleration = U.value(0, 0)
```

</div>

This cost doesn't minimize the time to reach the reference. The double integrator above overshoots 2 m and comes back, because approaching faster reduces the total error by more than the overshoot adds.

For several states and inputs, use the quadratic cost from the linear-quadratic regulator (LQR).

```
ℓ(xₖ, uₖ) = (r − xₖ)ᵀQ(r − xₖ) + uₖᵀRuₖ
```

Bryson's rule provides a good starting point for Q and R.

```
Q = diag(ρ/x_max²)
R = diag(1/u_max²)
```

x_max is the vector of acceptable state errors, u_max is the vector of acceptable control efforts, and ρ adjusts the balance between them. Small values of ρ penalize control effort, while large values penalize state error.

### Minimum time

Make the total time t_f a decision variable, divide it evenly across the timesteps, and minimize t_f.

<div class="lang-cpp">

```cpp
constexpr int N = 100;
constexpr double t_max = 5.0;

slp::Problem<double> problem;

auto x = problem.real_decision_variable(N + 1);
auto v = problem.real_decision_variable(N);

auto t_f = problem.real_decision_variable();
t_f.set_value(t_max);
problem.subject_to(t_f > 0);
problem.subject_to(t_f < t_max);
auto dt = t_f / N;

for (int k = 0; k < N; ++k) {
  problem.subject_to(x[k + 1] == x[k] + v[k] * dt);
}

problem.subject_to(x[0] == 0.0);
problem.subject_to(x[N] == 1.0);
problem.subject_to(slp::bounds(-1.0, v, 1.0));

problem.minimize(t_f);

problem.solve();
```

</div>
<div class="lang-py">

```py
from sleipnir.optimization import Problem, bounds

N = 100
t_max = 5.0

problem = Problem()

x = problem.real_decision_variable(N + 1)
v = problem.real_decision_variable(N)

t_f = problem.real_decision_variable()
t_f.set_value(t_max)
problem.subject_to(t_f > 0)
problem.subject_to(t_f < t_max)
dt = t_f / N

for k in range(N):
    problem.subject_to(x[k + 1] == x[k] + v[k] * dt)

problem.subject_to(x[0] == 0.0)
problem.subject_to(x[N] == 1.0)
problem.subject_to(bounds(-1.0, v, 1.0))

problem.minimize(t_f)

problem.solve()
```

</div>

The nonzero initial value for t_f avoids a degenerate case, and the upper bound prevents the solver exploiting discretization artifacts.

A separate dt for each timestep with equality constraints between them also works, as long as the cost is their sum. Choreo uses this to give each segment of a multi-waypoint trajectory its own timestep.

Don't use a single dt variable. With cost N·dt, dt is poorly scaled and can fail. With cost dt, the cost shrinks by N, so the solver's absolute tolerance stops it before the optimum.

## Transcription

The formulation above is called direct transcription. `OCP` is a `Problem` that creates the states, inputs, and dynamics constraints for you from a dynamics function. It supports three transcription methods:

* Direct transcription makes each state a decision variable and integrates the dynamics between them. It's the default and a good first choice.
* Direct collocation represents the states between timesteps as cubic polynomials whose slopes match the dynamics at each midpoint. The input varies linearly over each timestep instead of being held constant.
* Single-shooting computes the states from the inputs instead of making them decision variables. The problem has fewer variables, but each state depends on every earlier input. That makes the derivatives dense and long trajectories slow to solve.

The timestep must be short enough for the system's fastest dynamics, like a motor's current. If it's too long, the solver can succeed with a trajectory that doesn't follow the dynamics. To check that the timestep is short enough, simulate the solution's inputs with a much shorter one and compare the resulting states to the solution's.

[flywheel_ocp](https://github.com/SleipnirGroup/Sleipnir/tree/main/examples/flywheel_ocp) solves the same problem as [flywheel_direct_transcription](https://github.com/SleipnirGroup/Sleipnir/tree/main/examples/flywheel_direct_transcription) with `OCP`.

`X()` returns a list with one state per timestep. `U()` and `dt()` return matrices with one column per timestep.

`OCP` creates its states as real vectors by default. If a state is on a [manifold](manifold.md), such as a rotation or pose, give `OCP` a function that creates one state instead of the number of states.
<div class="lang-cpp">

```cpp
// The state is a pose and its velocity
auto make_state = [](auto& problem) {
  return std::tuple{problem.pose3_decision_variable(),
                    slp::Twist3{problem.real_decision_variable(3),
                                problem.real_decision_variable(3)}};
};
slp::OCP problem{make_state, num_inputs, dt, N, dynamics};
```

</div>
<div class="lang-py">

```py
# The state is a pose and its velocity
def make_state(problem: Problem) -> tuple[Pose3, Twist3]:
    return (
        problem.pose3_decision_variable(),
        Twist3(problem.real_decision_variable(3), problem.real_decision_variable(3)),
    )


problem = OCP(make_state, num_inputs, dt, N, dynamics)
```

</div>

## Initialization

Decision variables start at zero by default. That works for linear dynamics with a quadratic cost, but problems with nonlinear dynamics or obstacles can converge slowly or to a poor local minimum. Linearly interpolating the states from the initial state to the final state is usually enough. The interpolated states don't have to satisfy the dynamics. To go around an obstacle on a specific side, interpolate through a waypoint on that side.

## Model predictive control

Model predictive control (MPC) solves an optimal control problem from the current state, applies the first input, and repeats at the next timestep. Feedback comes from starting each solve at the latest measured state. To avoid rebuilding the problem each time, make the initial state a parameter. This constraint replaces the one on the first state above.
<div class="lang-cpp">

```cpp
auto x_initial = problem.real_parameter(2);
problem.subject_to(X.col(0) == x_initial);

// Each timestep
x_initial.set_value(x_measured);
problem.solve();
double u = U.value(0, 0);
```

</div>
<div class="lang-py">

```py
x_initial = problem.real_parameter(2)
problem.subject_to(X[:, 0] == x_initial)

# Each timestep
x_initial.set_value(x_measured)
problem.solve()
u = U.value(0, 0)
```

</div>

The decision variables keep their values between solves, so each solve starts from the last solution.

Noise or a disturbance can push the measured state outside a limit, which leaves the problem with no solution. To avoid this, let the solver exceed state limits at a cost. Add a nonnegative decision variable to each limit and penalize it in the cost function. Input limits can stay as they are, because the solver chooses the inputs.
