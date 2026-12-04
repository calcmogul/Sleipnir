# Usage

## Output

This section documents Sleipnir's diagnostic output when the `diagnostics` option is set to true. We'll show the diagnostics for the following problem:
```
       max xy
       x,y
subject to x + 3y = 36
```
<div class="lang-cpp">

```cpp
#include <sleipnir/optimization/problem.hpp>

slp::Problem<double> problem;

auto x = problem.real_decision_variable();
auto y = problem.real_decision_variable();

problem.maximize(x * y);
problem.subject_to(x + 3 * y == 36);

problem.solve({.diagnostics = true});
```

</div>
<div class="lang-py">

```py
from sleipnir.optimization import Problem

problem = Problem()

x, y = problem.real_decision_variable(2)

problem.maximize(x * y)
problem.subject_to(x + 3 * y == 36)

problem.solve(diagnostics=True)
```

</div>

### Exit conditions

First, Sleipnir prints the user-configured exit conditions.
```
User-configured exit conditions:
  ↳ error below 1.4901161193847656e-08
  ↳ iteration callback requested stop
  ↳ executed 5000 iterations
```

The user-configurable exit conditions include the error tolerance, maximum iterations, and timeout passed to the `solve()` call; and iteration callbacks added to the `Problem` returning `ControlFlow::BREAK` (C++) or raising `StopIteration` (Python).

### Problem size and structure

Then, Sleipnir prints the problem's size and structure.
```
Problem structure:
  ↳ quadratic cost function
  ↳ linear equality constraints
  ↳ no inequality constraints

2 decision variables
1 equality constraint
  ↳ 1 linear
0 inequality constraints
```

Then, Sleipnir prints the solver selected based on that information:
```
Invoking SQP solver

See https://sleipnirgroup.github.io/Sleipnir/md_usage.html#output for diagnostic output description.
```

Available solvers include:

* No-op for trivial problems
* Newton for unconstrained problems
* Sequential Quadratic Programming (SQP) for equality-constrained problems
* Interior-point method (IPM) for inequality-constrained problems

### Setup time trace

Then, Sleipnir prints a time trace of its autodiff setup.
```
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃     time trace           percentage     duration ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│setup                 100.00%▕█████████▏     0.023│
│↳ ∇f(x)                13.04%▕█▏       ▏     0.003│
│↳ ∇²ₓₓL                73.91%▕██████▋  ▏     0.017│
│  ↳ ∇²ₓₓL_f            26.09%▕██▎      ▏     0.006│
│  ↳ ∇²ₓₓL_c            47.83%▕████▎    ▏     0.011│
│↳ ∂cₑ/∂x                8.70%▕▊        ▏     0.002│
└──────────────────────────────────────────────────┘
```

The headings are defined as follows:
<table>
  <tr>
    <th>Heading</th>
    <th>Description</th>
  </tr>
  <tr>
    <td>time trace</td>
    <td>Tree of setup steps</td>
  </tr>
  <tr>
    <td>percentage</td>
    <td>Percentage of setup time</td>
  </tr>
  <tr>
    <td>duration</td>
    <td>Duration of setup step in milliseconds</td>
  </tr>
</table>

### Iterations

The solver prints a row of iterate diagnostics before taking any steps and after taking each step.
```
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃iter   duration    error       cost      infeas.   complem.    μ       δ     γ    |p_pr|   |p_du|     α       α_z    ↩ ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│init             3.6000e+01 -0.0000e+00 3.6000e+01 0.00e+00 0.00e+00                                                   │
│   0       0.022 0.0000e+00 -1.0800e+02 0.0000e+00 0.00e+00 0.00e+00  0     0    1.80e+01 6.00e+00 1.00e+00 1.00e+00  0│
└───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

The headings are defined as follows:
<table>
  <tr>
    <th>Heading</th>
    <th>Description</th>
  </tr>
  <tr>
    <td>iter</td>
    <td>Iteration number with one of the suffixes below denoting the iteration type
      <ul>
        <li>` ` = normal</li>
        <li>`s` = second-order correction</li>
        <li>`r` = feasibility restoration</li>
      </ul>
    </td>
  </tr>
  <tr>
    <td>duration</td>
    <td>Duration of iteration in milliseconds</td>
  </tr>
  <tr>
    <td>error</td>
    <td>Infinity norm of scaled KKT condition errors</td>
  </tr>
  <tr>
    <td>cost</td>
    <td>Cost function value at current iterate</td>
  </tr>
  <tr>
    <td>infeas.</td>
    <td>Constraint infeasibility at current iterate</td>
  </tr>
  <tr>
    <td>complem.</td>
    <td>Complementary slackness at current iterate (sᵀz)</td>
  </tr>
  <tr>
    <td>μ</td>
    <td>Barrier parameter</td>
  </tr>
  <tr>
    <td>δ</td>
    <td>Iteration matrix Hessian regularization factor (δ in lhs + [δI, 0; 0, -γI])</td>
  </tr>
  <tr>
    <td>γ</td>
    <td>Iteration matrix constraint Jacobian regularization factor (γ in lhs + [δI, 0; 0, -γI])</td>
  </tr>
  <tr>
    <td>|p_pr|</td>
    <td>Infinity norm of full primal step</td>
  </tr>
  <tr>
    <td>|p_du|</td>
    <td>Infinity norm of full dual step</td>
  </tr>
  <tr>
    <td>α</td>
    <td>Step size α ∈ [0, 1] that scales down the full step for the decision variables, inequality constraint slack variables, and equality constraint dual variables</td>
  </tr>
  <tr>
    <td>α_z</td>
    <td>Step size α_z ∈ [0, 1] that scales down the full step for the inequality constraint dual variables</td>
  </tr>
  <tr>
    <td>↩</td>
    <td>Number of line search backtracks</td>
  </tr>
</table>

### Solver time trace

At the end of the solve, the solver prints a time trace of itself.
```
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃     time trace           percentage       total      each    runs┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│solver                100.00%▕█████████▏      0.054     0.054    1│
│↳ setup                20.37%▕█▊       ▏      0.011     0.011    1│
│↳ iteration            40.74%▕███▋     ▏      0.022     0.022    1│
│  ↳ callbacks           0.00%▕         ▏      0.000     0.000    1│
│  ↳ KKT matrix build    1.85%▕▏        ▏      0.001     0.001    1│
│  ↳ KKT matrix factor  20.37%▕█▊       ▏      0.011     0.011    1│
│  ↳ KKT system solve    5.56%▕▌        ▏      0.003     0.003    1│
│  ↳ line search         1.85%▕▏        ▏      0.001     0.001    1│
│    ↳ SOC               0.00%▕         ▏      0.000     0.000    0│
│  ↳ feas. restoration   0.00%▕         ▏      0.000     0.000    0│
│  ↳ f(x)                0.00%▕         ▏      0.000     0.000    2│
│  ↳ ∇f(x)               1.85%▕▏        ▏      0.001     0.000    2│
│  ↳ ∇²ₓₓL               1.85%▕▏        ▏      0.001     0.000    2│
│  ↳ ∇²ₓₓL_c             0.00%▕         ▏      0.000     0.000    0│
│  ↳ cₑ(x)               1.85%▕▏        ▏      0.001     0.000    2│
│  ↳ ∂cₑ/∂x              0.00%▕         ▏      0.000     0.000    2│
└──────────────────────────────────────────────────────────────────┘
```

The headings are defined as follows:
<table>
  <tr>
    <th>Heading</th>
    <th>Description</th>
  </tr>
  <tr>
    <td>time trace</td>
    <td>Tree of solver steps</td>
  </tr>
  <tr>
    <td>percentage</td>
    <td>Percentage of solve time</td>
  </tr>
  <tr>
    <td>total</td>
    <td>Total time across all runs in milliseconds</td>
  </tr>
  <tr>
    <td>each</td>
    <td>Average time for each run in milliseconds</td>
  </tr>
  <tr>
    <td>runs</td>
    <td>Number of runs</td>
  </tr>
</table>

The function evaluations are defined as follows:
<table>
  <tr>
    <th>Function</th>
    <th>Description</th>
  </tr>
  <tr>
    <td>f(x)</td>
    <td>Cost function value</td>
  </tr>
  <tr>
    <td>∇f(x)</td>
    <td>Cost function gradient</td>
  </tr>
  <tr>
    <td>∇²ₓₓL</td>
    <td>Lagrangian Hessian</td>
  </tr>
  <tr>
    <td>∇²ₓₓL_f</td>
    <td>Cost part of Lagrangian Hessian</td>
  </tr>
  <tr>
    <td>∇²ₓₓL_c</td>
    <td>Constraint part of Lagrangian Hessian</td>
  </tr>
  <tr>
    <td>cₑ(x)</td>
    <td>Equality constraint value</td>
  </tr>
  <tr>
    <td>∂cₑ/∂x</td>
    <td>Equality constraint Jacobian</td>
  </tr>
  <tr>
    <td>cᵢ(x)</td>
    <td>Inequality constraint value</td>
  </tr>
  <tr>
    <td>∂cᵢ/∂x</td>
    <td>Inequality constraint Jacobian</td>
  </tr>
</table>

### Exit status

Finally, the solver prints its exit status.
```
Exit: success
```

Possible exit statuses include:
<table>
  <tr>
    <th>Status</th>
    <th>Value</th>
    <th>Description</th>
  </tr>
  <tr>
    <td>SUCCESS</td>
    <td>0</td>
    <td>Solved the problem to the desired tolerance.</td>
  </tr>
  <tr>
    <td>CALLBACK_REQUESTED_STOP</td>
    <td>1</td>
    <td>The solver returned its solution so far after the user requested a stop.</td>
  </tr>
  <tr>
    <td>TOO_FEW_DOFS</td>
    <td>-1</td>
    <td>The solver determined the problem to be overconstrained and gave up.</td>
  </tr>
  <tr>
    <td>LOCALLY_INFEASIBLE</td>
    <td>-2</td>
    <td>The solver determined the problem to be locally infeasible and gave up.</td>
  </tr>
  <tr>
    <td>GLOBALLY_INFEASIBLE</td>
    <td>-3</td>
    <td>The problem setup frontend determined the problem to have an empty feasible region.</td>
  </tr>
  <tr>
    <td>FACTORIZATION_FAILED</td>
    <td>-4</td>
    <td>The linear system factorization failed.</td>
  </tr>
  <tr>
    <td>LINE_SEARCH_FAILED</td>
    <td>-5</td>
    <td>The backtracking line search failed, and the problem isn't locally infeasible.</td>
  </tr>
  <tr>
    <td>FEASIBILITY_RESTORATION_FAILED</td>
    <td>-6</td>
    <td>The solver failed to reach the desired tolerance, and feasibility restoration failed to converge.</td>
  </tr>
  <tr>
    <td>NONFINITE_INITIAL_GUESS</td>
    <td>-7</td>
    <td>The solver encountered nonfinite initial cost, constraints, or derivatives and gave up.</td>
  </tr>
  <tr>
    <td>DIVERGING_ITERATES</td>
    <td>-8</td>
    <td>The solver encountered diverging primal iterates xₖ and/or sₖ and gave up.</td>
  </tr>
  <tr>
    <td>MAX_ITERATIONS_EXCEEDED</td>
    <td>-9</td>
    <td>The solver returned its solution so far after exceeding the maximum number of iterations.</td>
  </tr>
  <tr>
    <td>TIMEOUT</td>
    <td>-10</td>
    <td>The solver returned its solution so far after exceeding the maximum elapsed wall clock time.</td>
  </tr>
</table>

Negative values indicate errors.

## Problem formulation tips

### Linting

`problem.lint()` checks the problem's formulation and returns a list of suggested improvements. It doesn't change or solve the problem, so call it while writing the problem instead of before every solve.

<div class="lang-cpp">

```cpp
for (const auto& finding : problem.lint()) {
  std::println("{}", finding);
}
```

</div>
<div class="lang-py">

```py
for finding in problem.lint():
    print(finding)
```

</div>

Each finding has a `kind` (a `LintKind`), the indices of the decision variables and constraints involved, whether the cost function is involved (`cost`), and a `message` that explains the issue and how to fix it. Decision variables are numbered in the order they were created, and messages call decision variable i `x[i]`. Constraints are numbered in the order they were added, and matrix constraints add one per element.

| `LintKind`                 | Issue                                                                                                                                                                                                                                                                                                        |
|----------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `UNUSED_DECISION_VARIABLE` | Decision variables don't appear in the cost function or any constraint.                                                                                                                                                                                                                                      |
| `CONSTANT_CONSTRAINT`      | A constraint doesn't depend on any decision variables, so it's always satisfied or never satisfied.                                                                                                                                                                                                          |
| `SPHERE_CONSTRAINT`        | An equality constraint like vᵀv = 1 that a [manifold decision variable](manifolds.md) replaces.                                                                                                                                                                                             |
| `REDUNDANT_CONSTRAINTS`    | Linear constraints on the same linear combination of decision variables imply each other.                                                                                                                                                                                                                    |
| `CONFLICTING_CONSTRAINTS`  | Linear constraints on the same linear combination of decision variables contradict each other.                                                                                                                                                                                                               |
| `EQUALITY_AS_INEQUALITIES` | A lower and upper bound on the same linear combination of decision variables are equal.                                                                                                                                                                                                                      |
| `NONSMOOTH_FUNCTION`       | A function that isn't differentiable everywhere appears in a form with a differentiable replacement: `abs(a) <= b`, `max(a, b) <= c`, `min(a, b) >= c`, a norm (like `norm()` or `hypot()`) compared to a constant, or a cost function that's a norm.                                                        |
| `BADLY_SCALED`             | Coefficients of a linear constraint or a linear or quadratic cost function span so many orders of magnitude that the solver loses precision, and the message names the variable substitution that fixes it; or a linear constraint's gradient is tiny, and the message names the constant to multiply it by. |

Values in messages use the decision variables' and parameters' current values.

### Optimizing the problem formulation

Cost functions and constraints can have the following orders:

* none (i.e., there is no cost function or are no constraints)
* constant
* linear
* quadratic
* nonlinear

For nonlinear problems, the solver calculates the Hessian of the cost function and the Jacobians of the constraints at each iteration. However, problems with lower order cost functions and constraints can be solved faster. For example, the following only need to be computed once because they're constant:

* the Hessian of a quadratic or lower cost function
* the Jacobian of linear or lower constraints

A problem is constant if:

* the cost function is constant or lower
* the equality constraints are constant or lower
* the inequality constraints are constant or lower

A problem is a linear program (LP) if:

* the cost function is linear
* the equality constraints are linear or lower
* the inequality constraints are linear or lower

A problem is a quadratic program (QP) if:

* the cost function is quadratic
* the equality constraints are linear or lower
* the inequality constraints are linear or lower

All other problems are nonlinear programs (NLPs).

### Constant pruning and parameters

Sleipnir aggressively simplifies constant expressions in the expression graph. This includes:

* multiplication by 0 or 1
* division by 1
* addition or subtraction by 0
* math functions evaluating constants

Use a parameter for constants that need to change between solves.
<div class="lang-cpp">

```cpp
slp::Problem<double> problem;
auto a = problem.real_parameter();
```

</div>
<div class="lang-py">

```py
problem = Problem()
a = problem.real_parameter()
```

</div>

### Avoiding numerical issues

Instead of using distance (2-norm) for the cost function, use sum-of-squares. The distance calculation's square root is nonlinear and has a limited domain, whereas sum-of-squares has the same minimum, is quadratic, and has no domain restriction. In other words, minimize x² + y² + z² instead of `hypot(x, y, z)`.

`if_else()` evaluates both of its branches. If the unselected branch has an infinite derivative at the current point, like log(x) at x = 0, the result's derivatives are NaN even though the selected branch is fine. To avoid this, give the branch a safe input when it isn't selected. Any value where the branch's derivatives are finite works. Sometimes both branches need one. For example, a power series can overflow far from where it's selected, and its closed form can be singular where the series is selected.
<div class="lang-cpp">

```cpp
// The log branch sees 1 instead of x when x ≤ 0
auto safe_x = slp::if_else(x > 0.0, x, 1.0);
auto y = slp::if_else(x > 0.0, slp::log(safe_x), 0.0);
```

</div>
<div class="lang-py">

```py
from sleipnir import autodiff

# The log branch sees 1 instead of x when x ≤ 0
safe_x = autodiff.if_else(x > 0.0, x, 1.0)
y = autodiff.if_else(x > 0.0, autodiff.log(safe_x), 0.0)
```

</div>

### Deduplicating autodiff work

Store common subexpressions in intermediate variables and reuse them instead of writing out the subexpressions each time. This ensures common subexpressions in the expression tree are only traversed and updated once.

### Minimum-time problems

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

### Manifold optimization

Use manifold decision variables for unit vectors, rotations, poses, and similarity transforms instead of constraining plain vectors and matrices. See [manifolds.md](manifolds.md) for a tutorial.

### Custom manifolds

Custom manifolds cover sets the built-in manifolds don't. Like the built-in manifolds, they need no equality constraints and keep every iterate on the manifold.

Use a custom manifold for:

* A standard manifold Sleipnir doesn't provide, like the group SL(3) for homographies or a Stiefel or Grassmann manifold for subspace estimation.
* A cost that's invariant under a symmetry, like monocular SLAM's reprojection error, which doesn't change when the whole map moves, rotates, or scales. Pinning a variable to remove the symmetry is arbitrary and can bias the solution.

Don't use a custom manifold for:

* A set that a smooth function of some coordinates covers, with every coordinate value valid. Substitute them, like a serial arm's joint angles instead of a pose per link.
* A product of built-in manifolds. Use one decision variable per factor, like a rotation and a unit vector for an essential matrix.
* A set that inequalities define. Constraints already keep the iterates inside it.

To define one, derive a class from `Manifold` and create decision variables on it with `problem.manifold_decision_variable()`. See `Manifold`'s API docs for what the class must provide. [robust_subspace_fitting](https://github.com/SleipnirGroup/Sleipnir/tree/main/examples/robust_subspace_fitting) fits a subspace to data with outliers on a Grassmann manifold, in C++ and Python.
