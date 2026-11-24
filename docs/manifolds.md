# Manifold optimization

Many decision variables in robotics and estimation aren't free vectors. A surface normal or a bearing has unit length. This page shows how to make them decision variables and explains the math behind each one. See [algorithms.md](algorithms.md#manifold-optimization) for how the solver handles them internally.

## Euclidean decision variables

Ordinary decision variables live in Euclidean space ℝⁿ, the set of vectors with n real elements. Each iteration, the solver uses the cost and constraint derivatives to choose a step p. It then moves x to x + p. Every x + p is another point in ℝⁿ, so the solver can step in any direction.

## Why not use Euclidean decision variables?

Suppose a surface normal n in ℝ³ is a decision variable. The vector has three elements, while a direction has only two degrees of freedom. Removing the extra one with the constraint nᵀn = 1 has two costs. First, the sphere's curvature only enters the Newton step through the constraint's Lagrange multiplier, so the step uses the wrong curvature until that multiplier converges. Second, each Newton step moves along the sphere's tangent plane, which leaves the sphere; the solver has to pull the iterates back with shorter steps or extra corrections.

## Manifolds

To avoid these problems, the solver can work with the set of valid values directly. Such sets are called *manifolds*. A manifold with k degrees of freedom is locally Euclidean: near any point, the nearby points have k coordinates with these properties:

* Different points have different coordinates.
* Every small change in the coordinates gives another point.
* The coordinates change smoothly as the point moves, and the point changes smoothly as the coordinates change.

ℝᵏ is the simplest manifold. Its elements are coordinates for all of it, and a step p moves x to x + p. Other manifolds differ from ℝᵏ in one or both of these ways:

* No single set of coordinates covers the whole manifold. Latitude and longitude fail at the poles of a sphere, where every longitude gives the same point.
* Adding a step can leave the manifold. A unit vector plus a step generally doesn't have unit length.

The unit sphere in ℝ³ has two degrees of freedom. It differs from ℝᵏ in both ways.

Sleipnir stores each manifold decision variable as a point in ℝⁿ, like a unit normal in ℝ³. The solver only takes steps along the manifold's k degrees of freedom, like the two directions the normal can tilt. After each step, it maps the result back onto the manifold. Every iterate is valid, and no constraint is needed to keep it there.

## Manifold decision variables

| Decision variable                             | Type           | Manifold                   | Initial value      |
|-----------------------------------------------|----------------|----------------------------|--------------------|
| `problem.real_decision_variable(rows)`        | `RealVector`   | translations, ℝⁿ           | zero               |
| `problem.unit_vector_decision_variable(rows)` | `UnitVector`   | unit vectors, Sⁿ⁻¹         | e₁ = [1, 0, …, 0]ᵀ |

`value()` and `set_value()` use the forms below. `set_value()` normalizes unit vectors.

| Type            | Value                                                  |
|-----------------|--------------------------------------------------------|
| `RealVector`    | translation                                            |
| `UnitVector`    | unit vector                                            |

Each decision variable has a parameter counterpart with the same initial value, like `problem.unit_vector_parameter(rows)`. Parameters hold known values that change between solves.

## Unit vectors

A unit vector in ℝⁿ lies on the sphere Sⁿ⁻¹. The sphere has n − 1 degrees of freedom. Normals, directions, and bearings are unit vectors. The solver steps along the sphere's tangent plane at the current value, then scales the result back to unit length.

### Example

[plane_fitting](https://github.com/SleipnirGroup/Sleipnir/tree/main/examples/plane_fitting) fits the plane nᵀp = d to a depth camera's points on the floor. n is the plane's unit normal. A robust cost ignores points on a box sitting on the floor. A constraint keeps the normal within 15° of vertical.

<div class="lang-cpp">

```cpp
auto n = problem.unit_vector_decision_variable(3);
n.set_value(Eigen::Vector3d{0.0, 0.0, 1.0});
auto d = problem.real_decision_variable();

constexpr double c = 0.02;
slp::Real J = 0.0;
for (const auto& p : points) {
  auto r = n.dot(p) - d;
  J += c * c * slp::log(1.0 + r * r / (c * c));
}
problem.minimize(J);

problem.subject_to(n[2] >= std::cos(15.0 * std::numbers::pi / 180.0));
```

</div>
<div class="lang-py">

```py
n = problem.unit_vector_decision_variable(3)
n.set_value(np.array([0.0, 0.0, 1.0]))
d = problem.real_decision_variable()

c = 0.02
J = Real(0.0)
for p in points:
    r = n.dot(p) - d
    J += c**2 * log(1 + r**2 / c**2)
problem.minimize(J)

problem.subject_to(n[2] >= math.cos(math.radians(15)))
```

</div>

### Comparing unit vectors

`==` constrains a unit vector equal to another unit vector or a constant direction. It constrains the n − 1 components of their difference along the sphere. These components are zero only when the vectors are equal. Constraining all n elements equal would give n equations for n − 1 degrees of freedom, so the constraints would be redundant.

The components lie in the sphere's tangent plane at the right-hand side's value. That value is read when the constraint is created. If both sides are decision variables, set their initial values first. Don't start them exactly opposite each other.

For a unit vector within an angle tol of a constant direction d, bound their dot product. The dot product is the cosine of the angle between them.

<div class="lang-cpp">

```cpp
problem.subject_to(n.dot(d) >= std::cos(tol));
```

</div>
<div class="lang-py">

```py
problem.subject_to(n.dot(d) >= math.cos(tol))
```

</div>

## What the solver sees

Each iteration, the solver builds the Newton step in the *tangent space*. The tangent space holds the k step directions of each manifold variable at its current value, like the n − 1 directions a unit vector in ℝⁿ can tilt. The solver takes the cost and constraint derivatives with respect to those steps. The line search maps each step back onto the manifold and evaluates the cost and constraints there.

The manifold curves, so the map from a step back to the manifold is nonlinear. Its curvature adds a term to the Hessian that Euclidean variables don't have. Leaving the term out would slow convergence near the solution. [algorithms.md](algorithms.md#manifold-optimization) derives the step and the curvature term for each manifold.

### Iteration callbacks

`IterationInfo`'s `x` contains the decision variables' values, with each manifold variable's components in order.

The gradient, Hessian, and Jacobians are with respect to the tangent space. The tangent space has one dimension per degree of freedom. When the problem has manifold variables, these matrices have fewer columns than `x` has rows.
