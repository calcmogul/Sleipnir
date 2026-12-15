# Manifold optimization

Many decision variables in robotics and estimation aren't free vectors. A heading is an angle that wraps at ±π, a 3D orientation is a rotation, and a surface normal has unit length. This page shows how to make them decision variables and explains the math behind each one. See [algorithms.md](algorithms.md#manifold-optimization) for how the solver handles them internally.

## Euclidean decision variables

Ordinary decision variables live in Euclidean space ℝⁿ, the set of vectors with n real elements. Each iteration, the solver uses the cost and constraint derivatives to choose a step p. It then moves x to x + p. Every x + p is another point in ℝⁿ, so the solver can step in any direction.

## Why not use Euclidean decision variables?

Suppose a robot's heading θ is a decision variable. The robot should end facing θ* = π. The constraint θ = π looks fine. However, a robot facing −π + 0.01 rad is 0.01 rad from the target but 2π − 0.01 rad from satisfying the constraint. The solver sees a large error and turns the robot almost a full revolution. The constraint sin θ = 0 has a different problem: the opposite heading θ = 0 also satisfies it.

Storing the heading as a unit vector (cos θ, sin θ) avoids the wrapping. However, the vector has two elements, while a heading has only one degree of freedom. Removing the extra one with the constraint cos²θ + sin²θ = 1 has two costs. First, the circle's curvature only enters the Newton step through the constraint's Lagrange multiplier, so the step uses the wrong curvature until that multiplier converges. Second, each Newton step moves along the circle's tangent line, which leaves the circle; the solver has to pull the iterates back with shorter steps or extra corrections.

## Manifolds

To avoid these problems, the solver can work with the set of valid values directly. Such sets are called _manifolds_. A manifold with k degrees of freedom is locally Euclidean: near any point, the nearby points have k coordinates with these properties:

* Different points have different coordinates.
* Every small change in the coordinates gives another point.
* The coordinates change smoothly as the point moves, and the point changes smoothly as the coordinates change.

ℝᵏ is the simplest manifold. Its elements are coordinates for all of it, and a step p moves x to x + p. Other manifolds differ from ℝᵏ in one or both of these ways:

* No single set of coordinates covers the whole manifold. A heading's angle is a valid coordinate near any heading, but it jumps by 2π at ±π. Latitude and longitude fail at the poles of a sphere, where every longitude gives the same point.
* Adding a step can leave the manifold. A unit vector plus a step generally doesn't have unit length.

The unit circle has one degree of freedom, the unit sphere in ℝ³ has two, and 3D rotations have three. They differ from ℝᵏ in both ways.

Sleipnir stores each manifold decision variable as a point in ℝⁿ, like (cos θ, sin θ) in ℝ². The solver only takes steps along the manifold's k degrees of freedom, like the angle the robot turns. After each step, it maps the result back onto the manifold. Every iterate is valid, and no constraint is needed to keep it there.

## Manifold decision variables

| Decision variable                             | Type           | Manifold                   | Initial value      |
|-----------------------------------------------|----------------|----------------------------|--------------------|
| `problem.real_decision_variable(rows)`        | `RealVector`   | translations, ℝⁿ           | zero               |
| `problem.unit_vector_decision_variable(rows)` | `UnitVector`   | unit vectors, Sⁿ⁻¹         | e₁ = [1, 0, …, 0]ᵀ |
| `problem.rotation2_decision_variable()`       | `Rotation2`    | 2D rotations, SO(2)        | identity           |
| `problem.rotation3_decision_variable()`       | `Rotation3`    | 3D rotations, SO(3)        | identity           |
| `problem.pose2_decision_variable()`           | `Pose2`        | 2D poses, SE(2)            | identity           |
| `problem.pose3_decision_variable()`           | `Pose3`        | 3D poses, SE(3)            | identity           |
| `problem.similarity2_decision_variable()`     | `Similarity2`  | 2D similarities, Sim(2)    | identity           |
| `problem.similarity3_decision_variable()`     | `Similarity3`  | 3D similarities, Sim(3)    | identity           |
| `problem.line2_decision_variable()`           | `Line2`        | 2D lines                   | x-axis             |
| `problem.line3_decision_variable()`           | `Line3`        | 3D lines                   | z-axis             |

`value()` and `set_value()` use the forms below. `set_value()` normalizes unit vectors and quaternions.

| Type            | Value                                                  |
|-----------------|--------------------------------------------------------|
| `RealVector`    | translation                                            |
| `UnitVector`    | unit vector                                            |
| `Rotation2`     | angle in radians, in (−π, π]                           |
| `Rotation3`     | unit quaternion (w, x, y, z)                           |
| `Pose2/3`       | `translation()` and `rotation()` parts                 |
| `Similarity2/3` | `translation()`, `rotation()`, and `log_scale()` parts |
| `Line2/3`       | `direction()` and `closest_point_to_origin()`          |

Each decision variable has a parameter counterpart with the same initial value, like `problem.pose2_parameter()`. Parameters hold known values that change between solves.

## 2D rotations

### Rotations as unit complex numbers

A 2D rotation by θ is stored as the unit complex number z = cos θ + i sin θ. Multiplying a point p = x + iy by z rotates it by θ. Multiplying two rotations adds their angles: exp(iθ₁) exp(iθ₂) = exp(i(θ₁ + θ₂)). The inverse of z is its conjugate cos θ − i sin θ, the rotation by −θ.

The unit complex numbers form a circle in the plane, so a rotation has one degree of freedom. The solver steps it by an angle p, moving z to

```
  z exp(ip)
```

That's z rotated by p more radians. It stays exactly on the circle, and there's no angle to wrap.

### Example

A robot's pose starts near the origin. It should move to (3, 1) and face +y.

<div class="lang-cpp">

```cpp
#include <numbers>

#include <Eigen/Core>
#include <sleipnir/autodiff/pose2.hpp>
#include <sleipnir/optimization/problem.hpp>

slp::Problem<double> problem;

auto robot = problem.pose2_decision_variable();
robot.translation().set_value(Eigen::Vector2d{-0.1, 0.0});
robot.rotation().set_value(0.2);

slp::Pose2<double> goal{Eigen::Vector2d{3.0, 1.0}, std::numbers::pi / 2};
problem.minimize((robot.translation() - goal.translation()).squared_norm());
problem.subject_to(robot.rotation() == goal.rotation());

problem.solve();

Eigen::Vector2d xy = robot.translation().value();
double θ = robot.rotation().value();
```

</div>
<div class="lang-py">

```py
import math

import numpy as np
from sleipnir.autodiff import Pose2
from sleipnir.optimization import Problem

problem = Problem()

robot = problem.pose2_decision_variable()
robot.translation().set_value(np.array([[-0.1], [0.0]]))
robot.rotation().set_value(0.2)

goal = Pose2(np.array([[3.0], [1.0]]), math.pi / 2)
problem.minimize((robot.translation() - goal.translation()).squared_norm())
problem.subject_to(robot.rotation() == goal.rotation())

problem.solve()

x, y = robot.translation().value().ravel()
θ = robot.rotation().value()
```

</div>

Rotations compose with `*`. `a * b` applies `b`, then `a`. `a.relative_to(b)` is `b.inverse() * a`. `Rotation2(angle)` accepts a constant or an autodiff angle.

### Comparing rotations

The relative rotation z₂⁻¹z₁ takes z₂ to z₁. Its angle in (−π, π] is the logarithm of the relative rotation, the inverse of exp(iθ). The angle is zero only when the rotations are equal. It only wraps when they're opposite.

`==` between two rotations constrains that angle to zero. That's one equation for one degree of freedom, and it has none of the problems from the first section. Even from the opposite heading, the angle picks a direction. The solver then converges in one iteration.

For a heading within ±tol of a target, bound the relative angle. Ranges that cross ±π work, because the relative angle only wraps opposite the target.

<div class="lang-cpp">

```cpp
problem.subject_to(slp::bounds(-tol, z.relative_to(target).angle(), tol));
```

</div>
<div class="lang-py">

```py
from sleipnir.optimization import bounds

problem.subject_to(bounds(-tol, z.relative_to(target).angle(), tol))
```

</div>

A heading range [θ_min, θ_max] is the target (θ_min + θ_max)/2 with the tolerance (θ_max − θ_min)/2.

## 3D rotations

### Rotation vectors and quaternions

A 3D rotation turns by some angle around some axis. A _rotation vector_ φ stores both: its direction is the axis, and its length is the angle. Rotation vectors are the 3D analog of a 2D angle. They're the three degrees of freedom the solver steps along.

Composing rotation vectors isn't as simple as adding angles. Rotations are therefore stored as unit quaternions q = (w, x, y, z), the 3D analog of unit complex numbers. The quaternion exponential is

```
  exp(φ) = (cos‖φ‖, sin‖φ‖ φ/‖φ‖)
```

The rotation by φ is the quaternion exp(φ/2). The angle is halved because q and −q are the same rotation. A full turn therefore only goes halfway around the quaternions. Quaternion multiplication composes rotations. The solver steps a rotation by a rotation vector p in the body frame. The step moves q to q exp(p/2).

`Rotation3(rvec)` is exp(rvec/2). It accepts constants or autodiff variables. Its inverse is `to_vector()`. It returns a rotation vector with an angle in [0, π]. `Rotation3` composes like `Rotation2`.

<div class="lang-cpp">

A constant `Rotation3` is constructed from an `Eigen::Quaternion`, and `value()` returns one.

</div>
<div class="lang-py">

`Rotation3(q)` constructs a rotation from a quaternion array [w, x, y, z], and `value()` returns one. `Rotation3(w, x, y, z)` takes the components separately.

</div>

### Example

[multitag](https://github.com/SleipnirGroup/Sleipnir/tree/main/examples/multitag) finds a robot's 3D pose from a camera's view of several AprilTags. Each tag corner has a known position in the field frame. The example's `project()` function transforms it into the camera frame and projects it onto the image. The cost compares it with the observed corner.

<div class="lang-cpp">

```cpp
auto field2robot = problem.pose3_decision_variable();
auto camera2field = (field2robot * robot2camera).inverse();

slp::Real J = 0.0;
for (const auto& [field2corners, observations] :
     std::views::zip(field2tags, tag_observations)) {
  for (int i = 0; i < 4; ++i) {
    auto error = project(camera2field, field2corners[i]) - observations.row(i);
    J += error.squared_norm();
  }
}
problem.minimize(J);
```

</div>
<div class="lang-py">

```py
field2robot = problem.pose3_decision_variable()
camera2field = (field2robot * robot2camera).inverse()

J = 0
for field2corners, observations in zip(field2tags, tag_observations):
    for i, field2corner in enumerate(field2corners):
        error = project(camera2field, field2corner) - observations.row(i)
        J += error.squared_norm()
problem.minimize(J)
```

</div>

### Comparing rotations

`==` between two 3D rotations constrains the rotation vector of their relative rotation to zero. That's three equations for three degrees of freedom. For a rotation within an angle tol of a target, bound the squared length of the relative rotation vector.

<div class="lang-cpp">

```cpp
problem.subject_to(q.relative_to(target).to_vector().squared_norm() <= tol * tol);
```

</div>
<div class="lang-py">

```py
problem.subject_to(q.relative_to(target).to_vector().squared_norm() <= tol**2)
```

</div>

Like a distance, the angle ‖e‖ is cone-shaped at zero, so the constraint compares squares.

## Unit vectors

A unit vector in ℝⁿ lies on the sphere Sⁿ⁻¹. The sphere has n − 1 degrees of freedom. Normals, directions, and bearings are unit vectors. The solver steps along great circles through the current value.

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
n.set_value(np.array([[0.0], [0.0], [1.0]]))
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

## Poses and twists

### Poses

A pose is a translation t and a rotation R. It maps a point p to Rp + t. Poses compose, invert, and compare like rotations. `pose * p` transforms a point, and `rotation * v` rotates a vector or unit vector (`@` in Python). `==` between two poses constrains their translations equal and their rotations equal.

### Twists

A rotation vector says how far to turn. A _twist_ is a velocity, or the change in pose from moving at a constant velocity for some time. It has a linear part ρ and an angular part φ. `pose * twist.exp()` applies a twist in the pose's own frame, and `twist.exp() * pose` applies it in the world frame. Moving along a twist traces a constant-curvature arc in 2D and a screw motion in 3D.

`Twist2(linear, angular)` has a 2D linear part and a scalar angular part, and `Twist3(linear, angular)` has 3D linear and angular parts. Like rotations, twists have an exponential and a logarithm:

* `twist.exp()` is the pose reached by moving along the twist from the identity.
* `pose.log()` is the twist that reaches the pose.

`exp()` takes a change in pose, so multiply a velocity by a timestep first. `pose * (velocity * dt).exp()` integrates a constant body-frame velocity over the timestep exactly, without the error of a forward Euler step. For example, a differential drive's dynamics are

<div class="lang-cpp">

```cpp
for (int k = 0; k < N; ++k) {
  slp::Twist2 twist{slp::RealMatrix<double>{{v[k] * dt}, {0.0}}, ω[k] * dt};
  problem.subject_to(poses[k + 1] == poses[k] * twist.exp());
}
```

</div>
<div class="lang-py">

```py
from sleipnir.autodiff import RealMatrix, Twist2

for k in range(N):
    twist = Twist2(RealMatrix([[v[k] * dt], [0.0]]), ω[k] * dt)
    problem.subject_to(poses[k + 1] == poses[k] * twist.exp())
```

</div>

Similarly, angular velocity ω integrates with `q[k + 1] == q[k] * Rotation3(ω[k] * dt)`.

The logarithm of a relative pose, `pose.relative_to(reference).log()`, is a pose error with linear and angular parts. Pose graphs use it as the residual. Each edge in a pose graph measures one pose relative to another.

## Similarity transforms

A similarity transform adds a scale s > 0 to a pose. It maps a point p to sRp + t. The scale is stored as the log scale σ = ln s. σ can be any real number, and s = exp(σ) stays positive, so no bound constraint is needed. Stepping σ by p_σ multiplies s by exp(p_σ). Likewise, stepping a rotation composes it with another rotation.

`log_scale()` returns σ, and `scale()` returns exp(σ). To set a scale s, call `log_scale().set_value(log(s))`. `Similarity2(translation, angle, scale)` constructs a constant 2D similarity transform. `Similarity3(translation, quaternion, scale)` constructs a constant 3D one. `Similarity2(translation, rotation, log_scale)` and `Similarity3(translation, rotation, log_scale)` construct one from parts. `==` also constrains the log scales equal.

Similarity twists add a log-scale part σ to a twist: `SimilarityTwist2(linear, angular, log_scale)` and `SimilarityTwist3(linear, angular, log_scale)`. `exp()` and `log()` map between them and similarity transforms like they do for poses.

### Example

A single camera can't observe absolute scale. Monocular visual odometry therefore estimates each keyframe at a scale that drifts over time. [monocular_loop_closure](https://github.com/SleipnirGroup/Sleipnir/tree/main/examples/monocular_loop_closure) corrects the drift with a pose graph of `Similarity3` keyframes. Each edge's error is the similarity twist from its measurement to the estimated relative transform. The cost weights each error by the measurement noise.

<div class="lang-cpp">

```cpp
slp::Real J = 0.0;
for (const auto& [i, j, measurement] : edges) {
  auto error = world2keyframe[j]
                   .relative_to(world2keyframe[i])
                   .relative_to(measurement)
                   .log();
  J += error.linear().squared_norm() / (σ_linear * σ_linear) +
       error.angular().squared_norm() / (σ_angular * σ_angular) +
       error.log_scale() * error.log_scale() / (σ_log_scale * σ_log_scale);
}
problem.minimize(J);
```

</div>
<div class="lang-py">

```py
J = Real(0.0)
for i, j, measurement in edges:
    error = (
        world2keyframe[j].relative_to(world2keyframe[i]).relative_to(measurement)
    ).log()
    J += (
        error.linear().squared_norm() / σ_linear**2
        + error.angular().squared_norm() / σ_angular**2
        + error.log_scale() ** 2 / σ_log_scale**2
    )
problem.minimize(J)
```

</div>

A pose graph in SE(3) can only spread the loop closure's error over positions and rotations. That bends the trajectory. With a scale per keyframe, the drift spreads over the trajectory instead, and the trajectory's shape is recovered.

## Lines

An infinite line has two degrees of freedom in 2D and four in 3D. A point and a direction have more, since sliding the point along the line or scaling the direction doesn't move the line. `Line2` and `Line3` store a line with exactly its degrees of freedom, so they need no constraints:

* `Line2` stores a rotation whose x-axis is the direction, and the signed distance of the line from the origin along the rotation's y-axis.
* `Line3` stores the direction with a basis for the plane orthogonal to it, and the line's closest point to the origin in that basis. The direction and basis are a quaternion's z-axis and its x- and y-axes. Steps tilt the direction without spinning the basis about it, since spinning the basis would move the closest point.

Both are smooth everywhere, including for lines through the origin. `Line2(point, direction)` and `Line3(point, direction)` construct a constant line, and `set_value(point, direction)` sets a decision variable's value. The direction needn't be normalized.

`direction()` returns the line's unit direction, and `closest_point_to_origin()` returns its closest point to the origin. `Line3::moment()` returns the line's moment p × d for any point p on the line, the moment about the origin of a unit force acting along the line. It's normal to the plane through the line and the origin. `pose * line` transforms a line.

Lines are unoriented, so `direction()`'s sign is arbitrary. Write costs that don't depend on it. For example, the squared distance from a point p to a line is ‖(o − p) × d‖², where o is the closest point and d is the direction:

<div class="lang-cpp">

```cpp
auto line = problem.line3_decision_variable();
line.set_value(Eigen::Vector3d{0.0, 0.0, 1.0}, Eigen::Vector3d{1.0, 1.0, 0.0});

slp::Real J = 0.0;
for (const auto& p : points) {
  J += slp::cross(line.closest_point_to_origin() - p,
                  slp::RealVector<double>{line.direction()})
           .squared_norm();
}
problem.minimize(J);
```

</div>
<div class="lang-py">

```py
from sleipnir.autodiff import Real, cross

line = problem.line3_decision_variable()
line.set_value(np.array([[0.0], [0.0], [1.0]]), np.array([[1.0], [1.0], [0.0]]))

J = Real(0.0)
for p in points:
    J += cross(line.closest_point_to_origin() - p, line.direction()).squared_norm()
problem.minimize(J)
```

</div>

`==` between two lines constrains them to be the same line, with either direction.

### Examples

[lidar_wall_fitting](https://github.com/SleipnirGroup/Sleipnir/tree/main/examples/lidar_wall_fitting) localizes a 2D lidar in a rectangular room by fitting a `Line2` to each wall. A cabinet and a sofa against the walls hide parts of them, and a least squares fit pulls the walls toward the furniture. A Cauchy loss ignores those points, and constraining adjacent walls' directions to have zero dot product keeps the room rectangular. The lidar is at the origin of its own frame, so the norm of each wall's `closest_point_to_origin()` is the lidar's distance from that wall.

[stereo_line_bundle_adjustment](https://github.com/SleipnirGroup/Sleipnir/tree/main/examples/stereo_line_bundle_adjustment) maps a corridor's straight edges with a stereo camera rig while estimating the rig's trajectory. Each detected line segment's error is the distance from its endpoints to the projected line. `(camera2world * line).moment()` is normal to the plane through the line and the camera center, so a point (x̄, ȳ) in normalized image coordinates is on the projected line when the moment is orthogonal to (x̄, ȳ, 1). The stereo baseline fixes the scale, and it triangulates the lines parallel to the rig's motion, which motion alone can't.

## What the solver sees

Each iteration, the solver builds the Newton step in the _tangent space_. The tangent space holds the k step directions of each manifold variable at its current value, like the angle step for a rotation. The solver takes the cost and constraint derivatives with respect to those steps. The line search maps each step back onto the manifold and evaluates the cost and constraints there.

Because the manifold curves, mapping a step back onto it is nonlinear. The solver differentiates through this map, so the Hessian captures the manifold's curvature. [algorithms.md](algorithms.md#manifold-optimization) derives the step and each manifold's retraction and logarithm map.

### Iteration callbacks

`IterationInfo`'s `x` contains the decision variables' values, with each manifold variable's components in order:

* a `Rotation2`'s cos θ and sin θ
* a `Rotation3`'s w, x, y, and z
* a pose's translation followed by its rotation
* a similarity transform's translation, rotation, and log scale
* a `Line2`'s rotation followed by its signed distance from the origin
* a `Line3`'s quaternion w, x, y, and z, followed by its closest point's coordinates in the basis
* a custom manifold variable's matrix in column-major order

The gradient, Hessian, and Jacobians are with respect to the tangent space. The tangent space has one dimension per degree of freedom. When the problem has manifold variables, these matrices have fewer columns than `x` has rows.
