# Estimation

Estimation finds the estimate x̂ of the unknowns x whose expected measurements ŷₖ differ least from the actual measurements yₖ. In the following sections, let K be the number of measurements. The kth measurement yₖ has residual rₖ = yₖ − ŷₖ and noise covariance matrix Σₖ.

## Cost formulation

### Unweighted

Estimation problems use decision variables for the unknowns and the sum of the squared residuals for the cost.

```
       K
  min  Σ  rₖᵀrₖ
   x  k=1
```

This trusts every measurement equally.

### Weighted, independent

Dividing each residual by its noise standard deviation σₖ trusts precise measurements more than noisy ones, scales residuals with different units appropriately, and yields the most likely x̂ assuming Gaussian noise. This is ideal for measurements with independent noise (e.g., pixel coordinates).

```
       K
  min  Σ  (rₖ/σₖ)²
   x  k=1
```

A vector measurement with independent components works the same way, with a σ for each component. [monocular_loop_closure](https://github.com/SleipnirGroup/Sleipnir/tree/main/examples/monocular_loop_closure) divides each component of a relative pose's error by its σ.

### Weighted, correlated

Weighting each residual by its noise covariance matrix Σₖ also accounts for how a measurement's components' errors move together. This is ideal for measurements with correlated components (e.g., a relative pose from scan matching or a triangulated 3D point).

```
       K
  min  Σ  rₖᵀΣₖ⁻¹rₖ
   x  k=1
```

Dividing by each component's σ instead would trust such a measurement too much in the direction where its error is largest and too little where it's smallest. Compute Σₖ⁻¹rₖ with `solve(Σₖ, rₖ)`.

### Priors

A prior is knowledge from before the measurements, like an odometry estimate or the last solve's result. When ŷₖ barely depends on an unknown, small errors in yₖ cause large errors in elements of x̂. A prior keeps those elements near a reasonable value. Where the measurements are informative, they outweigh it.

To use a prior, add the variable minus its prior value to the cost as a weighted residual. Let x₀ be the prior and Σ₀ be its measurement noise covariance matrix.

```
                                K
  min  (x − x₀)ᵀΣ₀⁻¹(x − x₀) +  Σ  rₖᵀΣₖ⁻¹rₖ
   x                           k=1
```

For a pose, use the twist from the prior, `pose.relative_to(prior).log()`, and weight its translation and rotation components by their σ.

A prior and the measurements must not share information. Measurements already used to compute the prior would be counted twice, which pulls x̂ toward the prior and understates its uncertainty.

### Outliers

A measurement that doesn't fit the model, like a misdetected corner or a lidar return from furniture in front of a wall, pulls a least squares fit toward it. Apply a robust loss ρ to each measurement's weighted squared residual to limit that pull.

```
                                K
  min  (x − x₀)ᵀΣ₀⁻¹(x − x₀) +  Σ  ρ(rₖᵀΣₖ⁻¹rₖ)
   x                           k=1
```

Sleipnir provides `cauchy_loss()`, `geman_mcclure_loss()`, and `pseudo_huber_loss()`. Each one matches least squares for residuals much smaller than its scale, so choose a scale a few times the residual's noise. A weighted residual's noise is 1. A smaller scale treats inliers as outliers, and a larger one lets outliers back in.

@htmlinclude robust-loss.svg

The plot shows each loss and its pull on the solution, the loss's derivative with respect to the residual r. The pseudo-Huber loss is convex in r, but its pull levels off instead of falling, so outliers still bias the fit. The Cauchy and Geman–McClure losses' pull falls toward zero for large residuals, but the losses aren't convex. From a poor initial guess, the solver can converge to a fit where the inliers look like outliers. To avoid this, solve with the pseudo-Huber loss first and use its solution as the initial guess, like [robust_multitag](https://github.com/SleipnirGroup/Sleipnir/tree/main/examples/robust_multitag) does. [plane_fitting](https://github.com/SleipnirGroup/Sleipnir/tree/main/examples/plane_fitting), [robust_subspace_fitting](https://github.com/SleipnirGroup/Sleipnir/tree/main/examples/robust_subspace_fitting), and [lidar_wall_fitting](https://github.com/SleipnirGroup/Sleipnir/tree/main/examples/lidar_wall_fitting) use the Cauchy loss, in C++ and Python.

## Initialization

The solver converges to the minimum nearest its initial guess, so start near the answer. Options include the previous solve's result, odometry, or a fit excluding difficult measurements.

## Anchoring

If moving every unknown together doesn't change the cost, the problem has no unique solution. A pose graph with only relative measurements can translate and rotate as a whole, and a monocular map can also scale. The solver can converge slowly or drift along these directions. Make one pose a constant instead of a decision variable, like [monocular_loop_closure](https://github.com/SleipnirGroup/Sleipnir/tree/main/examples/monocular_loop_closure) does with its first keyframe, or add a prior on it.

## Uncertainty

x̂ is only as certain as its measurements. To find its covariance, make the measurements parameters instead of constants. Let y be all the measurements yₖ stacked into one vector and Σ be its noise covariance matrix. For measurements independent of each other, Σ is block diagonal with the Σₖ as its blocks, and `block_diag()` assembles it. After the solve, `covariance(problem, x̂, y, Σ)` returns the covariance of x̂. It's SΣSᵀ to first order, where S is the derivative of x̂ with respect to y from `problem.sensitivity(x̂, y)`.
<div class="lang-cpp">

```cpp
const auto Σ = slp::block_diag(Σ_1, Σ_2, Σ_3);
const auto pose_covariance = slp::covariance(problem, pose, measurements, Σ);
```

</div>
<div class="lang-py">

```py
Σ = block_diag(Σ_1, Σ_2, Σ_3)
pose_covariance = covariance(problem, pose, measurements, Σ)
```

</div>

Uncertain constants in the model, like a camera's calibration, can be treated as measurements too. The formula holds for any cost, however it's weighted, including robust and constrained ones. If the problem isn't anchored, `covariance()` returns no value.

The estimate passed to `covariance()` can be part of x̂, or an expression of it like a camera's pose computed from the robot's. A pose's covariance is over its `tangent_displacement()`: its translation, then a rotation vector in the pose's own frame. A similarity transform's covariance adds its log scale at the end. A `Line2`'s covariance is over its angle, then its signed distance from the origin. A unit vector's covariance is over a basis of its tangent space that depends on its value. For a direction like a surface normal, pass its entries instead to get the covariance in x, y, and z: `RealVector<double>{u}` in C++ or `RealMatrix(u)` in Python. A `Line3`'s covariance is over a basis of the plane orthogonal to it, so pass its `direction()`'s entries or its `closest_point_to_origin()` instead.

A measurement on a manifold, like a measured relative pose, can be a parameter too. Create it with `problem.pose3_parameter()` or a similar function, and give its covariance in its tangent coordinates. [multitag](https://github.com/SleipnirGroup/Sleipnir/tree/main/examples/multitag) computes its pose's uncertainty from the pixel noise.
