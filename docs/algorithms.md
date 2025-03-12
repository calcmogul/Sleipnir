# Algorithms

This page documents the algorithms Sleipnir implements.

## Reverse accumulation automatic differentiation

In reverse accumulation AD, the dependent variable to be differentiated is fixed and the derivative is computed with respect to each subexpression recursively. In a pen-and-paper calculation, the derivative of the outer functions is repeatedly substituted in the chain rule:

(∂y/∂x) = (∂y/∂w₁) ⋅ (∂w₁/∂x) = ((∂y/∂w₂) ⋅ (∂w₂/∂w₁)) ⋅ (∂w₁/∂x) = ...

In reverse accumulation, the quantity of interest is the adjoint, denoted with a bar (w̄); it is a derivative of a chosen dependent variable with respect to a subexpression w: ∂y/∂w.

Given the expression f(x₁,x₂) = sin(x₁) + x₁x₂, the computational graph is:
@mermaidinclude{reverse-autodiff}

The operations to compute the derivative:

w̄₅ = 1 (seed)<br>
w̄₄ = w̄₅(∂w₅/∂w₄) = w̄₅<br>
w̄₃ = w̄₅(∂w₅/∂w₃) = w̄₅<br>
w̄₂ = w̄₃(∂w₃/∂w₂) = w̄₃w₁<br>
w̄₁ = w̄₄(∂w₄/∂w₁) + w̄₃(∂w₃/∂w₁) = w̄₄cos(w₁) + w̄₃w₂

https://en.wikipedia.org/wiki/Automatic_differentiation#Beyond_forward_and_reverse_accumulation

## Unconstrained optimization

We want to solve the following optimization problem.

```
  min f(x)
   x
```

where f(x) is the cost function.

### Lagrangian

The Lagrangian of the problem is

```
  L(x) = f(x)
```

### Gradients of the Lagrangian

The gradients are

```
  ∇ₓL(x) = ∇f
```

The first-order necessary conditions for optimality (KKT conditions) are

```
  ∇f = 0
```

### Newton's method

Next, we'll apply Newton's method to the optimality conditions. Let H be ∂²L/∂x² and pˣ be the step for x.

```
  ∇ₓL(x + pˣ) ≈ ∇ₓL(x) + ∂²L/∂x²pˣ
  ∇ₓL(x) + Hpˣ = 0
  Hpˣ = −∇ₓL(x)
  Hpˣ = −∇f
```

### Final results

In summary, the following system gives the iterate pₖˣ.

```
  Hpˣ = −∇f(x)
```

The iterate is applied like so

```
  xₖ₊₁ = xₖ + pₖˣ
```

## Sequential quadratic programming

We want to solve the following optimization problem.

```
   min f(x)
    x
  s.t. cₑ(x) = 0
```

where f(x) is the cost function and cₑ(x) is the equality constraints.

### Lagrangian

The Lagrangian of the problem is

```
  L(x, y) = f(x) − yᵀcₑ(x)
```

### Gradients of the Lagrangian

The gradients are

```
  ∇ₓL(x, y) = ∇f − Aₑᵀy
  ∇_yL(x, y) = −cₑ
```

The first-order necessary conditions for optimality (KKT conditions) are

```
  ∇f − Aₑᵀy = 0
  −cₑ = 0
```

where Aₑ = ∂cₑ/∂x. We'll rearrange them for the primal-dual system.

```
  ∇f − Aₑᵀy = 0
  cₑ = 0
```

### Newton's method

Next, we'll apply Newton's method to the optimality conditions. Let H be ∂²L/∂x², pˣ be the step for x, and pʸ be the step for y.

```
  ∇ₓL(x + pˣ, y + pʸ) ≈ ∇ₓL(x, y) + ∂²L/∂x²pˣ + ∂²L/∂x∂ypʸ
  ∇ₓL(x, y) + Hpˣ − Aₑᵀpʸ = 0
  Hpˣ − Aₑᵀpʸ = −∇ₓL(x, y)
  Hpˣ − Aₑᵀpʸ = −(∇f − Aₑᵀy)
```
```
  ∇_yL(x + pˣ, y + pʸ) ≈ ∇_yL(x, y) + ∂²L/∂y∂xpˣ + ∂²L/∂y²pʸ
  ∇_yL(x, y) + Aₑpˣ = 0
  Aₑpˣ = −∇_yL(x, y)
  Aₑpˣ = −cₑ
```

### Matrix equation

Group them into a matrix equation.

```
  [H   −Aₑᵀ][pˣ] = −[∇f(x) − Aₑᵀy]
  [Aₑ   0  ][pʸ]    [     cₑ     ]
```

Invert pʸ.

```
  [H   Aₑᵀ][ pˣ] = −[∇f(x) − Aₑᵀy]
  [Aₑ   0 ][−pʸ]    [     cₑ     ]
```

### Final results

In summary, the reduced 2x2 block system gives the iterates pₖˣ and pₖʸ.

```
  [H   Aₑᵀ][ pˣ] = −[∇f(x) − Aₑᵀy]
  [Aₑ   0 ][−pʸ]    [     cₑ     ]
```

The iterates are applied like so

```
  xₖ₊₁ = xₖ + pₖˣ
  yₖ₊₁ = yₖ + pₖʸ
```

Local infeasibility is only declared when the feasibility restoration phase converges to a minimizer of the constraint violation that still violates the constraints; testing for infeasibility at arbitrary iterates risks false positives. See section 3.3, p. 14 of [^2].

## Log-domain interior-point method

This is a primal-dual interior-point method whose slack and dual variables are parameterized by log-domain variables v, as in [^7]:

```
  s = √(μ)e⁻ᵛ
  z = √(μ)eᵛ
```

This keeps s and z positive and satisfies the complementarity condition s∘z = μe exactly, so z is tied to the slacks via z = μS⁻¹e and no fraction-to-the-boundary rule is needed for the dual variables. The barrier parameter update also follows [^7].

[^7] is for convex QPs, though, and its convergence guarantees depend on that structure. With a quadratic cost and linear constraints, x is eliminated exactly by the linear solve, so the method reduces to Newton's method on v alone with a simple step size rule. That doesn't hold for nonlinear programs, so the step rules follow the filter line-search method of [^2] instead. The step in v is taken linearly in z − s and mapped back onto the central path with the softplus map of [^8] rather than taken additively in v, the step size is capped by a fraction-to-the-boundary rule on the slacks, and step acceptance is determined by a filter. The resulting algorithm is closer to a standard primal-dual interior-point method than to the method of [^7], and it doesn't inherit the latter's convergence guarantees.

We want to solve the following optimization problem.

```
   min f(x)
    x
  s.t. cₑ(x) = 0
       cᵢ(x) ≥ 0
```

where f(x) is the cost function, cₑ(x) is the equality constraints, and cᵢ(x) is the inequality constraints. First, we'll reformulate the inequality constraints as equality constraints with slack variables.

```
   min f(x)
    x
  s.t. cₑ(x) = 0
       cᵢ(x) − s = 0
       s ≥ 0
```

To make this easier to solve, we'll reformulate it as the following barrier problem.

```
  min f(x) − μ Σ ln(sᵢ)
   x           i
  s.t. cₑ(x) = 0
       cᵢ(x) − s = 0
```

where μ is the barrier parameter. As μ → 0, the solution of the barrier problem approaches the solution of the original problem.

### Lagrangian

The Lagrangian of the barrier problem is

```
  L(x, s, y, z) = f(x) − μ Σ ln(sᵢ) − yᵀcₑ(x) − zᵀ(cᵢ(x) − s)
                           i
```

### Gradients of the Lagrangian

The gradients are

```
  ∇ₓL(x, s, y, z) = ∇f − Aₑᵀy − Aᵢᵀz
  ∇ₛL(x, s, y, z) = z − μS⁻¹e
  ∇_yL(x, s, y, z) = −cₑ
  ∇_zL(x, s, y, z) = −cᵢ + s
```

The first-order necessary conditions for optimality (KKT conditions) are

```
  ∇f − Aₑᵀy − Aᵢᵀz = 0
  z − μS⁻¹e = 0
  −cₑ = 0
  −cᵢ + s = 0
```

where Aₑ = ∂cₑ/∂x, Aᵢ = ∂cᵢ/∂x, S = diag(s), and e is a column vector of ones. We'll rearrange them for the primal-dual system.

```
  ∇f − Aₑᵀy − Aᵢᵀz = 0
  Sz − μe = 0
  cₑ = 0
  cᵢ − s = 0
```

To ensure s ≥ 0 and z ≥ 0, make the following substitutions.

```
  s = √(μ)e⁻ᵛ
  z = √(μ)eᵛ
```
```
  ∇f − Aₑᵀy − Aᵢᵀ√(μ)eᵛ = 0
  cₑ = 0
  cᵢ − √(μ)e⁻ᵛ = 0

  ∇f − Aₑᵀy − √(μ)Aᵢᵀeᵛ = 0
  cₑ = 0
  cᵢ − √(μ)e⁻ᵛ = 0
```

The complementarity condition is now always satisfied, so it can be omitted.

### Newton's method

Next, we'll apply Newton's method to the optimality conditions. Let H be ∂²L/∂x², pˣ be the step for x, pʸ be the step for y, and pᵛ be the step for v.

```
  ∇ₓL(x + pˣ, y + pʸ, v + pᵛ)
    ≈ ∇ₓL(x, y, v) + ∂²L/∂x²pˣ + ∂²L/∂x∂ypʸ + ∂²L/∂x∂vpᵛ
  ∇ₓL(x, y, v) + Hpˣ − Aₑᵀpʸ − √(μ)Aᵢᵀeᵛ∘pᵛ = 0
  Hpˣ − Aₑᵀpʸ − √(μ)Aᵢᵀeᵛ∘pᵛ = −∇ₓL(x, y, v)
  Hpˣ − Aₑᵀpʸ − √(μ)Aᵢᵀeᵛ∘pᵛ = −(∇f − Aₑᵀy − √(μ)Aᵢᵀeᵛ)
```
```
  ∇_yL(x + pˣ, y + pʸ, v + pᵛ)
    ≈ ∇_yL(x, y, v) + ∂²L/∂y∂xpˣ + ∂²L/∂y²pʸ + ∂²L/∂y∂vpᵛ
  ∇_yL(x, y, v) + Aₑpˣ = 0
  Aₑpˣ = −∇_yL(x, y, v)
  Aₑpˣ = −cₑ
```
```
  ∇ᵥL(x + pˣ, y + pʸ, v + pᵛ)
    ≈ ∇ᵥL(x, y, v) + ∂²L/∂v∂xpˣ + ∂²L/∂v∂ypʸ + ∂²L/∂v²pᵛ
  ∇ᵥL(x, y, v) + Aᵢpˣ + √(μ)e⁻ᵛ∘pᵛ = 0
  Aᵢpˣ + √(μ)e⁻ᵛ∘pᵛ = −∇ᵥL(x, y, v)
  Aᵢpˣ + √(μ)e⁻ᵛ∘pᵛ = −(cᵢ − √(μ)e⁻ᵛ)
```

### Matrix equation

Group them into a matrix equation.

```
  [H   −Aₑᵀ  −√(μ)Aᵢᵀeᵛ][pˣ]    [∇f − Aₑᵀy − √(μ)Aᵢᵀeᵛ]
  [Aₑ   0         0    ][pʸ] = −[          cₑ         ]
  [Aᵢ   0     √(μ)e⁻ᵛ  ][pᵛ]    [    cᵢ − √(μ)e⁻ᵛ     ]
```

Invert pʸ.

```
  [H   Aₑᵀ  −√(μ)Aᵢᵀeᵛ][ pˣ]    [∇f − Aₑᵀy − √(μ)Aᵢᵀeᵛ]
  [Aₑ   0       0     ][−pʸ] = −[         cₑ          ]
  [Aᵢ   0    √(μ)e⁻ᵛ  ][ pᵛ]    [    cᵢ − √(μ)e⁻ᵛ     ]
```

Solve the third row for pᵛ.

```
  Aᵢpˣ + √(μ)e⁻ᵛ∘pᵛ = −cᵢ + √(μ)e⁻ᵛ
  √(μ)e⁻ᵛ∘pᵛ = −Aᵢpˣ − cᵢ + √(μ)e⁻ᵛ
  pᵛ = −1/√(μ) Aᵢeᵛ∘pˣ − 1/√(μ) eᵛ∘cᵢ + e
  pᵛ = e − 1/√(μ) eᵛ∘(Aᵢpˣ + cᵢ)
```

Substitute the explicit formula for pᵛ into the first row.

```
  Hpˣ − Aₑᵀpʸ − √(μ)Aᵢᵀeᵛ∘pᵛ = −∇f + Aₑᵀy + √(μ)Aᵢᵀeᵛ
  Hpˣ − Aₑᵀpʸ − √(μ)Aᵢᵀeᵛ∘(e − 1/√(μ) eᵛ∘(Aᵢpˣ + cᵢ)) = −∇f + Aₑᵀy + √(μ)Aᵢᵀeᵛ
```

Expand and simplify.

```
  Hpˣ − Aₑᵀpʸ − Aᵢᵀeᵛ∘(√(μ) − eᵛ∘(Aᵢpˣ + cᵢ)) = −∇f + Aₑᵀy + √(μ)Aᵢᵀeᵛ
  Hpˣ − Aₑᵀpʸ − √(μ)Aᵢᵀeᵛ + Aᵢᵀe²ᵛ∘(Aᵢpˣ + cᵢ) = −∇f + Aₑᵀy + √(μ)Aᵢᵀeᵛ
  Hpˣ − Aₑᵀpʸ − √(μ)Aᵢᵀeᵛ + Aᵢᵀdiag(e²ᵛ)Aᵢpˣ + Aᵢᵀe²ᵛ∘cᵢ = −∇f + Aₑᵀy + √(μ)Aᵢᵀeᵛ
  Hpˣ − Aₑᵀpʸ + Aᵢᵀdiag(e²ᵛ)Aᵢpˣ + Aᵢᵀe²ᵛ∘cᵢ = −∇f + Aₑᵀy + 2√(μ)Aᵢᵀeᵛ
  Hpˣ − Aₑᵀpʸ + Aᵢᵀdiag(e²ᵛ)Aᵢpˣ = −∇f + Aₑᵀy + 2√(μ)Aᵢᵀeᵛ − Aᵢᵀe²ᵛ∘cᵢ
  (Hpˣ + Aᵢᵀdiag(e²ᵛ)Aᵢ)pˣ − Aₑᵀpʸ = −∇f + Aₑᵀy + 2√(μ)Aᵢᵀeᵛ − Aᵢᵀe²ᵛ∘cᵢ
  (Hpˣ + Aᵢᵀdiag(e²ᵛ)Aᵢ)pˣ − Aₑᵀpʸ = −∇f + Aₑᵀy + Aᵢᵀ(2√(μ)eᵛ − e²ᵛ∘cᵢ)
```

Substitute the new first and third rows into the system.

```
  [H + Aᵢᵀdiag(e²ᵛ)Aᵢ  Aₑᵀ  0][ pˣ]    [∇f − Aₑᵀy − Aᵢᵀ(2√(μ)eᵛ − e²ᵛ∘cᵢ)]
  [        Aₑ           0   0][−pʸ] = −[               cₑ                ]
  [        0            0   I][ pᵛ]    [    e − 1/√(μ) eᵛ∘(Aᵢpˣ + cᵢ)    ]
```

Eliminate the third row and column.

```
  [H + Aᵢᵀdiag(e²ᵛ)Aᵢ  Aₑᵀ][ pˣ] = −[∇f − Aₑᵀy − Aᵢᵀ(2√(μ)eᵛ − e²ᵛ∘cᵢ)]
  [        Aₑ           0 ][−pʸ]    [               cₑ                ]
```

### Final results

In summary, the reduced 2x2 block system gives the iterates pₖˣ and pₖʸ.

```
  [H + Aᵢᵀdiag(e²ᵛ)Aᵢ  Aₑᵀ][ pˣ] = −[∇f − Aₑᵀy − Aᵢᵀ(2√(μ)eᵛ − e²ᵛ∘cᵢ)]
  [        Aₑ           0 ][−pʸ]    [               cₑ                ]
```

The iterate pᵛ is given by

```
  pᵛ = e − 1/√(μ) eᵛ∘(Aᵢpˣ + cᵢ)
```

The iterates are applied like so

```
  xₖ₊₁ = xₖ + αₖpₖˣ
  yₖ₊₁ = yₖ + αₖpₖʸ
  vₖ₊₁ = asinh(sinh(vₖ) + αₖ cosh(vₖ)∘pₖᵛ)
```

The v update is a linear step in u = z − s followed by the softplus retraction of [^8] back onto the central path Sz = μe.

```
  u = z − s = 2√(μ)sinh(v)
  pᵘ = (z + s)∘pᵛ = 2√(μ)cosh(v)∘pᵛ
  uₖ₊₁ = uₖ + αₖpₖᵘ
  zₖ₊₁ = (uₖ₊₁ + √(uₖ₊₁² + 4μ))/2
  sₖ₊₁ = (−uₖ₊₁ + √(uₖ₊₁² + 4μ))/2
```

The step is approximately linear in whichever of s and z is larger, and the smaller one follows from Sz = μe. The linearized slack step is

```
  pˢ = −s∘pᵛ
```

x and v share a step size because v parameterizes the slack variables s = √(μ)e⁻ᵛ, which are part of the primal step. αₖ is found via backtracking line search starting from the fraction-to-the-boundary rule for the linearized slack step

```
  αₖᵐᵃˣ = max(α ∈ (0, 1] : sₖ + αpₖˢ ≥ (1−τ)sₖ)
        = min(1, τ/max(pₖᵛ))
```

where τ = 0.995. Only slacks with pᵢᵛ > 0 approach the boundary, so slacks that need to grow don't limit the step. If αₖᵐᵃˣ is below the minimum step size, backtracking can't help, so feasibility restoration is invoked. A filter method determines acceptance of the step. The filter's sufficient decrease condition uses the directional derivative of the log-barrier function

```
  ϕ_μ(x, v) = f(x) − μ∑ᵢ ln(sᵢ) = f(x) + μ∑ᵢ vᵢ − μ∑ᵢ ln(√(μ))
  D_ϕ = ∇f(x)ᵀpˣ + μ∑ᵢ pᵢᵛ
```

Local infeasibility is only declared when the feasibility restoration phase converges to a minimizer of the constraint violation that still violates the constraints; testing for infeasibility at arbitrary iterates risks false positives. See section 3.3, p. 14 of [^2].

## Problem scaling

Sleipnir scales the cost and constraints to improve numerical stability. The cost and each constraint are scaled so that the largest gradient component at the starting point is at most `gₘₐₓ`. For an initial point `x₀`, define

```
  d_f    = min(1, gₘₐₓ / ‖∇f(x₀)‖_∞)
  d_c[j] = min(1, gₘₐₓ / ‖∇cⱼ(x₀)‖_∞)
```

where `D_c = diag(d_c)` and `A = ∂c/∂x` is the constraint Jacobian. The scaled Lagrangian is:

```
  L(x, λ) = d_f f(x) + λᵀ D_c c(x)
```

The Hessian of the scaled Lagrangian with respect to `x` is:

```
  ∇²ₓₓL(x, λ) = d_f ∇²ₓₓf(x) + Σᵢ (D_c λ)ᵢ ∇²ₓₓcᵢ(x)
```

Recall that the original KKT matrix is:

```
  [∇²ₓₓL  Aᵀ]
  [  A    0 ]
```

Scaling the KKT matrix for this problem gives:

```
  [Dₓ⁻¹ ∇²ₓₓL Dₓ⁻¹  Dₓ⁻¹ Aᵀ D_c]
  [  D_c A Dₓ⁻¹          0     ]
```

With `Dₓ = I`, this reduces to:

```
  [∇²ₓₓL  Aᵀ D_c]
  [D_c A    0   ]
```

Expanding `∇²ₓₓL` yields:

```
  [d_f ∇²ₓₓf + Σᵢ (D_c λ)ᵢ ∇²ₓₓcᵢ    Aᵀ D_c]
  [            D_c A                   0   ]
```

where `D_c A` replaces `A` and `d_f ∇²ₓₓf + Σᵢ (D_c λ)ᵢ ∇²ₓₓcᵢ` replaces `∇²ₓₓf + ∇²ₓₓc` in the original KKT matrix.

The algorithm is described in more detail in section 3.8 of [^2].

## Manifold optimization

Decision variables created with the following functions lie on a manifold M embedded in ℝⁿ.

| Function                                    | Manifold                       |
| ------------------------------------------- | ------------------------------ |
| `Problem::unit_vector_decision_variable(n)` | Sⁿ⁻¹, as unit vectors in ℝⁿ    |
| `Problem::rotation2_decision_variable()`    | SO(2), as unit complex numbers |
| `Problem::rotation3_decision_variable()`    | SO(3), as unit quaternions     |
| `Problem::pose2_decision_variable()`        | SE(2), as ℝ² × SO(2)           |
| `Problem::pose3_decision_variable()`        | SE(3), as ℝ³ × SO(3)           |
| `Problem::similarity2_decision_variable()`  | Sim(2), as ℝ² × SO(2) × ℝ      |
| `Problem::similarity3_decision_variable()`  | Sim(3), as ℝ³ × SO(3) × ℝ      |
| `Problem::manifold_decision_variable(M)`    | M, any `Manifold`              |

### Retractions

Each iterate x is stored in the ambient space ℝⁿ, but steps p are taken in the k-dimensional tangent space of M at x. A retraction Rₓ(p) maps a tangent vector back onto M, with Rₓ(0) = x and a differential at p = 0 that is the identity on the tangent space (definition 3.47 of [^3]). Euclidean decision variables use Rₓ(p) = x + p.

### Derivatives in the tangent space

Each iteration takes a Newton step on f(Rₓ(p)) and c(Rₓ(p)) as functions of p, with derivatives evaluated at p = 0. With J = ∂R/∂p at p = 0, the chain rule gives

```
  ∇ₚf = Jᵀ∇ₓf
  ∂c/∂p = AJ
  ∇²ₚₚL = Jᵀ∇²ₓₓLJ + Σᵢ (∇ₓL)ᵢ ∇²ₚₚRᵢ
```

These depend on Rₓ only through its first and second derivatives at p = 0, so its second-order Taylor polynomial gives the same derivatives. `Problem` writes each non-Euclidean segment's decision variables as that polynomial in tangent variables p, which stay zero, and autodiff differentiates the cost and constraints with respect to p. The decision variables themselves hold the iterate x. Expressions that are linear or quadratic in x are nonlinear in p, since the polynomial is cubic in x and p.

All the solvers use these tangent-space derivatives in place of the Euclidean ones. The linear system, its inertia, and the step are k-dimensional. The line search evaluates the cost and constraints at ambient trial points Rₓ(αp), and it still updates multipliers and slacks linearly. Feasibility restoration uses the same manifold, extended by the Euclidean relaxation variables.

The line search ends when the step to the trial point becomes negligible:

```
  ‖(Rₓ(αp) − x)/(1 + |x|)‖_∞ < 10ε
```

where the absolute value and division are elementwise. The interior-point method also requires the same of the slack step.

### Feasibility restoration

Feasibility restoration's proximal term ζ/2 logₓ(xᵣ)ᵀDᵣlogₓ(xᵣ) keeps x near the iterate xᵣ it started from. logₓ(xᵣ) is xᵣ − x for Euclidean decision variables, and its norm is the geodesic distance from x to xᵣ on each non-Euclidean segment. The gradient of ½‖logₓ(xᵣ)‖² with respect to the tangent coordinates is −logₓ(xᵣ), so the term's gradient is −ζDᵣlogₓ(xᵣ), and its Hessian is approximated by ζDᵣ, which is exact at x = xᵣ. Dᵣ has entries min(1, 1/xᵣᵢ²) for Euclidean decision variables and 1 for tangent coordinates of non-Euclidean segments, whose ambient entries have magnitude at most 1.

### Manifolds

In each subsection, x denotes the non-Euclidean segment's entries, and logₓ(y) is the Riemannian logarithm in the tangent coordinates of Rₓ.

#### Sⁿ⁻¹

```
  Rₓ(p) = cos‖p‖ x + sin‖p‖ Bp/‖p‖
```

where B is an orthonormal basis for the sphere's tangent space at x, computed from a Householder reflection. This is the exponential map in the coordinates B: x and Bp/‖p‖ are orthonormal, so it moves along the great circle through x in the direction Bp by the angle ‖p‖. Since cos‖p‖ = 1 − ‖p‖²/2 + O(‖p‖⁴) and sin‖p‖/‖p‖ = 1 + O(‖p‖²), its second-order Taylor polynomial is

```
  Rₓ(p) = x + Bp − x‖p‖²/2 + O(‖p‖³)
```

B depends on x, so `Problem` stores it as a parameter it updates with each iterate.

With c = xᵀy and n = ‖Bᵀy‖, a unit vector y is cx + BBᵀy, so the geodesic from x to y has length θ = atan2(n, c) and leaves x along BBᵀy/n:

```
  logₓ(y) = θ/n Bᵀy
```

θ/n is evaluated as 1/c (1 − n²/(3c²)) when n⁴/(5c⁴) < ε, below which the series' remaining terms are negligible.

#### SO(2)

```
  R_z(p) = z exp(ip)
```

where z = cos θ + i sin θ, p is an angle in radians, and exp(ip) is the group exponential of p (equations (25) and (114) of [^4]), so R_z is SO(2)'s exponential map. Its second-order Taylor polynomial is

```
  R_z(p) = z(1 − p²/2 + ip) + O(p³)
```

R_z(p) = w gives exp(ip) = z̄w, so

```
  log_z(w) = atan2(Im(z̄w), Re(z̄w))
```

#### SO(3)

```
  R_q(p) = q exp(p/2)
```

where p is a rotation vector in the body frame, exp(φ) = [cos‖φ‖, sin‖φ‖ φ/‖φ‖] in (w, x, y, z) order, and exp(p/2) is the group exponential of p as a unit quaternion (equations (25) and (132) of [^4]), so R_q is SO(3)'s exponential map. Its second-order Taylor polynomial is

```
  R_q(p) = q (1 − ‖p‖²/8, p/2) + O(‖p‖³)
```

R_q(p) = y gives exp(p/2) = q⁻¹y = r. Choosing the sign of r so r_w ≥ 0, with n = ‖r_u‖ and θ = atan2(n, r_w),

```
  log_q(y) = 2θ/n r_u
```

which is the geodesic distance 2θ times the unit rotation axis. 2θ/n is evaluated as 2/r_w (1 − n²/(3r_w²)) when n⁴/(5r_w⁴) < ε.

#### SE(2) and SE(3)

Poses use the product retraction (t + pₜ, R_r(p_r)), where t is the translation, r is the rotation (z for SE(2) and q for SE(3)), and pₜ and p_r are the translation and rotation parts of p. The translation is Euclidean, and the rotation uses its SO(2) or SO(3) retraction.

#### Sim(2) and Sim(3)

Similarity transforms store a log scale σ, with scale s = exp(σ), and use the product retraction (t + pₜ, R_r(p_r), σ + p_σ), where p_σ is the log scale part of p. Like the translation, the log scale is Euclidean.

### Constraints on manifold variables

`operator==` on `UnitVector`, `Rotation2`, `Rotation3`, `Pose2`, and `Pose3` constrains the logarithm of the relative value. That gives one equation per tangent dimension, with Jacobian I at the solution:

```
  Rotation2:  angle(z₂⁻¹ z₁) = 0                   (1 equation)
  Rotation3:  rotation vector of q₂⁻¹ q₁ = 0       (3 equations)
  UnitVector: Bᵀ log_b(a) = 0                      (n − 1 equations)
  Pose2/3:    translations equal, rotations equal
```

log_b(a) = atan2(‖r‖, a·b)/‖r‖ r with r = a − (a·b)b (equation (10.6) of [^3]) is undefined for exactly opposite unit vectors. B is an orthonormal basis of b's tangent space from a Householder reflection built around b's value when the constraint is created. If b is constant, B is exact. If b is a decision variable, B stays valid unless b moves to a single point more than 90° from that value.

### Exponential and logarithm maps

`Rotation2(angle)` and `Rotation3(rvec)` are the exponential maps of SO(2) and SO(3), and `Twist2::exp()`/`Twist3::exp()` and `Pose2::log()`/`Pose3::log()` are the exponential and logarithm maps of SE(2) and SE(3). A twist ξ = (ρ, φ) with linear part ρ and angular part φ maps to the pose with rotation exp(φ) and translation Vρ, where

```
  SE(2): V = [A  −B]   A = sin θ/θ, B = (1 − cos θ)/θ
             [B   A]
  SE(3): V = I + (1 − cos θ)/θ² Φ + (θ − sin θ)/θ³ Φ²
```

with θ = φ in SE(2), θ = ‖φ‖ in SE(3), and Φ the cross product matrix of φ. See equations (132) and (76) of [^5]. The logarithm inverts V with

```
  SE(2): V⁻¹ = [ α   θ/2]   α = (θ/2) cot(θ/2)
               [−θ/2  α ]
  SE(3): V⁻¹ = I − Φ/2 + (1 − (θ/2) cot(θ/2))/θ² Φ²
```

which are equations (135) and (85) of [^5] with their coefficients simplified.

The coefficients are 0/0 at θ = 0, and computing them through θ = √(θ²) makes their derivatives infinite there, so they're evaluated as power series in θ² for θ² < 1 and in closed form otherwise. With 11 terms, each series' truncation error is below ε.

`SimilarityTwist2::exp()`/`SimilarityTwist3::exp()` and `Similarity2::log()`/`Similarity3::log()` are the exponential and logarithm maps of Sim(2) and Sim(3). A similarity twist (ρ, φ, σ) with linear part ρ, angular part φ, and log-scale part σ maps to the similarity transform with rotation exp(φ), log scale σ, and translation Wρ, where W = ∫₀¹ e^(σt) R(tφ) dt is

```
  Sim(2): W = f(λ) as a complex number, f(λ) = (e^λ − 1)/λ, λ = σ + iθ
  Sim(3): W = A I + B Φ + C Φ²
```

with

```
  A = ∫₀¹ e^(σt) dt = (e^σ − 1)/σ
  B = 1/θ ∫₀¹ e^(σt) sin θt dt
  C = 1/θ² ∫₀¹ e^(σt) (1 − cos θt) dt
```

In 3D, W scales the rotation axis by A and multiplies the plane perpendicular to it by f(λ), so

```
  Sim(2): ρ = conj(f) t/|f|²
  Sim(3): W⁻¹ = I/A − B/|f|² Φ + (B² − Re(f) C)/(A|f|²) Φ²
```

f(λ) is nonzero for θ in [0, π], and A is positive, so both inverses exist. In 2D, f(λ) is evaluated directly, as a power series in λ for σ² + θ² < 1 and in closed form otherwise. In 3D, f(λ) = A − θ²C + iθB, and A, B, and C are evaluated as power series in σ and θ² for σ² + θ² < 1, using the recurrences of λⁿ's real and imaginary parts so no term divides by θ. Otherwise, they're evaluated in closed form, with C written as (A − Re f)/θ² for θ² ≥ σ² and with a σ denominator otherwise, so neither divides by a small quantity. A itself is a power series in σ for σ² < 1. With 20 terms, each series' truncation error is below ε.

## Works cited

[^1]: Nocedal, J. and Wright, S. "Numerical Optimization", 2nd. ed., Ch. 19. Springer, 2006.

[^2]: Wächter, A. and Biegler, L. "On the implementation of an interior-point filter line-search algorithm for large-scale nonlinear programming", 2005. [http://cepac.cheme.cmu.edu/pasilectures/biegler/ipopt.pdf](http://cepac.cheme.cmu.edu/pasilectures/biegler/ipopt.pdf)

[^3]: Boumal, N. "An Introduction to Optimization on Smooth Manifolds". Cambridge University Press, 2023. [https://www.nicolasboumal.net/book/](https://www.nicolasboumal.net/book/)

[^4]: Solà, J., Deray, J., and Atchuthan, D. "A micro Lie theory for state estimation in robotics", 2021. [https://arxiv.org/abs/1812.01537](https://arxiv.org/abs/1812.01537)

[^5]: Eade, E. "Lie Groups for 2D and 3D Transformations", 2017. [https://www.ethaneade.com/lie.pdf](https://www.ethaneade.com/lie.pdf)

[^6]: Celledoni, E., Marthinsen, H., and Owren, B. "An introduction to Lie group integrators – basics, new developments and applications", §2.1, 2012. [https://arxiv.org/abs/1207.0069](https://arxiv.org/abs/1207.0069)

[^7]: Permenter, F. "Log-domain interior-point methods for convex quadratic programming", 2022. [https://arxiv.org/pdf/2212.02294](https://arxiv.org/pdf/2212.02294)

[^8]: Arrizabalaga, J., Tracy, K., and Manchester, Z. "A Differentiable Interior-Point Method in Single Precision", 2026. [https://arxiv.org/pdf/2605.17913](https://arxiv.org/pdf/2605.17913)
