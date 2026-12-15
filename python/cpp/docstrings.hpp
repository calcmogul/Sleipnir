#pragma once

/*
  This file contains docstrings for use in the Python bindings.
  Do not edit! They were automatically extracted by pybind11_mkdoc.
 */

#define MKD_EXPAND(x)                                      x
#define MKD_COUNT(_1, _2, _3, _4, _5, _6, _7, COUNT, ...)  COUNT
#define MKD_VA_SIZE(...)                                   MKD_EXPAND(MKD_COUNT(__VA_ARGS__, 7, 6, 5, 4, 3, 2, 1, 0))
#define MKD_CAT1(a, b)                                     a ## b
#define MKD_CAT2(a, b)                                     MKD_CAT1(a, b)
#define MKD_DOC1(n1)                                       mkd_doc_##n1
#define MKD_DOC2(n1, n2)                                   mkd_doc_##n1##_##n2
#define MKD_DOC3(n1, n2, n3)                               mkd_doc_##n1##_##n2##_##n3
#define MKD_DOC4(n1, n2, n3, n4)                           mkd_doc_##n1##_##n2##_##n3##_##n4
#define MKD_DOC5(n1, n2, n3, n4, n5)                       mkd_doc_##n1##_##n2##_##n3##_##n4##_##n5
#define MKD_DOC6(n1, n2, n3, n4, n5, n6)                   mkd_doc_##n1##_##n2##_##n3##_##n4##_##n5##_##n6
#define MKD_DOC7(n1, n2, n3, n4, n5, n6, n7)               mkd_doc_##n1##_##n2##_##n3##_##n4##_##n5##_##n6##_##n7
#define DOC(...)                                           MKD_EXPAND(MKD_EXPAND(MKD_CAT2(MKD_DOC, MKD_VA_SIZE(__VA_ARGS__)))(__VA_ARGS__))

#if defined(__GNUG__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-variable"
#endif


constexpr char mkd_doc_formatter[] = R"doc(Formatter for ExpressionType.)doc";

constexpr char mkd_doc_formatter_2[] = R"doc(Formatter for ExitStatus.)doc";

constexpr char mkd_doc_formatter_format[] =
R"doc(Formats ExpressionType.

Args:
    type: Expression type.
    ctx: Format context.

Template Args:
    FmtContext: Format context type.

Returns:
    Format context iterator.

)doc";

constexpr char mkd_doc_formatter_format_2[] =
R"doc(Formats ExitStatus.

Args:
    exit_status: Exit status.
    ctx: Format context.

Template Args:
    FmtContext: Format context type.

Returns:
    Format context iterator.

)doc";

constexpr char mkd_doc_formatter_m_underlying[] = R"doc()doc";

constexpr char mkd_doc_formatter_m_underlying_2[] = R"doc()doc";

constexpr char mkd_doc_formatter_parse[] =
R"doc(Parse format string.

Args:
    ctx: Format parse context.

Returns:
    Format parse context iterator.

)doc";

constexpr char mkd_doc_formatter_parse_2[] =
R"doc(Parses format string.

Args:
    ctx: Format parse context.

Returns:
    Format parse context iterator.

)doc";

constexpr char mkd_doc_slp[] = R"doc()doc";

constexpr char mkd_doc_slp_2[] = R"doc()doc";

constexpr char mkd_doc_slp_3[] = R"doc()doc";

constexpr char mkd_doc_slp_4[] = R"doc()doc";

constexpr char mkd_doc_slp_5[] = R"doc()doc";

constexpr char mkd_doc_slp_6[] = R"doc()doc";

constexpr char mkd_doc_slp_7[] = R"doc()doc";

constexpr char mkd_doc_slp_8[] = R"doc()doc";

constexpr char mkd_doc_slp_9[] = R"doc()doc";

constexpr char mkd_doc_slp_10[] = R"doc()doc";

constexpr char mkd_doc_slp_11[] = R"doc()doc";

constexpr char mkd_doc_slp_12[] = R"doc()doc";

constexpr char mkd_doc_slp_13[] = R"doc()doc";

constexpr char mkd_doc_slp_14[] = R"doc()doc";

constexpr char mkd_doc_slp_15[] = R"doc()doc";

constexpr char mkd_doc_slp_16[] = R"doc()doc";

constexpr char mkd_doc_slp_17[] = R"doc()doc";

constexpr char mkd_doc_slp_18[] = R"doc()doc";

constexpr char mkd_doc_slp_19[] = R"doc()doc";

constexpr char mkd_doc_slp_20[] = R"doc()doc";

constexpr char mkd_doc_slp_21[] = R"doc()doc";

constexpr char mkd_doc_slp_22[] = R"doc()doc";

constexpr char mkd_doc_slp_23[] = R"doc()doc";

constexpr char mkd_doc_slp_24[] = R"doc()doc";

constexpr char mkd_doc_slp_25[] = R"doc()doc";

constexpr char mkd_doc_slp_26[] = R"doc()doc";

constexpr char mkd_doc_slp_27[] = R"doc()doc";

constexpr char mkd_doc_slp_Complex[] =
R"doc(A complex-valued autodiff expression.

Template Args:
    Scalar_: Scalar type. std::complex is only specified for floating-
             point types.)doc";

constexpr char mkd_doc_slp_Complex_Complex[] = R"doc(Constructs a linear Complex with a value of zero.)doc";

constexpr char mkd_doc_slp_Complex_Complex_2[] = R"doc(Constructs an empty Complex.)doc";

constexpr char mkd_doc_slp_Complex_Complex_3[] =
R"doc(Constructs a Complex from a scalar type.

Args:
    value: The value of the Complex.

)doc";

constexpr char mkd_doc_slp_Complex_Complex_4[] =
R"doc(Constructs a Complex from a floating-point type.

Args:
    value: The value of the Complex.

)doc";

constexpr char mkd_doc_slp_Complex_Complex_5[] =
R"doc(Constructs a Complex from an integral type.

Args:
    value: The value of the Complex.

)doc";

constexpr char mkd_doc_slp_Complex_Complex_6[] =
R"doc(Constructs a Complex from a std::complex.

Args:
    value: The value of the Complex.

)doc";

constexpr char mkd_doc_slp_Complex_Complex_7[] =
R"doc(Constructs a Complex from a Real with an imaginary part of zero.

Args:
    real: The real part of the Complex.

)doc";

constexpr char mkd_doc_slp_Complex_Complex_8[] =
R"doc(Constructs a Complex from its real and imaginary parts.

Args:
    real: The real part of the Complex.
    imag: The imaginary part of the Complex.

)doc";

constexpr char mkd_doc_slp_Complex_imag[] =
R"doc(Returns the imaginary part.

Returns:
    The imaginary part.

)doc";

constexpr char mkd_doc_slp_Complex_imag_2[] =
R"doc(Returns the imaginary part.

Returns:
    The imaginary part.

)doc";

constexpr char mkd_doc_slp_Complex_m_imag[] = R"doc(The imaginary part)doc";

constexpr char mkd_doc_slp_Complex_m_real[] = R"doc(The real part)doc";

constexpr char mkd_doc_slp_Complex_operator_assign[] =
R"doc(Assignment operator for scalar.

Args:
    value: The value of the Complex.

Returns:
    This variable.

)doc";

constexpr char mkd_doc_slp_Complex_operator_assign_2[] =
R"doc(Assignment operator for std::complex.

Args:
    value: The value of the Complex.

Returns:
    This variable.

)doc";

constexpr char mkd_doc_slp_Complex_operator_iadd[] =
R"doc(Complex compound addition operator.

Args:
    rhs: Operator right-hand side.

Template Args:
    RHS: Operator right-hand side type: a ComplexOperand, or a matrix
         of autodiff expressions that converts to a Complex.

Returns:
    Result of addition.

)doc";

constexpr char mkd_doc_slp_Complex_operator_idiv[] =
R"doc(Complex compound division operator.

Args:
    rhs: Operator right-hand side.

Template Args:
    RHS: Operator right-hand side type: a ComplexOperand, or a matrix
         of autodiff expressions that converts to a Complex.

Returns:
    Result of division.

)doc";

constexpr char mkd_doc_slp_Complex_operator_imul[] =
R"doc(Complex compound multiplication operator.

Args:
    rhs: Operator right-hand side.

Template Args:
    RHS: Operator right-hand side type: a ComplexOperand, or a matrix
         of autodiff expressions that converts to a Complex.

Returns:
    Result of multiplication.

)doc";

constexpr char mkd_doc_slp_Complex_operator_isub[] =
R"doc(Complex compound subtraction operator.

Args:
    rhs: Operator right-hand side.

Template Args:
    RHS: Operator right-hand side type: a ComplexOperand, or a matrix
         of autodiff expressions that converts to a Complex.

Returns:
    Result of subtraction.

)doc";

constexpr char mkd_doc_slp_Complex_real[] =
R"doc(Returns the real part.

Returns:
    The real part.

)doc";

constexpr char mkd_doc_slp_Complex_real_2[] =
R"doc(Returns the real part.

Returns:
    The real part.

)doc";

constexpr char mkd_doc_slp_Complex_set_value[] =
R"doc(Sets Complex's internal value.

Args:
    value: The value of the Complex.

)doc";

constexpr char mkd_doc_slp_Complex_type[] =
R"doc(Returns the type of this expression (constant, linear, quadratic, or
nonlinear): the higher-order type of its real and imaginary parts.

Returns:
    The type of this expression.

)doc";

constexpr char mkd_doc_slp_Complex_value[] =
R"doc(Returns the value of this variable.

Returns:
    The value of this variable.

)doc";

constexpr char mkd_doc_slp_DynamicsType[] = R"doc(Enum describing a type of system dynamics constraints.)doc";

constexpr char mkd_doc_slp_DynamicsType_DISCRETE[] = R"doc(The dynamics are a function in the form xₖ₊₁ = f(t, xₖ, uₖ).)doc";

constexpr char mkd_doc_slp_DynamicsType_EXPLICIT_ODE[] = R"doc(The dynamics are a function in the form dx/dt = f(t, x, u).)doc";

constexpr char mkd_doc_slp_EqualityConstraints[] =
R"doc(A vector of equality constraints of the form cₑ(x) = 0.

Template Args:
    Scalar: Scalar type.)doc";

constexpr char mkd_doc_slp_EqualityConstraints_2[] =
R"doc(A vector of equality constraints of the form cₑ(x) = 0.

Template Args:
    Scalar: Scalar type.)doc";

constexpr char mkd_doc_slp_EqualityConstraints_EqualityConstraints[] =
R"doc(Concatenates multiple equality constraints.

Args:
    equality_constraints: The list of EqualityConstraints to
                          concatenate.

)doc";

constexpr char mkd_doc_slp_EqualityConstraints_EqualityConstraints_2[] =
R"doc(Constructs an equality constraint from a left and right side.

The standard form for equality constraints is c(x) = 0. This function
takes a constraint of the form lhs = rhs and converts it to lhs - rhs
= 0.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Template Args:
    LHS: Left-hand side type.
    RHS: Right-hand side type.

)doc";

constexpr char mkd_doc_slp_EqualityConstraints_constraints[] = R"doc(A vector of scalar equality constraints.)doc";

constexpr char mkd_doc_slp_EqualityConstraints_operator_bool[] = R"doc(Implicit conversion operator to bool.)doc";

constexpr char mkd_doc_slp_ExitStatus[] = R"doc(Solver exit status. Negative values indicate failure.)doc";

constexpr char mkd_doc_slp_ExitStatus_CALLBACK_REQUESTED_STOP[] =
R"doc(The solver returned its solution so far after the user requested a
stop.)doc";

constexpr char mkd_doc_slp_ExitStatus_DIVERGING_ITERATES[] =
R"doc(The solver encountered diverging primal iterates xₖ and/or sₖ and gave
up.)doc";

constexpr char mkd_doc_slp_ExitStatus_FACTORIZATION_FAILED[] = R"doc(The linear system factorization failed.)doc";

constexpr char mkd_doc_slp_ExitStatus_FEASIBILITY_RESTORATION_FAILED[] =
R"doc(The solver failed to reach the desired tolerance, and feasibility
restoration failed to converge.)doc";

constexpr char mkd_doc_slp_ExitStatus_GLOBALLY_INFEASIBLE[] =
R"doc(The problem setup frontend determined the problem to have an empty
feasible region.)doc";

constexpr char mkd_doc_slp_ExitStatus_LINE_SEARCH_FAILED[] =
R"doc(The backtracking line search failed, and the problem isn't locally
infeasible.)doc";

constexpr char mkd_doc_slp_ExitStatus_LOCALLY_INFEASIBLE[] =
R"doc(The solver determined the problem to be locally infeasible and gave
up.)doc";

constexpr char mkd_doc_slp_ExitStatus_MAX_ITERATIONS_EXCEEDED[] =
R"doc(The solver returned its solution so far after exceeding the maximum
number of iterations.)doc";

constexpr char mkd_doc_slp_ExitStatus_NONFINITE_INITIAL_GUESS[] =
R"doc(The solver encountered nonfinite initial cost, constraints, or
derivatives and gave up.)doc";

constexpr char mkd_doc_slp_ExitStatus_SUCCESS[] = R"doc(Solved the problem to the desired tolerance.)doc";

constexpr char mkd_doc_slp_ExitStatus_TIMEOUT[] =
R"doc(The solver returned its solution so far after exceeding the maximum
elapsed wall clock time.)doc";

constexpr char mkd_doc_slp_ExitStatus_TOO_FEW_DOFS[] = R"doc(The solver determined the problem to be overconstrained and gave up.)doc";

constexpr char mkd_doc_slp_ExpressionType[] =
R"doc(Expression type.

Used for autodiff caching.)doc";

constexpr char mkd_doc_slp_ExpressionType_CONSTANT[] = R"doc(The expression is a constant.)doc";

constexpr char mkd_doc_slp_ExpressionType_LINEAR[] = R"doc(The expression is composed of linear and lower-order operators.)doc";

constexpr char mkd_doc_slp_ExpressionType_NONE[] = R"doc(There is no expression.)doc";

constexpr char mkd_doc_slp_ExpressionType_NONLINEAR[] = R"doc(The expression is composed of nonlinear and lower-order operators.)doc";

constexpr char mkd_doc_slp_ExpressionType_PARAMETER[] = R"doc(The expression is composed of parameters and constants.)doc";

constexpr char mkd_doc_slp_ExpressionType_QUADRATIC[] = R"doc(The expression is composed of quadratic and lower-order operators.)doc";

constexpr char mkd_doc_slp_Gradient[] =
R"doc(This class calculates the gradient of an expression with respect to a
vector of variables.

The gradient is only recomputed if the expression is quadratic or
higher order.

Template Args:
    Scalar: Scalar type.)doc";

constexpr char mkd_doc_slp_Gradient_2[] = R"doc()doc";

constexpr char mkd_doc_slp_Gradient_Gradient[] =
R"doc(Constructs a Gradient object.

Args:
    expression: Expression of which to compute the gradient.
    wrt: Variable with respect to which to compute the gradient.

)doc";

constexpr char mkd_doc_slp_Gradient_Gradient_2[] =
R"doc(Constructs a Gradient object.

Args:
    expression: Expression of which to compute the gradient.
    wrt: Vector of variables with respect to which to compute the
         gradient.

)doc";

constexpr char mkd_doc_slp_Gradient_expression[] =
R"doc(Returns the gradient as an autodiff expression.

Use it to build costs and constraints that contain derivatives. To get
numbers, use value() instead.

Returns:
    The gradient.

)doc";

constexpr char mkd_doc_slp_Gradient_m_g[] = R"doc()doc";

constexpr char mkd_doc_slp_Gradient_m_jacobian[] = R"doc()doc";

constexpr char mkd_doc_slp_Gradient_value[] =
R"doc(Evaluates the gradient at wrt's value.

Returns:
    The gradient at wrt's value.

)doc";

constexpr char mkd_doc_slp_Hessian[] =
R"doc(This class calculates the Hessian of an expression with respect to a
vector of variables.

The gradient tree is cached so subsequent Hessian calculations are
faster, and the Hessian is only recomputed if the expression is
nonlinear or its quadratic coefficients depend on parameters.

Template Args:
    Scalar: Scalar type.
    UpLo: Which part of the Hessian to compute (Lower or Lower |
          Upper). Default is Lower | Upper.)doc";

constexpr char mkd_doc_slp_Hessian_2[] = R"doc()doc";

constexpr char mkd_doc_slp_Hessian_3[] = R"doc()doc";

constexpr char mkd_doc_slp_Hessian_Hessian[] =
R"doc(Constructs a Hessian object.

Args:
    expression: Expression of which to compute the Hessian.
    wrt: Variable with respect to which to compute the Hessian.

)doc";

constexpr char mkd_doc_slp_Hessian_Hessian_2[] =
R"doc(Constructs a Hessian object.

Args:
    expression: Expression of which to compute the Hessian.
    wrt: Vector of variables with respect to which to compute the
         Hessian.

)doc";

constexpr char mkd_doc_slp_Hessian_expression[] =
R"doc(Returns the Hessian as an autodiff expression.

Use it to build costs and constraints that contain derivatives. To get
numbers, use value() instead.

Returns:
    The Hessian.

)doc";

constexpr char mkd_doc_slp_Hessian_m_H[] = R"doc()doc";

constexpr char mkd_doc_slp_Hessian_m_cached_triplets[] = R"doc()doc";

constexpr char mkd_doc_slp_Hessian_m_expressions[] = R"doc()doc";

constexpr char mkd_doc_slp_Hessian_m_nonlinear_rows[] = R"doc()doc";

constexpr char mkd_doc_slp_Hessian_m_output_lists[] = R"doc(List of output rows as column-node pairs)doc";

constexpr char mkd_doc_slp_Hessian_m_top_lists[] =
R"doc(List of topologically sorted graphs from parent to child, one for each
row)doc";

constexpr char mkd_doc_slp_Hessian_m_wrt[] = R"doc()doc";

constexpr char mkd_doc_slp_Hessian_value[] =
R"doc(Evaluates the Hessian at wrt's value.

Returns:
    The Hessian at wrt's value.

)doc";

constexpr char mkd_doc_slp_InequalityConstraints[] =
R"doc(A vector of inequality constraints of the form cᵢ(x) ≥ 0.

Template Args:
    Scalar: Scalar type.)doc";

constexpr char mkd_doc_slp_InequalityConstraints_2[] =
R"doc(A vector of inequality constraints of the form cᵢ(x) ≥ 0.

Template Args:
    Scalar: Scalar type.)doc";

constexpr char mkd_doc_slp_InequalityConstraints_InequalityConstraints[] =
R"doc(Concatenates multiple inequality constraints.

Args:
    inequality_constraints: The list of InequalityConstraints to
                            concatenate.

)doc";

constexpr char mkd_doc_slp_InequalityConstraints_InequalityConstraints_2[] =
R"doc(Constructs an inequality constraint from a left and right side.

The standard form for inequality constraints is c(x) ≥ 0. This
function takes a constraints of the form lhs ≥ rhs and converts it to
lhs - rhs ≥ 0.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.
    strict: Whether the comparison is strict (lhs > rhs).

Template Args:
    LHS: Left-hand side type.
    RHS: Right-hand side type.

)doc";

constexpr char mkd_doc_slp_InequalityConstraints_constraints[] = R"doc(A vector of scalar inequality constraints.)doc";

constexpr char mkd_doc_slp_InequalityConstraints_operator_bool[] = R"doc(Implicit conversion operator to bool.)doc";

constexpr char mkd_doc_slp_InequalityConstraints_strict[] =
R"doc(Whether each scalar inequality constraint came from a strict
comparison (< or >).

The solver treats strict and non-strict inequality constraints the
same. if_else() and the conversion to bool distinguish them.)doc";

constexpr char mkd_doc_slp_IterationInfo[] =
R"doc(Solver iteration information exposed to an iteration callback.

If some decision variables lie on a manifold (e.g., from
Problem::rotation3_decision_variable()), x is the point in the ambient
space, and the derivatives are with respect to the manifold's tangent
space at x, so they have fewer columns than x has rows.

Template Args:
    Scalar: Scalar type.)doc";

constexpr char mkd_doc_slp_IterationInfo_A_e[] = R"doc(The equality constraint Jacobian.)doc";

constexpr char mkd_doc_slp_IterationInfo_A_i[] = R"doc(The inequality constraint Jacobian.)doc";

constexpr char mkd_doc_slp_IterationInfo_H[] = R"doc(The Hessian of the Lagrangian.)doc";

constexpr char mkd_doc_slp_IterationInfo_g[] = R"doc(The gradient of the cost function.)doc";

constexpr char mkd_doc_slp_IterationInfo_iteration[] = R"doc(The solver iteration.)doc";

constexpr char mkd_doc_slp_IterationInfo_s[] = R"doc(The inequality constraint slack variables.)doc";

constexpr char mkd_doc_slp_IterationInfo_x[] = R"doc(The decision variables.)doc";

constexpr char mkd_doc_slp_IterationInfo_y[] = R"doc(The equality constraint dual variables.)doc";

constexpr char mkd_doc_slp_IterationInfo_z[] = R"doc(The inequality constraint dual variables.)doc";

constexpr char mkd_doc_slp_Jacobian[] =
R"doc(This class calculates the Jacobian of a vector of expressions with
respect to a vector of variables.

The Jacobian is only recomputed if the expression is quadratic or
higher order, or if it's linear with coefficients that depend on
parameters.

Template Args:
    Scalar: Scalar type.)doc";

constexpr char mkd_doc_slp_Jacobian_2[] = R"doc()doc";

constexpr char mkd_doc_slp_Jacobian_3[] = R"doc()doc";

constexpr char mkd_doc_slp_Jacobian_Jacobian[] =
R"doc(Constructs a Jacobian object.

Args:
    expression: Expression of which to compute the Jacobian.
    wrt: Variable with respect to which to compute the Jacobian.

)doc";

constexpr char mkd_doc_slp_Jacobian_Jacobian_2[] =
R"doc(Constructs a Jacobian object.

Args:
    expression: Expression of which to compute the Jacobian.
    wrt: Vector of variables with respect to which to compute the
         Jacobian.

)doc";

constexpr char mkd_doc_slp_Jacobian_Jacobian_3[] =
R"doc(Constructs a Jacobian object.

Args:
    expressions: Vector of expressions of which to compute the
                 Jacobian.
    wrt: Vector of variables with respect to which to compute the
         Jacobian.

)doc";

constexpr char mkd_doc_slp_Jacobian_expression[] =
R"doc(Returns the Jacobian as an autodiff expression.

Use it to build costs and constraints that contain derivatives. To get
numbers, use value() instead.

Returns:
    The Jacobian.

)doc";

constexpr char mkd_doc_slp_Jacobian_m_J[] = R"doc()doc";

constexpr char mkd_doc_slp_Jacobian_m_cached_triplets[] = R"doc(Cached triplets for gradients of linear rows)doc";

constexpr char mkd_doc_slp_Jacobian_m_expressions[] = R"doc()doc";

constexpr char mkd_doc_slp_Jacobian_m_nonlinear_rows[] =
R"doc(List of row indices for nonlinear rows and linear rows with parameters
whose gradients will be computed in value())doc";

constexpr char mkd_doc_slp_Jacobian_m_output_lists[] = R"doc(List of output rows as column-node pairs)doc";

constexpr char mkd_doc_slp_Jacobian_m_top_lists[] =
R"doc(List of topologically sorted graphs from parent to child, one for each
row)doc";

constexpr char mkd_doc_slp_Jacobian_m_wrt[] = R"doc()doc";

constexpr char mkd_doc_slp_Jacobian_value[] =
R"doc(Evaluates the Jacobian at wrt's value.

Returns:
    The Jacobian at wrt's value.

)doc";

constexpr char mkd_doc_slp_Line2[] =
R"doc(A 2D line of autodiff expressions.

Lines are created by Problem::line2_decision_variable(), from
constants, and by transforming lines by poses. A line has no
orientation, so a direction and its negation describe the same line.

A line's tangent coordinates are the angle its direction rotates by,
then the change in its signed distance from the origin.

Template Args:
    Scalar_: Scalar type.)doc";

constexpr char mkd_doc_slp_Line2_Line2[] =
R"doc(Constructs a constant line through a point.

Args:
    point: A point on the line.
    direction: The line's direction, which is normalized.

Precondition:
    direction has nonzero norm.

)doc";

constexpr char mkd_doc_slp_Line2_Line2_2[] = R"doc()doc";

constexpr char mkd_doc_slp_Line2_angle_of[] =
R"doc(Returns the angle of a direction.

Args:
    direction: The direction.

Returns:
    The angle in radians.

Precondition:
    direction has nonzero norm.

)doc";

constexpr char mkd_doc_slp_Line2_closest_point_to_origin[] =
R"doc(Returns the line's closest point to the origin.

Returns:
    The line's closest point to the origin.

)doc";

constexpr char mkd_doc_slp_Line2_direction[] =
R"doc(Returns the line's unit direction.

Returns:
    The line's unit direction.

)doc";

constexpr char mkd_doc_slp_Line2_distance[] =
R"doc(Returns a point's distance from the line.

The distance isn't differentiable on the line. For constraints and
costs that can reach zero distance, use signed_distance().

Args:
    point: The point.

Returns:
    The point's distance from the line.

Precondition:
    point has 2 rows.

)doc";

constexpr char mkd_doc_slp_Line2_m_offset[] = R"doc()doc";

constexpr char mkd_doc_slp_Line2_m_rotation[] = R"doc()doc";

constexpr char mkd_doc_slp_Line2_offset_of[] =
R"doc(Returns the signed offset of the line through a point with a
direction.

The offset is the point's component along the direction rotated by
90°.

Args:
    point: A point on the line.
    direction: The line's direction.

Returns:
    The signed offset.

Precondition:
    direction has nonzero norm.

)doc";

constexpr char mkd_doc_slp_Line2_set_value[] =
R"doc(Sets the line's value.

Args:
    point: A point on the line.
    direction: The line's direction.

Precondition:
    direction has nonzero norm.

)doc";

constexpr char mkd_doc_slp_Line2_signed_distance[] =
R"doc(Returns a point's signed distance from the line.

The distance is positive to the left of direction() and negative to
its right.

Args:
    point: The point.

Returns:
    The point's signed distance from the line.

Precondition:
    point has 2 rows.

)doc";

constexpr char mkd_doc_slp_Line2_tangent_displacement[] = R"doc()doc";

constexpr char mkd_doc_slp_Line2_tangent_variables[] = R"doc()doc";

constexpr char mkd_doc_slp_Line3[] =
R"doc(A 3D line of autodiff expressions.

Lines are created by Problem::line3_decision_variable(), from
constants, and by transforming lines by poses. A line has no
orientation, so a direction and its negation describe the same line.

A line's tangent coordinates are in an orthonormal basis of the plane
orthogonal to its direction. They're the angles its direction tilts by
about the basis vectors, then the components of its closest point's
movement along them. The basis isn't unique, so for derivatives in x,
y, and z, use direction() and closest_point_to_origin() instead.

Template Args:
    Scalar_: Scalar type.)doc";

constexpr char mkd_doc_slp_Line3_2[] = R"doc()doc";

constexpr char mkd_doc_slp_Line3_Line3[] =
R"doc(Constructs a constant line through a point.

Args:
    point: A point on the line.
    direction: The line's direction, which is normalized.

Precondition:
    direction has nonzero norm.

)doc";

constexpr char mkd_doc_slp_Line3_Line3_2[] = R"doc()doc";

constexpr char mkd_doc_slp_Line3_Line3_3[] = R"doc()doc";

constexpr char mkd_doc_slp_Line3_closest_point_to_origin[] =
R"doc(Returns the line's closest point to the origin.

Returns:
    The line's closest point to the origin.

)doc";

constexpr char mkd_doc_slp_Line3_direction[] =
R"doc(Returns the line's unit direction.

Returns:
    The line's unit direction.

)doc";

constexpr char mkd_doc_slp_Line3_distance[] =
R"doc(Returns a point's distance from the line.

The distance isn't differentiable on the line.

Args:
    point: The point.

Returns:
    The point's distance from the line.

Precondition:
    point has 3 rows.

)doc";

constexpr char mkd_doc_slp_Line3_frame_of[] =
R"doc(Returns a rotation whose z-axis is a direction.

Args:
    direction: The direction.

Returns:
    The rotation.

Precondition:
    direction has nonzero norm.

)doc";

constexpr char mkd_doc_slp_Line3_m_frame[] = R"doc()doc";

constexpr char mkd_doc_slp_Line3_m_offset[] = R"doc()doc";

constexpr char mkd_doc_slp_Line3_m_rotation[] = R"doc()doc";

constexpr char mkd_doc_slp_Line3_moment[] =
R"doc(Returns the line's moment p × d, where p is any point on the line and
d is its unit direction.

This is the moment about the origin of a unit force acting along the
line. It's normal to the plane through the line and the origin, so
it's orthogonal to every point on the line. Its norm is the line's
distance from the origin.

Returns:
    The line's moment.

)doc";

constexpr char mkd_doc_slp_Line3_offset_of[] =
R"doc(Returns the offset of the line through a point with a direction.

The offset is the point's x and y components in frame_of(direction).

Args:
    point: A point on the line.
    direction: The line's direction.

Returns:
    The offset.

Precondition:
    direction has nonzero norm.

)doc";

constexpr char mkd_doc_slp_Line3_set_value[] =
R"doc(Sets the line's value.

Args:
    point: A point on the line.
    direction: The line's direction.

Precondition:
    direction has nonzero norm.

)doc";

constexpr char mkd_doc_slp_Line3_tangent_displacement[] = R"doc()doc";

constexpr char mkd_doc_slp_Line3_tangent_variables[] = R"doc()doc";

constexpr char mkd_doc_slp_Manifold[] =
R"doc(Base class for manifolds that decision variables can lie on.

Derive from this class to define a manifold, then create decision
variables on it with Problem::manifold_decision_variable().

Template Args:
    Scalar_: Scalar type.)doc";

constexpr char mkd_doc_slp_ManifoldPoint[] =
R"doc(Base class for points on manifolds, like unit vectors, rotations,
poses, similarity transforms, and lines.

A manifold is a set that looks flat up close, like the surface of a
sphere. The tangent space at a point's current value X̄ is the flat
space that approximates the manifold there. For a sphere, it's the
plane that touches the sphere at X̄. A small move away from X̄ is a
vector in the tangent space with one entry per degree of freedom: two
for a point on a sphere and three for a 3D rotation.

Derivatives are defined in terms of small moves, so they use these
vectors. The derivative of a point X with respect to a point Y is a
matrix that maps a small move of Y to the resulting small move of X.
Computing it takes one map in each direction between the manifold and
the tangent space.

For the input Y, a retraction R turns a vector p into a point: Y =
R(p), where R(0) = Ȳ. tangent_variables() returns p. Only decision
variables and parameters have a p, because they're defined as R(p).

For the output X, a chart φ turns a point into a vector: ξ = φ(X),
where φ(X̄) = 0. tangent_displacement() returns ξ. Every point has a
ξ, because ξ is computed from the point itself.

The derivative is the Jacobian ∂ξ/∂p. For example, let A and B be 3D
rotation decision variables and X = AB. X has no p of its own, but its
ξ depends on the p of A and the p of B. The derivative of X with
respect to A is Bᵀ, and the derivative of X with respect to B is the
identity matrix.

Template Args:
    Scalar: Scalar type.)doc";

constexpr char mkd_doc_slp_ManifoldPoint_tangent_displacement[] =
R"doc(Returns this point's displacement ξ = φ(X) from its current value, as
a vector in the tangent space there.

It's an expression of the variables the point depends on, and it's
zero at the current value. Differentiate it to get the point's
derivative.

Returns:
    The displacement.

)doc";

constexpr char mkd_doc_slp_ManifoldPoint_tangent_variables[] =
R"doc(Returns the tangent variables p that move this point along its
manifold.

Differentiate with respect to them to get a derivative with respect to
this point. Translations and log scales are their own tangent
variables.

Returns:
    The tangent variables.

Precondition:
    The point is a decision variable or parameter.

)doc";

constexpr char mkd_doc_slp_ManifoldVariable[] =
R"doc(A decision variable or parameter on a manifold, created by
Problem::manifold_decision_variable() or
Problem::manifold_parameter().

Read and write the point with value() and set_value(). Build the cost
and constraints from expression().

Template Args:
    M: The manifold's type.)doc";

constexpr char mkd_doc_slp_ManifoldVariable_ManifoldVariable[] = R"doc()doc";

constexpr char mkd_doc_slp_ManifoldVariable_cols[] =
R"doc(Returns the number of columns in the point.

Returns:
    The number of columns in the point.

)doc";

constexpr char mkd_doc_slp_ManifoldVariable_expression[] =
R"doc(Returns the point as an expression of its tangent variables.

It's the retraction R(p) described in ManifoldPoint. Build the cost
and constraints from it.

Returns:
    The point as an expression of its tangent variables.

)doc";

constexpr char mkd_doc_slp_ManifoldVariable_m_ambient_coordinates[] = R"doc()doc";

constexpr char mkd_doc_slp_ManifoldVariable_m_expression[] = R"doc()doc";

constexpr char mkd_doc_slp_ManifoldVariable_m_manifold[] = R"doc()doc";

constexpr char mkd_doc_slp_ManifoldVariable_m_tangent_variables[] = R"doc()doc";

constexpr char mkd_doc_slp_ManifoldVariable_rows[] =
R"doc(Returns the number of rows in the point.

Returns:
    The number of rows in the point.

)doc";

constexpr char mkd_doc_slp_ManifoldVariable_set_value[] =
R"doc(Sets the point's value to the manifold's projection of the values.

Args:
    values: The values.

Precondition:
    values has as many rows and columns as the point.

)doc";

constexpr char mkd_doc_slp_ManifoldVariable_tangent_displacement[] = R"doc()doc";

constexpr char mkd_doc_slp_ManifoldVariable_tangent_variables[] = R"doc()doc";

constexpr char mkd_doc_slp_ManifoldVariable_value[] =
R"doc(Returns the point's value.

Returns:
    The point's value.

)doc";

constexpr char mkd_doc_slp_Manifold_Manifold[] =
R"doc(Constructs a manifold.

Args:
    initial_value: The initial value of variables on the manifold.
                   Every point on the manifold is a matrix with this
                   many rows and columns.
    tangent_size: The number of entries in a tangent vector, which is
                  the manifold's number of degrees of freedom.

Precondition:
    tangent_size ≥ 1.

)doc";

constexpr char mkd_doc_slp_Manifold_cols[] =
R"doc(Returns the number of columns in a point.

Returns:
    The number of columns in a point.

)doc";

constexpr char mkd_doc_slp_Manifold_initial_value[] =
R"doc(Returns the initial value of variables on the manifold.

Returns:
    The initial value of variables on the manifold.

)doc";

constexpr char mkd_doc_slp_Manifold_log[] =
R"doc(Returns logₓ(y), a tangent vector at x that points from x toward y.

It must satisfy logₓ(Rₓ(p)) = p for p near 0. ‖logₓ(y)‖ should be the
geodesic distance from x to y.

Args:
    x: The point on the manifold the tangent space is at.
    y: The other point on the manifold.

Returns:
    The tangent vector.

)doc";

constexpr char mkd_doc_slp_Manifold_m_initial_value[] = R"doc()doc";

constexpr char mkd_doc_slp_Manifold_m_tangent_size[] = R"doc()doc";

constexpr char mkd_doc_slp_Manifold_projection[] =
R"doc(Returns the point on the manifold nearest to a matrix.

ManifoldVariable::set_value() uses it to keep values on the manifold.

Args:
    M: The matrix.

Returns:
    The nearest point.

)doc";

constexpr char mkd_doc_slp_Manifold_retraction[] =
R"doc(Returns the retraction Rₓ(αp), which maps a step back onto the
manifold.

It must satisfy Rₓ(0) = x, and its Jacobian ∂R/∂p at p = 0 must have
full column rank. Rₓ(αp) should move x a distance proportional to
α‖p‖, like an exponential map.

Args:
    x: The point on the manifold.
    α: The step size [0, 1].
    p: The tangent vector.

Returns:
    The retracted point.

)doc";

constexpr char mkd_doc_slp_Manifold_retraction_taylor[] =
R"doc(Returns the second-order Taylor polynomial of Rₓ(p) about p = 0, as an
expression of x and p.

It must match retraction() to second order at p = 0.

Args:
    x: The point on the manifold.
    p: The tangent vector.

Returns:
    The polynomial.

)doc";

constexpr char mkd_doc_slp_Manifold_rows[] =
R"doc(Returns the number of rows in a point.

Returns:
    The number of rows in a point.

)doc";

constexpr char mkd_doc_slp_Manifold_tangent_size[] =
R"doc(Returns the number of entries in a tangent vector.

Returns:
    The number of entries in a tangent vector.

)doc";

constexpr char mkd_doc_slp_Matrix[] =
R"doc(A matrix of autodiff expressions.

Template Args:
    Element_: Element type.
    Rows: Number of rows at compile time: 1 or Dynamic.
    Cols: Number of columns at compile time: 1 or Dynamic.)doc";

constexpr char mkd_doc_slp_Matrix_2[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_3[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_4[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_5[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_6[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_7[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_8[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_9[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_H[] =
R"doc(Returns the conjugate transpose of the matrix.

Returns:
    The conjugate transpose of the matrix.

)doc";

constexpr char mkd_doc_slp_Matrix_Matrix[] = R"doc(Constructs an empty Matrix.)doc";

constexpr char mkd_doc_slp_Matrix_Matrix_2[] =
R"doc(Constructs a zero-initialized vector with the given size.

The vector is a row vector if the type has one row, and a column
vector otherwise.

Args:
    size: The number of vector elements.

)doc";

constexpr char mkd_doc_slp_Matrix_Matrix_3[] =
R"doc(Matrix types without a compile-time dimension of 1 can't be
constructed from a size.

Args:
    size: The number of vector elements.

)doc";

constexpr char mkd_doc_slp_Matrix_Matrix_4[] =
R"doc(Constructs a zero-initialized Matrix with the given dimensions.

Args:
    rows: The number of matrix rows.
    cols: The number of matrix columns.

Precondition:
    The dimensions match the compile-time shape.

)doc";

constexpr char mkd_doc_slp_Matrix_Matrix_5[] =
R"doc(Constructs an empty Matrix with the given dimensions.

Args:
    rows: The number of matrix rows.
    cols: The number of matrix columns.

Precondition:
    The dimensions match the compile-time shape.

)doc";

constexpr char mkd_doc_slp_Matrix_Matrix_6[] =
R"doc(Constructs a Matrix from a nested list of elements.

Args:
    list: The nested list of elements.

Precondition:
    Every row has the same number of elements.

Precondition:
    The dimensions match the compile-time shape.

)doc";

constexpr char mkd_doc_slp_Matrix_Matrix_7[] =
R"doc(Constructs a Matrix from a nested list of element values.

This overload is for Python bindings only.

Args:
    list: The nested list of element values.

Precondition:
    Every row has the same number of elements.

Precondition:
    The dimensions match the compile-time shape.

)doc";

constexpr char mkd_doc_slp_Matrix_Matrix_8[] =
R"doc(Constructs a Matrix from a nested list of elements.

This overload is for Python bindings only.

Args:
    list: The nested list of elements.

Precondition:
    Every row has the same number of elements.

Precondition:
    The dimensions match the compile-time shape.

)doc";

constexpr char mkd_doc_slp_Matrix_Matrix_9[] =
R"doc(Constructs a Matrix from an Eigen matrix.

Args:
    values: Eigen matrix of values.

Template Args:
    Derived: Eigen matrix type.

Precondition:
    The dimensions match the compile-time shape.

)doc";

constexpr char mkd_doc_slp_Matrix_Matrix_10[] =
R"doc(Constructs a Matrix from an Eigen diagonal matrix.

Args:
    values: Diagonal matrix of values.

Template Args:
    Derived: Eigen diagonal matrix type.

Precondition:
    The dimensions match the compile-time shape.

)doc";

constexpr char mkd_doc_slp_Matrix_Matrix_11[] =
R"doc(Constructs a complex Matrix from its real and imaginary parts.

Args:
    real: The real part.
    imag: The imaginary part.

Precondition:
    The dimensions match the compile-time shape.

Precondition:
    real and imag have the same dimensions.

)doc";

constexpr char mkd_doc_slp_Matrix_Matrix_12[] =
R"doc(Constructs a complex Matrix from an Eigen matrix of complex constants.

Args:
    values: The matrix.

Template Args:
    T: Eigen dense, sparse, or diagonal matrix type.

Precondition:
    The dimensions match the compile-time shape.

)doc";

constexpr char mkd_doc_slp_Matrix_Matrix_13[] =
R"doc(Constructs a complex Matrix from a real matrix operand.

Args:
    values: The matrix.

Template Args:
    T: Matrix operand type.

Precondition:
    The dimensions match the compile-time shape.

)doc";

constexpr char mkd_doc_slp_Matrix_Matrix_14[] =
R"doc(Constructs a 1x1 Matrix from an element.

Args:
    variable: Element.

)doc";

constexpr char mkd_doc_slp_Matrix_Matrix_15[] =
R"doc(Constructs a 1x1 Matrix from an element.

Args:
    variable: Element.

)doc";

constexpr char mkd_doc_slp_Matrix_Matrix_16[] =
R"doc(Constructs a Matrix from a Submatrix.

Args:
    values: Submatrix of values.

Template Args:
    Mat: Type of the matrix the Submatrix points to.
    R: Number of Submatrix rows at compile time.
    C: Number of Submatrix columns at compile time.

Precondition:
    The dimensions match the compile-time shape.

)doc";

constexpr char mkd_doc_slp_Matrix_Matrix_17[] =
R"doc(Constructs a Matrix from a Matrix with a different compile-time shape.

Args:
    values: Matrix of values.

Template Args:
    R: Number of rows of the other Matrix at compile time.
    C: Number of columns of the other Matrix at compile time.

Precondition:
    The dimensions match the compile-time shape.

)doc";

constexpr char mkd_doc_slp_Matrix_Matrix_18[] =
R"doc(Constructs a Matrix from the elements and dimensions of a Matrix with
any compile-time shape.

Args:
    storage: The other Matrix's elements and dimensions.

)doc";

constexpr char mkd_doc_slp_Matrix_Matrix_19[] =
R"doc(Constructs a column vector from an element array.

Args:
    values: Element array of values.

Precondition:
    The dimensions match the compile-time shape.

)doc";

constexpr char mkd_doc_slp_Matrix_Matrix_20[] =
R"doc(Constructs a Matrix from an element array.

Args:
    values: Element array of values.
    rows: The number of matrix rows.
    cols: The number of matrix columns.

Precondition:
    The dimensions match the compile-time shape.

Precondition:
    values.size() = rows · cols.

)doc";

constexpr char mkd_doc_slp_Matrix_T[] =
R"doc(Returns the transpose of the matrix.

Returns:
    The transpose of the matrix.

)doc";

constexpr char mkd_doc_slp_Matrix_begin[] =
R"doc(Returns begin iterator.

Returns:
    Begin iterator.

)doc";

constexpr char mkd_doc_slp_Matrix_begin_2[] =
R"doc(Returns const begin iterator.

Returns:
    Const begin iterator.

)doc";

constexpr char mkd_doc_slp_Matrix_block[] =
R"doc(Returns a block of the matrix.

Args:
    row_offset: The row offset of the block selection.
    col_offset: The column offset of the block selection.
    block_rows: The number of rows in the block selection.
    block_cols: The number of columns in the block selection.

Returns:
    A block of the matrix.

Precondition:
    0 ≤ row_offset ≤ rows().

Precondition:
    0 ≤ col_offset ≤ cols().

Precondition:
    0 ≤ block_rows ≤ rows() − row_offset.

Precondition:
    0 ≤ block_cols ≤ cols() − col_offset.

)doc";

constexpr char mkd_doc_slp_Matrix_block_2[] =
R"doc(Returns a block of the matrix.

Args:
    row_offset: The row offset of the block selection.
    col_offset: The column offset of the block selection.
    block_rows: The number of rows in the block selection.
    block_cols: The number of columns in the block selection.

Returns:
    A block of the matrix.

Precondition:
    0 ≤ row_offset ≤ rows().

Precondition:
    0 ≤ col_offset ≤ cols().

Precondition:
    0 ≤ block_rows ≤ rows() − row_offset.

Precondition:
    0 ≤ block_cols ≤ cols() − col_offset.

)doc";

constexpr char mkd_doc_slp_Matrix_cbegin[] =
R"doc(Returns const begin iterator.

Returns:
    Const begin iterator.

)doc";

constexpr char mkd_doc_slp_Matrix_cend[] =
R"doc(Returns const end iterator.

Returns:
    Const end iterator.

)doc";

constexpr char mkd_doc_slp_Matrix_col[] =
R"doc(Returns a column slice of the matrix.

Args:
    col: The column to slice.

Returns:
    A column slice of the matrix.

Precondition:
    0 ≤ col < cols().

)doc";

constexpr char mkd_doc_slp_Matrix_col_2[] =
R"doc(Returns a column slice of the matrix.

Args:
    col: The column to slice.

Returns:
    A column slice of the matrix.

Precondition:
    0 ≤ col < cols().

)doc";

constexpr char mkd_doc_slp_Matrix_cols[] =
R"doc(Returns the number of columns in the matrix.

Returns:
    The number of columns in the matrix.

)doc";

constexpr char mkd_doc_slp_Matrix_conj[] =
R"doc(Returns the coefficient-wise complex conjugate of the matrix.

Returns:
    The coefficient-wise complex conjugate of the matrix.

)doc";

constexpr char mkd_doc_slp_Matrix_const_iterator[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_const_iterator_const_iterator[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_const_iterator_const_iterator_2[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_const_iterator_m_it[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_const_iterator_operator_dec[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_const_iterator_operator_dec_2[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_const_iterator_operator_eq[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_const_iterator_operator_inc[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_const_iterator_operator_inc_2[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_const_iterator_operator_mul[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_constant[] =
R"doc(Returns a matrix filled with a constant.

Args:
    rows: The number of matrix rows.
    cols: The number of matrix columns.
    constant: The constant.

Returns:
    A matrix filled with a constant.

)doc";

constexpr char mkd_doc_slp_Matrix_crbegin[] =
R"doc(Returns const reverse begin iterator.

Returns:
    Const reverse begin iterator.

)doc";

constexpr char mkd_doc_slp_Matrix_crend[] =
R"doc(Returns const reverse end iterator.

Returns:
    Const reverse end iterator.

)doc";

constexpr char mkd_doc_slp_Matrix_cwise_transform[] =
R"doc(Transforms the matrix coefficient-wise with a unary operator.

Args:
    unary_op: The unary operator to use for the transform operation.

Template Args:
    F: Unary operator type.

Returns:
    Result of the unary operator. Its element type is the operator's
    return type.

)doc";

constexpr char mkd_doc_slp_Matrix_dot[] =
R"doc(Returns the dot product with another vector.

For complex vectors, this vector's elements are conjugated.

Args:
    other: The other vector.

Returns:
    The dot product.

Precondition:
    other is a vector with the same number of elements.

)doc";

constexpr char mkd_doc_slp_Matrix_end[] =
R"doc(Returns end iterator.

Returns:
    End iterator.

)doc";

constexpr char mkd_doc_slp_Matrix_end_2[] =
R"doc(Returns const end iterator.

Returns:
    Const end iterator.

)doc";

constexpr char mkd_doc_slp_Matrix_exp[] =
R"doc(Returns the matrix exponential.

Returns:
    The matrix exponential.

Precondition:
    The matrix is square.

)doc";

constexpr char mkd_doc_slp_Matrix_identity[] =
R"doc(Returns an identity matrix.

Args:
    rows: The number of matrix rows.

Returns:
    An identity matrix.

)doc";

constexpr char mkd_doc_slp_Matrix_imag[] =
R"doc(Returns the imaginary part of each element.

Returns:
    The imaginary part of each element.

)doc";

constexpr char mkd_doc_slp_Matrix_iterator[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_iterator_iterator[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_iterator_iterator_2[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_iterator_m_it[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_iterator_operator_dec[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_iterator_operator_dec_2[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_iterator_operator_eq[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_iterator_operator_inc[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_iterator_operator_inc_2[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_iterator_operator_mul[] = R"doc()doc";

constexpr char mkd_doc_slp_Matrix_norm[] =
R"doc(Returns the 2-norm of a vector or the Frobenius norm of a matrix.

The norm isn't differentiable at zero. For constraints and costs that
can reach zero norm, use squared_norm().

Returns:
    The norm of the matrix.

)doc";

constexpr char mkd_doc_slp_Matrix_one[] =
R"doc(Returns a matrix filled with ones.

Args:
    rows: The number of matrix rows.
    cols: The number of matrix columns.

Returns:
    A matrix filled with ones.

)doc";

constexpr char mkd_doc_slp_Matrix_operator_T0[] =
R"doc(Implicit conversion operator from a Matrix whose type is 1x1 to its
element.

)doc";

constexpr char mkd_doc_slp_Matrix_operator_T0_2[] =
R"doc(Explicit conversion operator from a 1x1 Matrix to its element.

Precondition:
    The matrix is 1x1.

)doc";

constexpr char mkd_doc_slp_Matrix_operator_array[] =
R"doc(Returns the element at the given row and column.

Args:
    row: The row.
    col: The column.

Returns:
    The element at the given row and column.

Precondition:
    0 ≤ row < rows().

Precondition:
    0 ≤ col < cols().

)doc";

constexpr char mkd_doc_slp_Matrix_operator_array_2[] =
R"doc(Returns the element at the given row and column.

Args:
    row: The row.
    col: The column.

Returns:
    The element at the given row and column.

Precondition:
    0 ≤ row < rows().

Precondition:
    0 ≤ col < cols().

)doc";

constexpr char mkd_doc_slp_Matrix_operator_array_3[] =
R"doc(Returns the element at the given index.

Args:
    index: The index.

Returns:
    The element at the given index.

Precondition:
    0 ≤ index < rows() · cols().

)doc";

constexpr char mkd_doc_slp_Matrix_operator_array_4[] =
R"doc(Returns the element at the given index.

Args:
    index: The index.

Returns:
    The element at the given index.

Precondition:
    0 ≤ index < rows() · cols().

)doc";

constexpr char mkd_doc_slp_Matrix_operator_array_5[] =
R"doc(Returns a slice of the matrix.

Args:
    row_slice: The row slice.
    col_slice: The column slice.

Returns:
    A slice of the matrix.

)doc";

constexpr char mkd_doc_slp_Matrix_operator_array_6[] =
R"doc(Returns a slice of the matrix.

Args:
    row_slice: The row slice.
    col_slice: The column slice.

Returns:
    A slice of the matrix.

)doc";

constexpr char mkd_doc_slp_Matrix_operator_array_7[] =
R"doc(Returns a slice of the matrix from resolved row and column indices.

Args:
    row_slice: The matrix's rows in the slice.
    col_slice: The matrix's columns in the slice.

Returns:
    A slice of the matrix.

)doc";

constexpr char mkd_doc_slp_Matrix_operator_array_8[] =
R"doc(Returns a slice of the matrix from resolved row and column indices.

Args:
    row_slice: The matrix's rows in the slice.
    col_slice: The matrix's columns in the slice.

Returns:
    A slice of the matrix.

)doc";

constexpr char mkd_doc_slp_Matrix_operator_array_9[] =
R"doc(Returns a slice of the vector.

Args:
    slice: The slice.

Returns:
    A slice of the vector with the same orientation.

)doc";

constexpr char mkd_doc_slp_Matrix_operator_array_10[] =
R"doc(Returns a slice of the vector.

Args:
    slice: The slice.

Returns:
    A slice of the vector with the same orientation.

)doc";

constexpr char mkd_doc_slp_Matrix_operator_assign[] =
R"doc(Assigns an Eigen matrix to the matrix.

Args:
    values: Eigen matrix of values.

Template Args:
    Derived: Eigen matrix type.

Returns:
    This matrix.

Precondition:
    values has the same dimensions as the matrix.

)doc";

constexpr char mkd_doc_slp_Matrix_operator_assign_2[] =
R"doc(Assigns a scalar to the matrix.

Args:
    value: Value to assign.

Returns:
    This matrix.

Precondition:
    The matrix is 1x1.

)doc";

constexpr char mkd_doc_slp_Matrix_operator_iadd[] =
R"doc(Compound addition-assignment operator.

Args:
    rhs: Operand to add.

Returns:
    Result of addition.

Precondition:
    rhs has the same dimensions as the matrix.

)doc";

constexpr char mkd_doc_slp_Matrix_operator_iadd_2[] =
R"doc(Compound addition-assignment operator.

Args:
    rhs: Operand to add.

Returns:
    Result of addition.

Precondition:
    The matrix is 1x1.

)doc";

constexpr char mkd_doc_slp_Matrix_operator_idiv[] =
R"doc(Compound matrix division-assignment operator.

Args:
    rhs: Operand to divide.

Returns:
    Result of division.

)doc";

constexpr char mkd_doc_slp_Matrix_operator_imul[] =
R"doc(Compound matrix multiplication-assignment operator.

Args:
    rhs: Operand to multiply.

Returns:
    Result of multiplication.

Precondition:
    rhs is square with as many rows as the matrix has columns.

)doc";

constexpr char mkd_doc_slp_Matrix_operator_imul_2[] =
R"doc(Compound matrix-scalar multiplication-assignment operator.

Args:
    rhs: Operand to multiply.

Returns:
    Result of multiplication.

)doc";

constexpr char mkd_doc_slp_Matrix_operator_isub[] =
R"doc(Compound subtraction-assignment operator.

Args:
    rhs: Operand to subtract.

Returns:
    Result of subtraction.

Precondition:
    rhs has the same dimensions as the matrix.

)doc";

constexpr char mkd_doc_slp_Matrix_operator_isub_2[] =
R"doc(Compound subtraction-assignment operator.

Args:
    rhs: Operand to subtract.

Returns:
    Result of subtraction.

Precondition:
    The matrix is 1x1.

)doc";

constexpr char mkd_doc_slp_Matrix_rbegin[] =
R"doc(Returns reverse begin iterator.

Returns:
    Reverse begin iterator.

)doc";

constexpr char mkd_doc_slp_Matrix_rbegin_2[] =
R"doc(Returns const reverse begin iterator.

Returns:
    Const reverse begin iterator.

)doc";

constexpr char mkd_doc_slp_Matrix_real[] =
R"doc(Returns the real part of each element.

Returns:
    The real part of each element.

)doc";

constexpr char mkd_doc_slp_Matrix_rend[] =
R"doc(Returns reverse end iterator.

Returns:
    Reverse end iterator.

)doc";

constexpr char mkd_doc_slp_Matrix_rend_2[] =
R"doc(Returns const reverse end iterator.

Returns:
    Const reverse end iterator.

)doc";

constexpr char mkd_doc_slp_Matrix_row[] =
R"doc(Returns a row slice of the matrix.

Args:
    row: The row to slice.

Returns:
    A row slice of the matrix.

Precondition:
    0 ≤ row < rows().

)doc";

constexpr char mkd_doc_slp_Matrix_row_2[] =
R"doc(Returns a row slice of the matrix.

Args:
    row: The row to slice.

Returns:
    A row slice of the matrix.

Precondition:
    0 ≤ row < rows().

)doc";

constexpr char mkd_doc_slp_Matrix_rows[] =
R"doc(Returns the number of rows in the matrix.

Returns:
    The number of rows in the matrix.

)doc";

constexpr char mkd_doc_slp_Matrix_set_value[] =
R"doc(Sets the Matrix's internal values.

Args:
    values: Eigen matrix of values.

Template Args:
    Derived: Eigen matrix type.

Precondition:
    values has the same dimensions as the matrix.

)doc";

constexpr char mkd_doc_slp_Matrix_size[] =
R"doc(Returns number of elements in matrix.

Returns:
    Number of elements in matrix.

)doc";

constexpr char mkd_doc_slp_Matrix_squared_norm[] =
R"doc(Returns the squared norm of the matrix, the sum of its elements'
squared magnitudes.

Returns:
    The squared norm of the matrix.

)doc";

constexpr char mkd_doc_slp_Matrix_to_eigen[] =
R"doc(Converts the Matrix to an Eigen matrix.

Returns:
    Eigen matrix.

)doc";

constexpr char mkd_doc_slp_Matrix_trace[] =
R"doc(Returns the trace of the matrix, the sum of its diagonal.

Returns:
    The trace of the matrix.

Precondition:
    The matrix is square.

)doc";

constexpr char mkd_doc_slp_Matrix_value[] =
R"doc(Returns an element of the matrix.

Args:
    row: The row of the element to return.
    col: The column of the element to return.

Returns:
    An element of the matrix.

)doc";

constexpr char mkd_doc_slp_Matrix_value_2[] =
R"doc(Returns an element of the matrix.

Args:
    index: The index of the element to return.

Returns:
    An element of the matrix.

)doc";

constexpr char mkd_doc_slp_Matrix_value_3[] =
R"doc(Returns the contents of the matrix.

Returns:
    The contents of the matrix.

)doc";

constexpr char mkd_doc_slp_Matrix_zero[] =
R"doc(Returns a matrix filled with zeros.

Args:
    rows: The number of matrix rows.
    cols: The number of matrix columns.

Returns:
    A matrix filled with zeros.

)doc";

constexpr char mkd_doc_slp_OCP[] =
R"doc(This class allows the user to pose and solve a constrained optimal
control problem (OCP) in a variety of ways.

TranscriptionMethod determines how the system is transcribed into
decision variables and constraints. Additional constraints can be
added. See
https://sleipnirgroup.github.io/Sleipnir/md_control.html#transcription
for how to choose a transcription method.

The trajectory is divided into num_steps timesteps. The num_steps+1
times at their ends are called knot points. The state x and input u
are defined at each knot point.

For explicit ODEs, the function must be in the form dx/dt = f(t, x,
u). For discrete dynamics, the function must be in the form xₖ₊₁ =
f(t, xₖ, uₖ).

Template Args:
    Scalar: Scalar type.
    State: The type of x.)doc";

constexpr char mkd_doc_slp_OCP_2[] = R"doc()doc";

constexpr char mkd_doc_slp_OCP_OCP[] =
R"doc(Builds an optimization problem using system dynamics (explicit ODE or
discrete) where x is a vector.

Args:
    num_states: The number of states, which is the number of rows in
                x.
    num_inputs: The number of inputs, which is the number of rows in
                u.
    dt: The timestep for fixed-step integration.
    num_steps: The number of timesteps. There are num_steps+1 knot
               points.
    dynamics: Function representing explicit ODE or discrete dynamics.

* Explicit ODE: dx/dt = f(x, u) or f(t, x, u, dt)

 

* Discrete: xₖ₊₁ = f(xₖ, uₖ) or f(t, xₖ, uₖ, dt)

 
    dynamics_type: The type of system dynamics.
    timestep_method: The timestep method.
    transcription_method: The transcription method.

)doc";

constexpr char mkd_doc_slp_OCP_OCP_2[] =
R"doc(Builds an optimization problem using system dynamics (explicit ODE or
discrete) where x can be a vector, rotation, pose, twist, or tuple of
them.

rk4() documents the derivative of each type.

Args:
    create_x: Function that creates x at one knot point from new
              decision variables in the given problem. It's called
              once per knot point, except in single-shooting, where
              it's only called for the initial state.
    num_inputs: The number of inputs, which is the number of rows in
                u.
    dt: The timestep for fixed-step integration.
    num_steps: The number of timesteps. There are num_steps+1 knot
               points.
    dynamics: Function representing explicit ODE or discrete dynamics.

* Explicit ODE: dx/dt = f(x, u) or f(t, x, u, dt)

 

* Discrete: xₖ₊₁ = f(xₖ, uₖ) or f(t, xₖ, uₖ, dt)

 
    dynamics_type: The type of system dynamics.
    timestep_method: The timestep method.
    transcription_method: The transcription method.

)doc";

constexpr char mkd_doc_slp_OCP_U[] =
R"doc(Gets u at each knot point. After the problem is solved, this will
contain the inputs corresponding to the optimized trajectory.

u at the last knot point only affects the trajectory with Hermite-
Simpson collocation.

Returns:
    u at each of the num_steps+1 knot points.

)doc";

constexpr char mkd_doc_slp_OCP_X[] =
R"doc(Gets x at each knot point. After the problem is solved, this will
contain the optimized trajectory.

Returns:
    x at each of the num_steps+1 knot points.

)doc";

constexpr char mkd_doc_slp_OCP_constrain_direct_transcription[] =
R"doc(Applies direct transcription dynamics constraints.

Args:
    dynamics: The dynamics f(x, u) or f(t, x, u, dt).
    dynamics_type: The type of system dynamics.

)doc";

constexpr char mkd_doc_slp_OCP_constrain_dynamics[] =
R"doc(Applies the transcription method's dynamics constraints.

Args:
    dynamics: The dynamics f(x, u) or f(t, x, u, dt).
    dynamics_type: The type of system dynamics.
    timestep_method: The timestep method.

)doc";

constexpr char mkd_doc_slp_OCP_constrain_final_state[] =
R"doc(Constrains the final state.

Args:
    final_state: The final state to constrain to.

)doc";

constexpr char mkd_doc_slp_OCP_constrain_final_state_2[] =
R"doc(Constrains the final state.

Args:
    final_state: The final state to constrain to. A scalar constrains
                 every element.

)doc";

constexpr char mkd_doc_slp_OCP_constrain_hermite_simpson_collocation[] =
R"doc(Applies Hermite-Simpson collocation dynamics constraints.

Args:
    dynamics: The explicit ODE f(x, u) or f(t, x, u, dt).
    timestep_method: The timestep method.

)doc";

constexpr char mkd_doc_slp_OCP_constrain_initial_state[] =
R"doc(Constrains the initial state.

Args:
    initial_state: The initial state to constrain to.

)doc";

constexpr char mkd_doc_slp_OCP_constrain_initial_state_2[] =
R"doc(Constrains the initial state.

Args:
    initial_state: The initial state to constrain to. A scalar
                   constrains every element.

)doc";

constexpr char mkd_doc_slp_OCP_constrain_radau_collocation[] =
R"doc(Applies Radau collocation dynamics constraints.

Args:
    dynamics: The explicit ODE f(x, u) or f(t, x, u, dt).

)doc";

constexpr char mkd_doc_slp_OCP_constrain_single_shooting[] =
R"doc(Applies single shooting dynamics constraints.

Args:
    dynamics: The dynamics f(x, u) or f(t, x, u, dt).
    dynamics_type: The type of system dynamics.

)doc";

constexpr char mkd_doc_slp_OCP_create_timesteps[] =
R"doc(Creates the timestep variables.

Args:
    dt: The timestep.
    timestep_method: The timestep method.

)doc";

constexpr char mkd_doc_slp_OCP_decision_variable_like[] =
R"doc(Creates decision variables with the same type and shape as a
displacement.

Args:
    k: The displacement.

Returns:
    The decision variables, which are initialized to zero.

)doc";

constexpr char mkd_doc_slp_OCP_dt[] =
R"doc(Gets the timestep variables. After the problem is solved, this will
contain the timesteps corresponding to the optimized trajectory.

Shaped 1x(num_steps+1), although the last timestep is unused in the
trajectory.

Returns:
    The timestep variable row vector.

)doc";

constexpr char mkd_doc_slp_OCP_evaluate[] =
R"doc(Evaluates the dynamics.

Args:
    dynamics: The dynamics f(x, u) or f(t, x, u, dt).
    t: The time.
    x: The state.
    u: The input.
    dt: The timestep.

Template Args:
    T: The type to return, which is the state's type for discrete
       dynamics or its derivative's type for an explicit ODE.

Returns:
    The derivative or next state.

)doc";

constexpr char mkd_doc_slp_OCP_final_state[] =
R"doc(Gets the final state in the trajectory.

Returns:
    The final state of the trajectory.

)doc";

constexpr char mkd_doc_slp_OCP_for_each_step[] =
R"doc(Sets the constraint evaluation function. This function is called
`num_steps+1` times, once per knot point.

With Radau collocation, it's also called at the two interior
collocation points of each timestep, in time order, so state
constraints also hold there.

Args:
    callback: The callback f(x, u) where x is the state and u is the
              input vector.

)doc";

constexpr char mkd_doc_slp_OCP_for_each_step_2[] =
R"doc(Sets the constraint evaluation function. This function is called
`num_steps+1` times, once per knot point.

With Radau collocation, it's also called at the two interior
collocation points of each timestep, in time order, so state
constraints also hold there.

Args:
    callback: The callback f(t, x, u, dt) where t is the time, x is
              the state, u is the input vector, and dt is the timestep
              duration.

)doc";

constexpr char mkd_doc_slp_OCP_initial_state[] =
R"doc(Gets the initial state in the trajectory.

Returns:
    The initial state of the trajectory.

)doc";

constexpr char mkd_doc_slp_OCP_m_DT[] = R"doc()doc";

constexpr char mkd_doc_slp_OCP_m_U[] = R"doc()doc";

constexpr char mkd_doc_slp_OCP_m_X[] = R"doc()doc";

constexpr char mkd_doc_slp_OCP_m_num_steps[] = R"doc()doc";

constexpr char mkd_doc_slp_OCP_m_stage_X[] = R"doc()doc";

constexpr char mkd_doc_slp_OCP_m_transcription_method[] = R"doc()doc";

constexpr char mkd_doc_slp_OCP_next_state[] =
R"doc(Returns the state at the end of a timestep.

Args:
    dynamics: The dynamics f(x, u) or f(t, x, u, dt).
    dynamics_type: The type of system dynamics.
    t: The time at the start of the timestep.
    x: The state at the start of the timestep.
    u: The input, which is held constant over the timestep.
    dt: The timestep.

Returns:
    The state at the end of the timestep.

)doc";

constexpr char mkd_doc_slp_OCP_radau_collocation_points[] =
R"doc(Returns the three-stage Radau IIA collocation points on [0, 1].

Returns:
    The collocation points.

)doc";

constexpr char mkd_doc_slp_OCP_set_lower_input_bound[] =
R"doc(Sets a lower bound on the input.

Args:
    lower_bound: The lower bound that inputs must always be above.
                 Must be shaped (num_inputs)x1.

)doc";

constexpr char mkd_doc_slp_OCP_set_max_timestep[] =
R"doc(Sets an upper bound on the timestep.

Args:
    max_timestep: The maximum timestep.

)doc";

constexpr char mkd_doc_slp_OCP_set_min_timestep[] =
R"doc(Sets a lower bound on the timestep.

Args:
    min_timestep: The minimum timestep.

)doc";

constexpr char mkd_doc_slp_OCP_set_upper_input_bound[] =
R"doc(Sets an upper bound on the input.

Args:
    upper_bound: The upper bound that inputs must always be below.
                 Must be shaped (num_inputs)x1.

)doc";

constexpr char mkd_doc_slp_OCP_to_state[] =
R"doc(Converts a vector to a state, or makes a state with every element set
to a scalar.

Args:
    value: The vector or scalar.

Returns:
    The state.

)doc";

constexpr char mkd_doc_slp_Options[] =
R"doc(Solver options.

Template Args:
    Scalar: Scalar type.)doc";

constexpr char mkd_doc_slp_Options_diagnostics[] =
R"doc(Enables diagnostic output.

See https://sleipnirgroup.github.io/Sleipnir/md_usage.html#output for
more information.)doc";

constexpr char mkd_doc_slp_Options_feasible_ipm[] =
R"doc(Enables the feasible interior-point method.

When the inequality constraints are all feasible, step sizes are
reduced when necessary to prevent them becoming infeasible again. This
is useful when parts of the problem are ill-conditioned in infeasible
regions (e.g., square root of a negative value). This can slow or
prevent progress toward a solution though, so only enable it if
necessary.)doc";

constexpr char mkd_doc_slp_Options_max_iterations[] = R"doc(The maximum number of solver iterations before returning a solution.)doc";

constexpr char mkd_doc_slp_Options_timeout[] = R"doc(The maximum elapsed wall clock time before returning a solution.)doc";

constexpr char mkd_doc_slp_Options_tolerance[] =
R"doc(The solver will stop once the error is below this tolerance.

Defaults to the square root of the scalar type's machine epsilon.)doc";

constexpr char mkd_doc_slp_Pose2[] =
R"doc(A 2D pose of autodiff expressions, which represents a rigid transform
in SE(2).

A pose is a translation t and a rotation R. It maps a point p in its
own frame to Rp + t in the parent frame.

Poses are created by Problem::pose2_decision_variable(), from
constants, and from a translation and a Rotation2.

Template Args:
    Scalar_: Scalar type.)doc";

constexpr char mkd_doc_slp_Pose2_2[] = R"doc()doc";

constexpr char mkd_doc_slp_Pose2_Pose2[] =
R"doc(Constructs a constant pose.

Args:
    translation: The translation.
    angle: The rotation angle in radians.

)doc";

constexpr char mkd_doc_slp_Pose2_Pose2_2[] =
R"doc(Constructs a pose from a translation and a rotation.

Args:
    translation: The translation.
    rotation: The rotation.

Precondition:
    translation is 2D.

)doc";

constexpr char mkd_doc_slp_Pose2_inverse[] =
R"doc(Returns the inverse pose.

It maps points in the parent frame to this pose's frame.

Returns:
    The inverse pose.

)doc";

constexpr char mkd_doc_slp_Pose2_log[] =
R"doc(Returns the twist that moves from the identity to this pose.

This is the inverse of Twist2::exp(), and the logarithm map of SE(2).
The twist's angular part is in (−π, π].

Returns:
    The twist.

)doc";

constexpr char mkd_doc_slp_Pose2_m_rotation[] = R"doc()doc";

constexpr char mkd_doc_slp_Pose2_m_translation[] = R"doc()doc";

constexpr char mkd_doc_slp_Pose2_relative_to[] =
R"doc(Returns this pose relative to another pose.

The result is this pose expressed in the other pose's frame, other⁻¹ *
this. It's often used as the error between a pose and a reference.

Args:
    other: The pose whose frame the result is expressed in.

Returns:
    This pose relative to the other pose.

)doc";

constexpr char mkd_doc_slp_Pose2_rotation[] =
R"doc(Returns the rotation.

Returns:
    The rotation.

)doc";

constexpr char mkd_doc_slp_Pose2_rotation_2[] =
R"doc(Returns the rotation.

Returns:
    The rotation.

)doc";

constexpr char mkd_doc_slp_Pose2_tangent_displacement[] = R"doc()doc";

constexpr char mkd_doc_slp_Pose2_tangent_variables[] = R"doc()doc";

constexpr char mkd_doc_slp_Pose2_to_matrix[] =
R"doc(Returns the 3x3 homogeneous transformation matrix.

Returns:
    The 3x3 homogeneous transformation matrix.

)doc";

constexpr char mkd_doc_slp_Pose2_translation[] =
R"doc(Returns the translation.

Returns:
    The translation.

)doc";

constexpr char mkd_doc_slp_Pose2_translation_2[] =
R"doc(Returns the translation.

Returns:
    The translation.

)doc";

constexpr char mkd_doc_slp_Pose3[] =
R"doc(A 3D pose of autodiff expressions, which represents a rigid transform
in SE(3).

A pose is a translation t and a rotation R. It maps a point p in its
own frame to Rp + t in the parent frame.

Poses are created by Problem::pose3_decision_variable(), from
constants, and from a translation and a Rotation3.

Template Args:
    Scalar_: Scalar type.)doc";

constexpr char mkd_doc_slp_Pose3_2[] = R"doc()doc";

constexpr char mkd_doc_slp_Pose3_Pose3[] =
R"doc(Constructs a constant pose.

Args:
    translation: The translation.
    rotation: The rotation. It's normalized, so it must have nonzero
              norm.

)doc";

constexpr char mkd_doc_slp_Pose3_Pose3_2[] =
R"doc(Constructs a pose from a translation and a rotation.

Args:
    translation: The translation.
    rotation: The rotation.

Precondition:
    translation is 3D.

)doc";

constexpr char mkd_doc_slp_Pose3_inverse[] =
R"doc(Returns the inverse pose.

It maps points in the parent frame to this pose's frame.

Returns:
    The inverse pose.

)doc";

constexpr char mkd_doc_slp_Pose3_log[] =
R"doc(Returns the twist that moves from the identity to this pose.

This is the inverse of Twist3::exp(), and the logarithm map of SE(3).
The twist's angular part is the rotation's to_vector(), whose angle is
in [0, π].

Returns:
    The twist.

)doc";

constexpr char mkd_doc_slp_Pose3_m_rotation[] = R"doc()doc";

constexpr char mkd_doc_slp_Pose3_m_translation[] = R"doc()doc";

constexpr char mkd_doc_slp_Pose3_relative_to[] =
R"doc(Returns this pose relative to another pose.

The result is this pose expressed in the other pose's frame, other⁻¹ *
this. It's often used as the error between a pose and a reference.

Args:
    other: The pose whose frame the result is expressed in.

Returns:
    This pose relative to the other pose.

)doc";

constexpr char mkd_doc_slp_Pose3_rotation[] =
R"doc(Returns the rotation.

Returns:
    The rotation.

)doc";

constexpr char mkd_doc_slp_Pose3_rotation_2[] =
R"doc(Returns the rotation.

Returns:
    The rotation.

)doc";

constexpr char mkd_doc_slp_Pose3_tangent_displacement[] = R"doc()doc";

constexpr char mkd_doc_slp_Pose3_tangent_variables[] = R"doc()doc";

constexpr char mkd_doc_slp_Pose3_to_matrix[] =
R"doc(Returns the 4x4 homogeneous transformation matrix.

Returns:
    The 4x4 homogeneous transformation matrix.

)doc";

constexpr char mkd_doc_slp_Pose3_translation[] =
R"doc(Returns the translation.

Returns:
    The translation.

)doc";

constexpr char mkd_doc_slp_Pose3_translation_2[] =
R"doc(Returns the translation.

Returns:
    The translation.

)doc";

constexpr char mkd_doc_slp_Problem[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_2[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_3[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_4[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_5[] =
R"doc(This class allows the user to pose a constrained nonlinear
optimization problem in natural mathematical notation and solve it.

This class supports problems of the form:

```
minₓ f(x)
subject to cₑ(x) = 0
           cᵢ(x) ≥ 0
```



where f(x) is the scalar cost function, x is the vector of decision
variables (variables the solver can tweak to minimize the cost
function), cᵢ(x) are the inequality constraints, and cₑ(x) are the
equality constraints. Constraints are equations or inequalities of the
decision variables that constrain what values the solver is allowed to
use when searching for an optimal solution.

The nice thing about this class is users don't have to put their
system in the form shown above manually; they can write it in natural
mathematical form and it'll be converted for them.

Template Args:
    Scalar: Scalar type.)doc";

constexpr char mkd_doc_slp_Problem_6[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_Problem[] = R"doc(Constructs the optimization problem.)doc";

constexpr char mkd_doc_slp_Problem_Solution[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_SolutionDerivative[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_SolutionDerivative_dx_dp[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_SolutionDerivative_wrt[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_Solution_s[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_Solution_scaling[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_Solution_y[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_Solution_z[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_add_callback[] =
R"doc(Adds a callback to be called at the beginning of each solver
iteration.

The callback for this overload should return void.

Args:
    callback: The callback.

)doc";

constexpr char mkd_doc_slp_Problem_add_callback_2[] =
R"doc(Adds a callback to be called at the beginning of each solver
iteration.

The callback for this overload should return ControlFlow.

Args:
    callback: The callback. Returning ControlFlow::BREAK from the
              callback stops solving and returns the solution so far.

)doc";

constexpr char mkd_doc_slp_Problem_add_persistent_callback[] =
R"doc(Adds a callback to be called at the beginning of each solver
iteration.

Language bindings should call this in the Problem constructor to
register callbacks that shouldn't be removed by clear_callbacks().
Persistent callbacks run after non-persistent callbacks.

Args:
    callback: The callback. Returning ControlFlow::BREAK from the
              callback stops solving and returns the solution so far.

)doc";

constexpr char mkd_doc_slp_Problem_clear_callbacks[] = R"doc(Clears the registered callbacks.)doc";

constexpr char mkd_doc_slp_Problem_complex_decision_variable[] =
R"doc(Creates a complex decision variable in the optimization problem.

Complex decision variables have an initial value of zero.

Returns:
    A complex decision variable in the optimization problem.

)doc";

constexpr char mkd_doc_slp_Problem_complex_decision_variable_2[] =
R"doc(Creates a column vector of complex decision variables in the
optimization problem.

Complex decision variables have an initial value of zero.

Args:
    rows: Number of vector rows.

Returns:
    A column vector of complex decision variables in the optimization
    problem.

)doc";

constexpr char mkd_doc_slp_Problem_complex_decision_variable_3[] =
R"doc(Creates a matrix of complex decision variables in the optimization
problem.

Complex decision variables have an initial value of zero.

Args:
    rows: Number of matrix rows.
    cols: Number of matrix columns.

Returns:
    A matrix of complex decision variables in the optimization
    problem.

)doc";

constexpr char mkd_doc_slp_Problem_complex_parameter[] =
R"doc(Creates a complex parameter in the optimization problem.

A parameter is a constant whose value can be changed between solves
with set_value(). Unlike constants, parameters aren't folded into
expressions.

Complex parameters have an initial value of zero.

Returns:
    A complex parameter in the optimization problem.

)doc";

constexpr char mkd_doc_slp_Problem_complex_parameter_2[] =
R"doc(Creates a column vector of complex parameters in the optimization
problem.

A parameter is a constant whose value can be changed between solves
with set_value(). Unlike constants, parameters aren't folded into
expressions.

Complex parameters have an initial value of zero.

Args:
    rows: Number of vector rows.

Returns:
    A column vector of complex parameters in the optimization problem.

)doc";

constexpr char mkd_doc_slp_Problem_complex_parameter_3[] =
R"doc(Creates a matrix of complex parameters in the optimization problem.

A parameter is a constant whose value can be changed between solves
with set_value(). Unlike constants, parameters aren't folded into
expressions.

Complex parameters have an initial value of zero.

Args:
    rows: Number of matrix rows.
    cols: Number of matrix columns.

Returns:
    A matrix of complex parameters in the optimization problem.

)doc";

constexpr char mkd_doc_slp_Problem_cost_function_type[] =
R"doc(Returns the cost function's type.

Returns:
    The cost function's type.

)doc";

constexpr char mkd_doc_slp_Problem_equality_constraint_type[] =
R"doc(Returns the type of the highest order equality constraint.

Returns:
    The type of the highest order equality constraint.

)doc";

constexpr char mkd_doc_slp_Problem_inequality_constraint_type[] =
R"doc(Returns the type of the highest order inequality constraint.

Returns:
    The type of the highest order inequality constraint.

)doc";

constexpr char mkd_doc_slp_Problem_line2_decision_variable[] =
R"doc(Creates a 2D line decision variable in the optimization problem.

2D line decision variables have an initial value of the x-axis.

Returns:
    A 2D line of decision variables in the optimization problem.

)doc";

constexpr char mkd_doc_slp_Problem_line2_parameter[] =
R"doc(Creates a 2D line parameter in the optimization problem.

A parameter is a constant whose value can be changed between solves
with set_value(). Unlike constants, parameters aren't folded into
expressions.

2D line parameters have an initial value of the x-axis.

Returns:
    A 2D line of parameters in the optimization problem.

)doc";

constexpr char mkd_doc_slp_Problem_line3_decision_variable[] =
R"doc(Creates a 3D line decision variable in the optimization problem.

3D line decision variables have an initial value of the z-axis.

Returns:
    A 3D line of decision variables in the optimization problem.

)doc";

constexpr char mkd_doc_slp_Problem_line3_parameter[] =
R"doc(Creates a 3D line parameter in the optimization problem.

A parameter is a constant whose value can be changed between solves
with set_value(). Unlike constants, parameters aren't folded into
expressions.

3D line parameters have an initial value of the z-axis.

Returns:
    A 3D line of parameters in the optimization problem.

)doc";

constexpr char mkd_doc_slp_Problem_m_decision_variables[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_m_equality_constraints[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_m_f[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_m_inequality_constraints[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_m_iteration_callbacks[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_m_persistent_iteration_callbacks[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_m_product_manifold[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_m_solution[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_m_tangent_variables[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_manifold_decision_variable[] =
R"doc(Creates a decision variable on a manifold in the optimization problem.

The solver keeps the point on the manifold by stepping along it
instead of through the ambient space, so no equality constraint is
needed.

The point has an initial value of manifold.initial_value().

Args:
    manifold: The manifold. The problem stores a copy.

Template Args:
    M: The manifold's type.

Returns:
    A point of decision variables on the manifold.

)doc";

constexpr char mkd_doc_slp_Problem_manifold_parameter[] =
R"doc(Creates a parameter on a manifold in the optimization problem.

A parameter is a constant whose value can be changed between solves
with set_value(). Unlike constants, parameters aren't folded into
expressions.

The point has an initial value of manifold.initial_value().

Args:
    manifold: The manifold. The parameter stores a copy.

Template Args:
    M: The manifold's type.

Returns:
    A point of parameters on the manifold.

)doc";

constexpr char mkd_doc_slp_Problem_maximize[] =
R"doc(Tells the solver to maximize the output of the given objective
function.

Note that this is optional. If only constraints are specified, the
solver will find the closest solution to the initial conditions that's
in the feasible set.

Args:
    objective: The objective function to maximize. A
               Matrix<Real<Scalar>, 1, 1> will implicitly convert to a
               Real.

)doc";

constexpr char mkd_doc_slp_Problem_maximize_2[] =
R"doc(Tells the solver to maximize the output of the given objective
function.

Note that this is optional. If only constraints are specified, the
solver will find the closest solution to the initial conditions that's
in the feasible set.

Args:
    objective: The objective function to maximize. A
               Matrix<Real<Scalar>, 1, 1> will implicitly convert to a
               Real.

)doc";

constexpr char mkd_doc_slp_Problem_minimize[] =
R"doc(Tells the solver to minimize the output of the given cost function.

Note that this is optional. If only constraints are specified, the
solver will find the closest solution to the initial conditions that's
in the feasible set.

Args:
    cost: The cost function to minimize. A Matrix<Real<Scalar>, 1, 1>
          will implicitly convert to a Real.

)doc";

constexpr char mkd_doc_slp_Problem_minimize_2[] =
R"doc(Tells the solver to minimize the output of the given cost function.

Note that this is optional. If only constraints are specified, the
solver will find the closest solution to the initial conditions that's
in the feasible set.

Args:
    cost: The cost function to minimize. A Matrix<Real<Scalar>, 1, 1>
          will implicitly convert to a Real.

)doc";

constexpr char mkd_doc_slp_Problem_pose2_decision_variable[] =
R"doc(Creates a 2D pose decision variable in the optimization problem.

2D pose decision variables have an initial value of the identity.

Returns:
    A 2D pose of decision variables in the optimization problem.

)doc";

constexpr char mkd_doc_slp_Problem_pose2_parameter[] =
R"doc(Creates a 2D pose parameter in the optimization problem.

A parameter is a constant whose value can be changed between solves
with set_value(). Unlike constants, parameters aren't folded into
expressions.

2D pose parameters have an initial value of the identity. Set their
values through translation() and rotation().

Returns:
    A 2D pose of parameters in the optimization problem.

)doc";

constexpr char mkd_doc_slp_Problem_pose3_decision_variable[] =
R"doc(Creates a 3D pose decision variable in the optimization problem.

3D pose decision variables have an initial value of the identity.

Returns:
    A 3D pose of decision variables in the optimization problem.

)doc";

constexpr char mkd_doc_slp_Problem_pose3_parameter[] =
R"doc(Creates a 3D pose parameter in the optimization problem.

A parameter is a constant whose value can be changed between solves
with set_value(). Unlike constants, parameters aren't folded into
expressions.

3D pose parameters have an initial value of the identity. Set their
values through translation() and rotation().

Returns:
    A 3D pose of parameters in the optimization problem.

)doc";

constexpr char mkd_doc_slp_Problem_print_exit_conditions[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_print_problem_analysis[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_real_decision_variable[] =
R"doc(Creates a decision variable in the optimization problem.

Real decision variables have an initial value of zero.

Returns:
    A decision variable in the optimization problem.

)doc";

constexpr char mkd_doc_slp_Problem_real_decision_variable_2[] =
R"doc(Creates a column vector of decision variables in the optimization
problem.

Real decision variables have an initial value of zero.

Args:
    rows: Number of vector rows.

Returns:
    A column vector of decision variables in the optimization problem.

)doc";

constexpr char mkd_doc_slp_Problem_real_decision_variable_3[] =
R"doc(Creates a matrix of decision variables in the optimization problem.

Real decision variables have an initial value of zero.

Args:
    rows: Number of matrix rows.
    cols: Number of matrix columns.

Returns:
    A matrix of decision variables in the optimization problem.

)doc";

constexpr char mkd_doc_slp_Problem_real_parameter[] =
R"doc(Creates a parameter in the optimization problem.

A parameter is a constant whose value can be changed between solves
with set_value(). Unlike constants, parameters aren't folded into
expressions.

Real parameters have an initial value of zero.

Returns:
    A parameter in the optimization problem.

)doc";

constexpr char mkd_doc_slp_Problem_real_parameter_2[] =
R"doc(Creates a column vector of parameters in the optimization problem.

A parameter is a constant whose value can be changed between solves
with set_value(). Unlike constants, parameters aren't folded into
expressions.

Real parameters have an initial value of zero.

Args:
    rows: Number of vector rows.

Returns:
    A column vector of parameters in the optimization problem.

)doc";

constexpr char mkd_doc_slp_Problem_real_parameter_3[] =
R"doc(Creates a matrix of parameters in the optimization problem.

A parameter is a constant whose value can be changed between solves
with set_value(). Unlike constants, parameters aren't folded into
expressions.

Real parameters have an initial value of zero.

Args:
    rows: Number of matrix rows.
    cols: Number of matrix columns.

Returns:
    A matrix of parameters in the optimization problem.

)doc";

constexpr char mkd_doc_slp_Problem_rotation2_decision_variable[] =
R"doc(Creates a 2D rotation decision variable in the optimization problem.

2D rotation decision variables have an initial value of zero radians.

Returns:
    A 2D rotation of decision variables in the optimization problem.

)doc";

constexpr char mkd_doc_slp_Problem_rotation2_parameter[] =
R"doc(Creates a 2D rotation parameter in the optimization problem.

A parameter is a constant whose value can be changed between solves
with set_value(). Unlike constants, parameters aren't folded into
expressions.

2D rotation parameters have an initial value of zero radians.

Returns:
    A 2D rotation of parameters in the optimization problem.

)doc";

constexpr char mkd_doc_slp_Problem_rotation3_decision_variable[] =
R"doc(Creates a 3D rotation decision variable in the optimization problem.

3D rotation decision variables have an initial value of the identity.

Returns:
    A 3D rotation of decision variables in the optimization problem.

)doc";

constexpr char mkd_doc_slp_Problem_rotation3_parameter[] =
R"doc(Creates a 3D rotation parameter in the optimization problem.

A parameter is a constant whose value can be changed between solves
with set_value(). Unlike constants, parameters aren't folded into
expressions.

3D rotation parameters have an initial value of the identity.

Returns:
    A 3D rotation of parameters in the optimization problem.

)doc";

constexpr char mkd_doc_slp_Problem_sensitivity[] =
R"doc(Returns the sensitivity of outputs to parameters at the last solve's
solution.

The sensitivity is the derivative of the outputs with respect to the
parameters when the problem is re-solved after each parameter change.
Its element (i, j) is the derivative of outputs[i] with respect to
parameters[j].

To propagate measurement noise to an estimate, use covariance().

If some decision variables can change without affecting the cost or
violating a constraint, the solution isn't unique, and sensitivity()
returns no value whether or not the outputs depend on them. To make
the solution unique, add constraints or cost terms that determine
those variables.

Where a parameter change would make an inequality constraint become
active or inactive, the derivative doesn't exist, and the sensitivity
is a smooth approximation.

Args:
    outputs: The outputs, which are expressions of the decision
             variables and parameters.
    parameters: The parameters.

Returns:
    The sensitivity, or no value if the last solve didn't succeed or
    its solution isn't unique or has redundant constraints.

Precondition:
    No element of parameters is a decision variable or an expression.

Precondition:
    The problem and parameter values haven't changed since the last
    call to solve().

)doc";

constexpr char mkd_doc_slp_Problem_sensitivity_2[] =
R"doc(Returns the sensitivity of a manifold point to parameters at the last
solve's solution.

Args:
    output: The manifold point, whose coordinates are its
            ManifoldPoint::tangent_displacement().
    parameters: The parameters.

Returns:
    The sensitivity, or no value if the last solve didn't succeed or
    its solution isn't unique or has redundant constraints.

Precondition:
    No element of parameters is a decision variable or an expression.

Precondition:
    The problem and parameter values haven't changed since the last
    call to solve().

)doc";

constexpr char mkd_doc_slp_Problem_sensitivity_3[] =
R"doc(Returns the sensitivity of outputs to a parameter on a manifold at the
last solve's solution.

Args:
    outputs: The outputs, which are expressions of the decision
             variables and parameters.
    parameter: The parameter, whose coordinates are its
               ManifoldPoint::tangent_variables().

Returns:
    The sensitivity, or no value if the last solve didn't succeed or
    its solution isn't unique or has redundant constraints.

Precondition:
    parameter is a parameter, not a decision variable or an
    expression.

Precondition:
    The problem and parameter values haven't changed since the last
    call to solve().

)doc";

constexpr char mkd_doc_slp_Problem_sensitivity_4[] =
R"doc(Returns the sensitivity of a manifold point to a parameter on a
manifold at the last solve's solution.

Args:
    output: The manifold point, whose coordinates are its
            ManifoldPoint::tangent_displacement().
    parameter: The parameter, whose coordinates are its
               ManifoldPoint::tangent_variables().

Returns:
    The sensitivity, or no value if the last solve didn't succeed or
    its solution isn't unique or has redundant constraints.

Precondition:
    parameter is a parameter, not a decision variable or an
    expression.

Precondition:
    The problem and parameter values haven't changed since the last
    call to solve().

)doc";

constexpr char mkd_doc_slp_Problem_similarity2_decision_variable[] =
R"doc(Creates a 2D similarity transform decision variable in the
optimization problem.

2D similarity transform decision variables have an initial value of
the identity.

Returns:
    A 2D similarity transform of decision variables in the
    optimization problem.

)doc";

constexpr char mkd_doc_slp_Problem_similarity2_parameter[] =
R"doc(Creates a 2D similarity transform parameter in the optimization
problem.

A parameter is a constant whose value can be changed between solves
with set_value(). Unlike constants, parameters aren't folded into
expressions.

2D similarity transform parameters have an initial value of the
identity. Set their values through translation(), rotation(), and
log_scale().

Returns:
    A 2D similarity transform of parameters in the optimization
    problem.

)doc";

constexpr char mkd_doc_slp_Problem_similarity3_decision_variable[] =
R"doc(Creates a 3D similarity transform decision variable in the
optimization problem.

3D similarity transform decision variables have an initial value of
the identity.

Returns:
    A 3D similarity transform of decision variables in the
    optimization problem.

)doc";

constexpr char mkd_doc_slp_Problem_similarity3_parameter[] =
R"doc(Creates a 3D similarity transform parameter in the optimization
problem.

A parameter is a constant whose value can be changed between solves
with set_value(). Unlike constants, parameters aren't folded into
expressions.

3D similarity transform parameters have an initial value of the
identity. Set their values through translation(), rotation(), and
log_scale().

Returns:
    A 3D similarity transform of parameters in the optimization
    problem.

)doc";

constexpr char mkd_doc_slp_Problem_solution_derivative[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_solve[] =
R"doc(Solves the optimization problem. The solution will be stored in the
original variables used to construct the problem.

Args:
    options: Solver options.
    spy: Enables writing sparsity patterns of H, Aₑ, and Aᵢ to files
         named H.spy, A_e.spy, and A_i.spy respectively during solve.
         Use tools/spy.py to plot them.

Returns:
    The solver status.

)doc";

constexpr char mkd_doc_slp_Problem_solve_ipm[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_solve_newton[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_solve_sqp[] = R"doc()doc";

constexpr char mkd_doc_slp_Problem_subject_to[] =
R"doc(Tells the solver to solve the problem while satisfying the given
equality constraint.

Args:
    constraint: The constraint to satisfy.

)doc";

constexpr char mkd_doc_slp_Problem_subject_to_2[] =
R"doc(Tells the solver to solve the problem while satisfying the given
equality constraint.

Args:
    constraint: The constraint to satisfy.

)doc";

constexpr char mkd_doc_slp_Problem_subject_to_3[] =
R"doc(Tells the solver to solve the problem while satisfying the given
inequality constraint.

Args:
    constraint: The constraint to satisfy.

)doc";

constexpr char mkd_doc_slp_Problem_subject_to_4[] =
R"doc(Tells the solver to solve the problem while satisfying the given
inequality constraint.

Args:
    constraint: The constraint to satisfy.

)doc";

constexpr char mkd_doc_slp_Problem_unit_vector_decision_variable[] =
R"doc(Creates a unit vector of decision variables in the optimization
problem.

Unit vector decision variables have an initial value of e₁ = [1, 0, …,
0]ᵀ.

Args:
    rows: The vector's dimension.

Returns:
    A unit vector of decision variables in the optimization problem.

Precondition:
    rows ≥ 2.

)doc";

constexpr char mkd_doc_slp_Problem_unit_vector_parameter[] =
R"doc(Creates a unit vector of parameters in the optimization problem.

A parameter is a constant whose value can be changed between solves
with set_value(). Unlike constants, parameters aren't folded into
expressions.

Unit vector parameters have an initial value of e₁ = [1, 0, …, 0]ᵀ.

Args:
    rows: The vector's dimension.

Returns:
    A unit vector of parameters in the optimization problem.

Precondition:
    rows ≥ 2.

)doc";

constexpr char mkd_doc_slp_Real[] =
R"doc(A real-valued autodiff expression.

Template Args:
    Scalar_: Scalar type.)doc";

constexpr char mkd_doc_slp_Real_2[] =
R"doc(A real-valued autodiff expression.

Template Args:
    Scalar_: Scalar type.)doc";

constexpr char mkd_doc_slp_Real_Real[] = R"doc(Constructs a linear Real with a value of zero.)doc";

constexpr char mkd_doc_slp_Real_Real_2[] = R"doc(Constructs an empty Real.)doc";

constexpr char mkd_doc_slp_Real_Real_3[] =
R"doc(Constructs a Real from a scalar type.

Args:
    value: The value of the Real.

)doc";

constexpr char mkd_doc_slp_Real_Real_4[] =
R"doc(Constructs a Real from a floating-point type.

Args:
    value: The value of the Real.

)doc";

constexpr char mkd_doc_slp_Real_Real_5[] =
R"doc(Constructs a Real from an integral type.

Args:
    value: The value of the Real.

)doc";

constexpr char mkd_doc_slp_Real_Real_6[] =
R"doc(Constructs a Real pointing to the specified expression.

Args:
    expr: The autodiff variable.

)doc";

constexpr char mkd_doc_slp_Real_Real_7[] =
R"doc(Constructs a Real pointing to the specified expression.

Args:
    expr: The autodiff variable.

)doc";

constexpr char mkd_doc_slp_Real_expr[] = R"doc(The expression node)doc";

constexpr char mkd_doc_slp_Real_m_graph[] =
R"doc(Used to update the value of this variable based on the values of its
dependent variables)doc";

constexpr char mkd_doc_slp_Real_m_graph_initialized[] = R"doc(Used for lazy initialization of m_graph)doc";

constexpr char mkd_doc_slp_Real_operator_assign[] =
R"doc(Assignment operator for scalar.

Args:
    value: The value of the Real.

Returns:
    This variable.

)doc";

constexpr char mkd_doc_slp_Real_operator_iadd[] =
R"doc(Real compound addition operator.

Args:
    rhs: Operator right-hand side.

Template Args:
    RHS: Operator right-hand side type: a RealOperand, or a matrix of
         autodiff expressions that converts to a Real.

Returns:
    Result of addition.

)doc";

constexpr char mkd_doc_slp_Real_operator_idiv[] =
R"doc(Real compound division operator.

Args:
    rhs: Operator right-hand side.

Template Args:
    RHS: Operator right-hand side type: a RealOperand, or a matrix of
         autodiff expressions that converts to a Real.

Returns:
    Result of division.

)doc";

constexpr char mkd_doc_slp_Real_operator_imul[] =
R"doc(Real compound multiplication operator.

Args:
    rhs: Operator right-hand side.

Template Args:
    RHS: Operator right-hand side type: a RealOperand, or a matrix of
         autodiff expressions that converts to a Real.

Returns:
    Result of multiplication.

)doc";

constexpr char mkd_doc_slp_Real_operator_isub[] =
R"doc(Real compound subtraction operator.

Args:
    rhs: Operator right-hand side.

Template Args:
    RHS: Operator right-hand side type: a RealOperand, or a matrix of
         autodiff expressions that converts to a Real.

Returns:
    Result of subtraction.

)doc";

constexpr char mkd_doc_slp_Real_set_value[] =
R"doc(Sets Real's internal value.

Args:
    value: The value of the Real.

)doc";

constexpr char mkd_doc_slp_Real_type[] =
R"doc(Returns the type of this expression (constant, linear, quadratic, or
nonlinear).

Returns:
    The type of this expression.

)doc";

constexpr char mkd_doc_slp_Real_value[] =
R"doc(Returns the value of this variable.

Returns:
    The value of this variable.

)doc";

constexpr char mkd_doc_slp_Rotation2[] =
R"doc(A 2D rotation of autodiff expressions.

The rotation by θ is stored as the unit complex number cos θ + i sin
θ, so it has no discontinuity at ±π.

Rotations are created by Problem::rotation2_decision_variable(), which
keeps them unit-length during the solve, from constant angles, and by
composition and inversion.

Template Args:
    Scalar_: Scalar type.)doc";

constexpr char mkd_doc_slp_Rotation2_2[] = R"doc()doc";

constexpr char mkd_doc_slp_Rotation2_Rotation2[] =
R"doc(Constructs a constant rotation.

Args:
    angle: The rotation angle in radians.

)doc";

constexpr char mkd_doc_slp_Rotation2_Rotation2_2[] =
R"doc(Constructs a rotation of decision variables or parameters.

Args:
    variable: The variable.

)doc";

constexpr char mkd_doc_slp_Rotation2_Rotation2_3[] =
R"doc(Constructs a rotation from an angle that depends on other variables.

This is the inverse of angle() for angles in (−π, π]. It's the
exponential map of SO(2).

Args:
    angle: The rotation angle in radians.

)doc";

constexpr char mkd_doc_slp_Rotation2_Rotation2_4[] = R"doc()doc";

constexpr char mkd_doc_slp_Rotation2_angle[] =
R"doc(Returns the rotation angle in radians.

The angle is in (−π, π]. It's discontinuous at ±π, so prefer cos() and
sin() in costs and constraints whose solutions may be near ±π.

Returns:
    The rotation angle in radians.

)doc";

constexpr char mkd_doc_slp_Rotation2_cos[] =
R"doc(Returns the real component cos θ.

Returns:
    The real component cos θ.

)doc";

constexpr char mkd_doc_slp_Rotation2_inverse[] =
R"doc(Returns the inverse rotation.

For a unit complex number, this is the conjugate.

Returns:
    The inverse rotation.

)doc";

constexpr char mkd_doc_slp_Rotation2_m_cos[] = R"doc()doc";

constexpr char mkd_doc_slp_Rotation2_m_sin[] = R"doc()doc";

constexpr char mkd_doc_slp_Rotation2_m_variable[] = R"doc()doc";

constexpr char mkd_doc_slp_Rotation2_relative_to[] =
R"doc(Returns this rotation relative to another rotation.

The result is the rotation that takes the other rotation to this one,
other⁻¹ * this. Its angle() is the angle from the other rotation to
this one, in (−π, π], so it only wraps when the rotations are
opposite.

Args:
    other: The rotation this one is expressed relative to.

Returns:
    This rotation relative to the other rotation.

)doc";

constexpr char mkd_doc_slp_Rotation2_scalar_cos[] =
R"doc(Returns the cosine of a scalar. The cos() member hides the free
function inside the class.

Args:
    x: The argument.

Returns:
    The cosine of the argument.

)doc";

constexpr char mkd_doc_slp_Rotation2_scalar_sin[] =
R"doc(Returns the sine of a scalar. The sin() member hides the free function
inside the class.

Args:
    x: The argument.

Returns:
    The sine of the argument.

)doc";

constexpr char mkd_doc_slp_Rotation2_set_value[] =
R"doc(Sets the rotation angle.

Args:
    angle: The rotation angle in radians.

)doc";

constexpr char mkd_doc_slp_Rotation2_sin[] =
R"doc(Returns the imaginary component sin θ.

Returns:
    The imaginary component sin θ.

)doc";

constexpr char mkd_doc_slp_Rotation2_tangent_displacement[] = R"doc()doc";

constexpr char mkd_doc_slp_Rotation2_tangent_variables[] = R"doc()doc";

constexpr char mkd_doc_slp_Rotation2_to_matrix[] =
R"doc(Returns the 2x2 rotation matrix.

Returns:
    The 2x2 rotation matrix.

)doc";

constexpr char mkd_doc_slp_Rotation2_value[] =
R"doc(Returns the rotation angle's value in radians, in (−π, π].

Returns:
    The rotation angle's value in radians.

)doc";

constexpr char mkd_doc_slp_Rotation3[] =
R"doc(A 3D rotation of autodiff expressions.

The rotation is stored as a unit quaternion with components ordered
(w, x, y, z), where w is the scalar part.

Rotations are created by Problem::rotation3_decision_variable(), which
keeps them unit-length during the solve, from constant Eigen
quaternions, and by composition and inversion.

q and −q represent the same rotation.

A rotation's tangent coordinates are a rotation vector in its own
frame.

Template Args:
    Scalar_: Scalar type.)doc";

constexpr char mkd_doc_slp_Rotation3_2[] = R"doc()doc";

constexpr char mkd_doc_slp_Rotation3_Rotation3[] =
R"doc(Constructs a constant rotation from a quaternion, which is normalized.

Args:
    q: The value.

Precondition:
    q has nonzero norm.

)doc";

constexpr char mkd_doc_slp_Rotation3_Rotation3_2[] =
R"doc(Constructs a rotation from a rotation vector (axis times angle in
radians).

This is the inverse of to_vector() for angles in [0, π]. It's the
exponential map of SO(3). Its value and derivatives are accurate for
all rotation vectors, including zero.

Args:
    rvec: The rotation vector. Must be 3x1.

)doc";

constexpr char mkd_doc_slp_Rotation3_Rotation3_3[] =
R"doc(Constructs a rotation of decision variables or parameters.

Args:
    variable: The variable.

)doc";

constexpr char mkd_doc_slp_Rotation3_Rotation3_4[] = R"doc()doc";

constexpr char mkd_doc_slp_Rotation3_components[] = R"doc()doc";

constexpr char mkd_doc_slp_Rotation3_from_rotation_vector[] = R"doc()doc";

constexpr char mkd_doc_slp_Rotation3_inverse[] =
R"doc(Returns the inverse rotation.

For a unit quaternion, this is the conjugate.

Returns:
    The inverse rotation.

)doc";

constexpr char mkd_doc_slp_Rotation3_m_variable[] = R"doc()doc";

constexpr char mkd_doc_slp_Rotation3_m_w[] = R"doc()doc";

constexpr char mkd_doc_slp_Rotation3_m_x[] = R"doc()doc";

constexpr char mkd_doc_slp_Rotation3_m_y[] = R"doc()doc";

constexpr char mkd_doc_slp_Rotation3_m_z[] = R"doc()doc";

constexpr char mkd_doc_slp_Rotation3_relative_to[] =
R"doc(Returns this rotation relative to another rotation.

The result is the rotation that takes the other rotation to this one
in the other rotation's frame, other⁻¹ * this. Its to_vector() is the
rotation vector from the other rotation to this one.

Args:
    other: The rotation this one is expressed relative to.

Returns:
    This rotation relative to the other rotation.

)doc";

constexpr char mkd_doc_slp_Rotation3_set_value[] =
R"doc(Sets the rotation's value to a quaternion, which is normalized.

Args:
    q: The value.

Precondition:
    q has nonzero norm.

)doc";

constexpr char mkd_doc_slp_Rotation3_tangent_displacement[] = R"doc()doc";

constexpr char mkd_doc_slp_Rotation3_tangent_variables[] = R"doc()doc";

constexpr char mkd_doc_slp_Rotation3_to_matrix[] =
R"doc(Returns the 3x3 rotation matrix.

Returns:
    The 3x3 rotation matrix.

)doc";

constexpr char mkd_doc_slp_Rotation3_to_vector[] =
R"doc(Returns the rotation vector (axis times angle in radians).

The angle is in [0, π]. The rotation vector is discontinuous at π,
where the axis flips, so it's meant for rotations well below π, like
residuals between nearby rotations. Its value, gradient, and Hessian
are accurate near the identity.

Returns:
    The rotation vector.

)doc";

constexpr char mkd_doc_slp_Rotation3_value[] =
R"doc(Returns the rotation's value as a unit quaternion.

Returns:
    The quaternion's value.

)doc";

constexpr char mkd_doc_slp_Rotation3_w[] =
R"doc(Returns the scalar component w.

Returns:
    The scalar component w.

)doc";

constexpr char mkd_doc_slp_Rotation3_x[] =
R"doc(Returns the vector component x.

Returns:
    The vector component x.

)doc";

constexpr char mkd_doc_slp_Rotation3_y[] =
R"doc(Returns the vector component y.

Returns:
    The vector component y.

)doc";

constexpr char mkd_doc_slp_Rotation3_z[] =
R"doc(Returns the vector component z.

Returns:
    The vector component z.

)doc";

constexpr char mkd_doc_slp_Similarity2[] =
R"doc(A 2D similarity transform of autodiff expressions, which represents a
transform in Sim(2).

A similarity transform is a translation t, a rotation R, and a scale s
> 0. It maps a point p in its own frame to sRp + t in the parent
frame.

The scale is stored as its logarithm σ = ln s, so s = exp(σ) is
positive for every value of σ.

Similarity transforms are created by
Problem::similarity2_decision_variable(), from constants, and from a
translation, a Rotation2, and a log scale.

Template Args:
    Scalar_: Scalar type.)doc";

constexpr char mkd_doc_slp_Similarity2_2[] = R"doc()doc";

constexpr char mkd_doc_slp_Similarity2_Similarity2[] =
R"doc(Constructs a constant similarity transform.

Args:
    translation: The translation.
    angle: The rotation angle in radians.
    scale: The scale.

Precondition:
    scale > 0.

)doc";

constexpr char mkd_doc_slp_Similarity2_Similarity2_2[] =
R"doc(Constructs a similarity transform from a translation, a rotation, and
a log scale.

Args:
    translation: The translation.
    rotation: The rotation.
    log_scale: The natural logarithm of the scale.

Precondition:
    translation is 2D.

)doc";

constexpr char mkd_doc_slp_Similarity2_inverse[] =
R"doc(Returns the inverse similarity transform.

It maps points in the parent frame to this transform's frame.

Returns:
    The inverse similarity transform.

)doc";

constexpr char mkd_doc_slp_Similarity2_log[] =
R"doc(Returns the similarity twist that moves from the identity to this
similarity transform.

This is the inverse of SimilarityTwist2::exp(), and the logarithm map
of Sim(2). The twist's angular part is in (−π, π].

Returns:
    The similarity twist.

)doc";

constexpr char mkd_doc_slp_Similarity2_log_scale[] =
R"doc(Returns the natural logarithm of the scale.

Returns:
    The natural logarithm of the scale.

)doc";

constexpr char mkd_doc_slp_Similarity2_log_scale_2[] =
R"doc(Returns the natural logarithm of the scale.

Returns:
    The natural logarithm of the scale.

)doc";

constexpr char mkd_doc_slp_Similarity2_m_log_scale[] = R"doc()doc";

constexpr char mkd_doc_slp_Similarity2_m_rotation[] = R"doc()doc";

constexpr char mkd_doc_slp_Similarity2_m_translation[] = R"doc()doc";

constexpr char mkd_doc_slp_Similarity2_relative_to[] =
R"doc(Returns this similarity transform relative to another.

The result is this transform expressed in the other transform's frame,
other⁻¹ * this. It's often used as the error between a similarity
transform and a reference.

Args:
    other: The similarity transform whose frame the result is
           expressed in.

Returns:
    This similarity transform relative to the other.

)doc";

constexpr char mkd_doc_slp_Similarity2_rotation[] =
R"doc(Returns the rotation.

Returns:
    The rotation.

)doc";

constexpr char mkd_doc_slp_Similarity2_rotation_2[] =
R"doc(Returns the rotation.

Returns:
    The rotation.

)doc";

constexpr char mkd_doc_slp_Similarity2_scale[] =
R"doc(Returns the scale.

Returns:
    The scale, exp(log_scale()).

)doc";

constexpr char mkd_doc_slp_Similarity2_tangent_displacement[] = R"doc()doc";

constexpr char mkd_doc_slp_Similarity2_tangent_variables[] = R"doc()doc";

constexpr char mkd_doc_slp_Similarity2_to_matrix[] =
R"doc(Returns the 3x3 homogeneous transformation matrix.

Returns:
    The 3x3 homogeneous transformation matrix.

)doc";

constexpr char mkd_doc_slp_Similarity2_translation[] =
R"doc(Returns the translation.

Returns:
    The translation.

)doc";

constexpr char mkd_doc_slp_Similarity2_translation_2[] =
R"doc(Returns the translation.

Returns:
    The translation.

)doc";

constexpr char mkd_doc_slp_Similarity3[] =
R"doc(A 3D similarity transform of autodiff expressions, which represents a
transform in Sim(3).

A similarity transform is a translation t, a rotation R, and a scale s
> 0. It maps a point p in its own frame to sRp + t in the parent
frame.

The scale is stored as its logarithm σ = ln s, so s = exp(σ) is
positive for every value of σ.

Similarity transforms are created by
Problem::similarity3_decision_variable(), from constants, and from a
translation, a Rotation3, and a log scale.

Template Args:
    Scalar_: Scalar type.)doc";

constexpr char mkd_doc_slp_Similarity3_2[] = R"doc()doc";

constexpr char mkd_doc_slp_Similarity3_Coeffs[] =
R"doc(The coefficients of W = A I + BΦ + CΦ².

With log scale σ and rotation angle θ,

  A = ∫₀¹ e^(σt) dt = (e^σ − 1)/σ B = 1/θ ∫₀¹ e^(σt) sin θt dt C =
  1/θ² ∫₀¹ e^(σt) (1 − cos θt) dt)doc";

constexpr char mkd_doc_slp_Similarity3_Coeffs_A[] = R"doc(A = (e^σ − 1)/σ.)doc";

constexpr char mkd_doc_slp_Similarity3_Coeffs_B[] = R"doc(B = 1/θ ∫₀¹ e^(σt) sin θt dt.)doc";

constexpr char mkd_doc_slp_Similarity3_Coeffs_C[] = R"doc(C = 1/θ² ∫₀¹ e^(σt) (1 − cos θt) dt.)doc";

constexpr char mkd_doc_slp_Similarity3_Similarity3[] =
R"doc(Constructs a constant similarity transform.

Args:
    translation: The translation.
    rotation: The rotation. It's normalized.
    scale: The scale.

Precondition:
    rotation has nonzero norm.

Precondition:
    scale > 0.

)doc";

constexpr char mkd_doc_slp_Similarity3_Similarity3_2[] =
R"doc(Constructs a similarity transform from a translation, a rotation, and
a log scale.

Args:
    translation: The translation.
    rotation: The rotation.
    log_scale: The natural logarithm of the scale.

Precondition:
    translation is 3D.

)doc";

constexpr char mkd_doc_slp_Similarity3_inverse[] =
R"doc(Returns the inverse similarity transform.

It maps points in the parent frame to this transform's frame.

Returns:
    The inverse similarity transform.

)doc";

constexpr char mkd_doc_slp_Similarity3_log[] =
R"doc(Returns the similarity twist that moves from the identity to this
similarity transform.

This is the inverse of SimilarityTwist3::exp(), and the logarithm map
of Sim(3). The twist's angular part is the rotation's to_vector(),
whose angle is in [0, π].

Returns:
    The similarity twist.

)doc";

constexpr char mkd_doc_slp_Similarity3_log_scale[] =
R"doc(Returns the natural logarithm of the scale.

Returns:
    The natural logarithm of the scale.

)doc";

constexpr char mkd_doc_slp_Similarity3_log_scale_2[] =
R"doc(Returns the natural logarithm of the scale.

Returns:
    The natural logarithm of the scale.

)doc";

constexpr char mkd_doc_slp_Similarity3_m_log_scale[] = R"doc()doc";

constexpr char mkd_doc_slp_Similarity3_m_rotation[] = R"doc()doc";

constexpr char mkd_doc_slp_Similarity3_m_translation[] = R"doc()doc";

constexpr char mkd_doc_slp_Similarity3_relative_to[] =
R"doc(Returns this similarity transform relative to another.

The result is this transform expressed in the other transform's frame,
other⁻¹ * this. It's often used as the error between a similarity
transform and a reference.

Args:
    other: The similarity transform whose frame the result is
           expressed in.

Returns:
    This similarity transform relative to the other.

)doc";

constexpr char mkd_doc_slp_Similarity3_rotation[] =
R"doc(Returns the rotation.

Returns:
    The rotation.

)doc";

constexpr char mkd_doc_slp_Similarity3_rotation_2[] =
R"doc(Returns the rotation.

Returns:
    The rotation.

)doc";

constexpr char mkd_doc_slp_Similarity3_scale[] =
R"doc(Returns the scale.

Returns:
    The scale, exp(log_scale()).

)doc";

constexpr char mkd_doc_slp_Similarity3_tangent_displacement[] = R"doc()doc";

constexpr char mkd_doc_slp_Similarity3_tangent_variables[] = R"doc()doc";

constexpr char mkd_doc_slp_Similarity3_to_matrix[] =
R"doc(Returns the 4x4 homogeneous transformation matrix.

Returns:
    The 4x4 homogeneous transformation matrix.

)doc";

constexpr char mkd_doc_slp_Similarity3_translation[] =
R"doc(Returns the translation.

Returns:
    The translation.

)doc";

constexpr char mkd_doc_slp_Similarity3_translation_2[] =
R"doc(Returns the translation.

Returns:
    The translation.

)doc";

constexpr char mkd_doc_slp_Similarity3_w_coeffs[] =
R"doc(Returns the coefficients of W = ∫₀¹ e^(σt) R(tφ) dt = A I + BΦ + CΦ²,
the matrix that maps a similarity twist's linear part to the
translation of its exponential, where Φ is the cross product matrix of
φ.

A comes from expm1_over_x(). B and C are power series in σ and θ² for
σ² + θ² < 1 and closed forms otherwise, so their values and
derivatives are accurate everywhere. With 20 terms, each series'
truncation error is below ε for σ² + θ² < 1.

Args:
    σ: The log scale.
    s: θ², where θ = ‖φ‖ is the rotation angle.

Returns:
    The coefficients.

)doc";

constexpr char mkd_doc_slp_SimilarityTwist2[] =
R"doc(A 2D similarity twist of autodiff expressions.

A similarity twist is a velocity and log-scale rate, or the change in
similarity transform from moving at constant rates for some time. It
has a linear part (dx, dy), an angular part dθ, and a log-scale part
dσ.

exp() treats the similarity twist as a change in similarity transform
with dθ in radians. It returns the similarity transform reached by
moving along the twist from the identity. Similarity2::log() is its
inverse.

`similarity * twist.exp()` applies the twist intrinsically, in the
transform's own frame. `twist.exp() * similarity` applies it
extrinsically, in the world frame.

To integrate a constant velocity and log-scale rate, with the angular
part in rad/s, multiply them by a duration first: `similarity *
(velocity * dt).exp()`.

Template Args:
    Scalar_: Scalar type.)doc";

constexpr char mkd_doc_slp_SimilarityTwist2_SimilarityTwist2[] =
R"doc(Constructs a similarity twist from its linear, angular, and log-scale
parts.

Args:
    linear: The linear part (dx, dy).
    angular: The angular part dθ.
    log_scale: The log-scale part dσ.

Precondition:
    linear is 2x1.

)doc";

constexpr char mkd_doc_slp_SimilarityTwist2_angular[] =
R"doc(Returns the angular part dθ.

Returns:
    The angular part.

)doc";

constexpr char mkd_doc_slp_SimilarityTwist2_angular_2[] =
R"doc(Returns the angular part dθ.

Returns:
    The angular part.

)doc";

constexpr char mkd_doc_slp_SimilarityTwist2_exp[] =
R"doc(Returns the similarity transform reached by moving along this twist
from the identity.

This is the exponential map of Sim(2). Its value and derivatives are
accurate for all twists, including those with zero angular or log-
scale parts.

Returns:
    The similarity transform.

)doc";

constexpr char mkd_doc_slp_SimilarityTwist2_linear[] =
R"doc(Returns the linear part (dx, dy).

Returns:
    The linear part.

)doc";

constexpr char mkd_doc_slp_SimilarityTwist2_linear_2[] =
R"doc(Returns the linear part (dx, dy).

Returns:
    The linear part.

)doc";

constexpr char mkd_doc_slp_SimilarityTwist2_log_scale[] =
R"doc(Returns the log-scale part dσ.

Returns:
    The log-scale part.

)doc";

constexpr char mkd_doc_slp_SimilarityTwist2_log_scale_2[] =
R"doc(Returns the log-scale part dσ.

Returns:
    The log-scale part.

)doc";

constexpr char mkd_doc_slp_SimilarityTwist2_m_angular[] = R"doc()doc";

constexpr char mkd_doc_slp_SimilarityTwist2_m_linear[] = R"doc()doc";

constexpr char mkd_doc_slp_SimilarityTwist2_m_log_scale[] = R"doc()doc";

constexpr char mkd_doc_slp_SimilarityTwist3[] =
R"doc(A 3D similarity twist of autodiff expressions.

A similarity twist is a velocity and log-scale rate, or the change in
similarity transform from moving at constant rates for some time. It
has a linear part (dx, dy, dz), an angular part (rx, ry, rz), and a
log-scale part dσ. The angular part is a rotation vector.

exp() treats the similarity twist as a change in similarity transform
with its angular part in radians. It returns the similarity transform
reached by moving along the twist from the identity.
Similarity3::log() is its inverse.

`similarity * twist.exp()` applies the twist intrinsically, in the
transform's own frame. `twist.exp() * similarity` applies it
extrinsically, in the world frame.

To integrate a constant velocity and log-scale rate, with the angular
part in rad/s, multiply them by a duration first: `similarity *
(velocity * dt).exp()`.

Template Args:
    Scalar_: Scalar type.)doc";

constexpr char mkd_doc_slp_SimilarityTwist3_SimilarityTwist3[] =
R"doc(Constructs a similarity twist from its linear, angular, and log-scale
parts.

Args:
    linear: The linear part (dx, dy, dz).
    angular: The angular part (rx, ry, rz).
    log_scale: The log-scale part dσ.

Precondition:
    linear is 3x1.

Precondition:
    angular is 3x1.

)doc";

constexpr char mkd_doc_slp_SimilarityTwist3_angular[] =
R"doc(Returns the angular part (rx, ry, rz).

Returns:
    The angular part.

)doc";

constexpr char mkd_doc_slp_SimilarityTwist3_angular_2[] =
R"doc(Returns the angular part (rx, ry, rz).

Returns:
    The angular part.

)doc";

constexpr char mkd_doc_slp_SimilarityTwist3_exp[] =
R"doc(Returns the similarity transform reached by moving along this twist
from the identity.

This is the exponential map of Sim(3). Its value and derivatives are
accurate for all twists, including those with zero angular or log-
scale parts.

Returns:
    The similarity transform.

)doc";

constexpr char mkd_doc_slp_SimilarityTwist3_linear[] =
R"doc(Returns the linear part (dx, dy, dz).

Returns:
    The linear part.

)doc";

constexpr char mkd_doc_slp_SimilarityTwist3_linear_2[] =
R"doc(Returns the linear part (dx, dy, dz).

Returns:
    The linear part.

)doc";

constexpr char mkd_doc_slp_SimilarityTwist3_log_scale[] =
R"doc(Returns the log-scale part dσ.

Returns:
    The log-scale part.

)doc";

constexpr char mkd_doc_slp_SimilarityTwist3_log_scale_2[] =
R"doc(Returns the log-scale part dσ.

Returns:
    The log-scale part.

)doc";

constexpr char mkd_doc_slp_SimilarityTwist3_m_angular[] = R"doc()doc";

constexpr char mkd_doc_slp_SimilarityTwist3_m_linear[] = R"doc()doc";

constexpr char mkd_doc_slp_SimilarityTwist3_m_log_scale[] = R"doc()doc";

constexpr char mkd_doc_slp_Submatrix[] =
R"doc(A submatrix of autodiff expressions with reference semantics.

Template Args:
    Mat: The type of the matrix whose storage this class points to.
    Rows: Number of rows at compile time: 1 or Dynamic.
    Cols: Number of columns at compile time: 1 or Dynamic.)doc";

constexpr char mkd_doc_slp_Submatrix_H[] =
R"doc(Returns the conjugate transpose of the submatrix.

Returns:
    The conjugate transpose of the submatrix.

)doc";

constexpr char mkd_doc_slp_Submatrix_Submatrix[] = R"doc(Copy constructor.)doc";

constexpr char mkd_doc_slp_Submatrix_Submatrix_2[] = R"doc(Move constructor.)doc";

constexpr char mkd_doc_slp_Submatrix_Submatrix_3[] =
R"doc(Constructs a Submatrix pointing to all of the given matrix.

Args:
    mat: The matrix to which to point.

)doc";

constexpr char mkd_doc_slp_Submatrix_Submatrix_4[] =
R"doc(Constructs a Submatrix pointing to a subset of the given matrix.

Args:
    mat: The matrix to which to point.
    row_offset: The block's row offset.
    col_offset: The block's column offset.
    block_rows: The number of rows in the block.
    block_cols: The number of columns in the block.

)doc";

constexpr char mkd_doc_slp_Submatrix_Submatrix_5[] =
R"doc(Constructs a Submatrix pointing to a subset of the given matrix.

Args:
    mat: The matrix to which to point.
    row_slice: The matrix's rows in the block.
    col_slice: The matrix's columns in the block.

)doc";

constexpr char mkd_doc_slp_Submatrix_T[] =
R"doc(Returns the transpose of the submatrix.

Returns:
    The transpose of the submatrix.

)doc";

constexpr char mkd_doc_slp_Submatrix_begin[] =
R"doc(Returns begin iterator.

Returns:
    Begin iterator.

)doc";

constexpr char mkd_doc_slp_Submatrix_begin_2[] =
R"doc(Returns begin iterator.

Returns:
    Begin iterator.

)doc";

constexpr char mkd_doc_slp_Submatrix_block[] =
R"doc(Returns a block of the submatrix.

Args:
    row_offset: The row offset of the block selection.
    col_offset: The column offset of the block selection.
    block_rows: The number of rows in the block selection.
    block_cols: The number of columns in the block selection.

Returns:
    A block of the submatrix.

Precondition:
    0 ≤ row_offset ≤ rows().

Precondition:
    0 ≤ col_offset ≤ cols().

Precondition:
    0 ≤ block_rows ≤ rows() − row_offset.

Precondition:
    0 ≤ block_cols ≤ cols() − col_offset.

)doc";

constexpr char mkd_doc_slp_Submatrix_block_2[] =
R"doc(Returns a block of the submatrix.

Args:
    row_offset: The row offset of the block selection.
    col_offset: The column offset of the block selection.
    block_rows: The number of rows in the block selection.
    block_cols: The number of columns in the block selection.

Returns:
    A block of the submatrix.

Precondition:
    0 ≤ row_offset ≤ rows().

Precondition:
    0 ≤ col_offset ≤ cols().

Precondition:
    0 ≤ block_rows ≤ rows() − row_offset.

Precondition:
    0 ≤ block_cols ≤ cols() − col_offset.

)doc";

constexpr char mkd_doc_slp_Submatrix_cbegin[] =
R"doc(Returns const begin iterator.

Returns:
    Const begin iterator.

)doc";

constexpr char mkd_doc_slp_Submatrix_cend[] =
R"doc(Returns const end iterator.

Returns:
    Const end iterator.

)doc";

constexpr char mkd_doc_slp_Submatrix_col[] =
R"doc(Returns a column slice of the submatrix.

Args:
    col: The column to slice.

Returns:
    A column slice of the submatrix.

Precondition:
    0 ≤ col < cols().

)doc";

constexpr char mkd_doc_slp_Submatrix_col_2[] =
R"doc(Returns a column slice of the submatrix.

Args:
    col: The column to slice.

Returns:
    A column slice of the submatrix.

Precondition:
    0 ≤ col < cols().

)doc";

constexpr char mkd_doc_slp_Submatrix_cols[] =
R"doc(Returns the number of columns in the matrix.

Returns:
    The number of columns in the matrix.

)doc";

constexpr char mkd_doc_slp_Submatrix_conj[] =
R"doc(Returns the coefficient-wise complex conjugate of the submatrix.

Returns:
    The coefficient-wise complex conjugate of the submatrix.

)doc";

constexpr char mkd_doc_slp_Submatrix_const_iterator[] = R"doc()doc";

constexpr char mkd_doc_slp_Submatrix_const_iterator_const_iterator[] = R"doc()doc";

constexpr char mkd_doc_slp_Submatrix_const_iterator_const_iterator_2[] = R"doc()doc";

constexpr char mkd_doc_slp_Submatrix_const_iterator_m_index[] = R"doc()doc";

constexpr char mkd_doc_slp_Submatrix_const_iterator_m_mat[] = R"doc()doc";

constexpr char mkd_doc_slp_Submatrix_const_iterator_operator_dec[] = R"doc()doc";

constexpr char mkd_doc_slp_Submatrix_const_iterator_operator_dec_2[] = R"doc()doc";

constexpr char mkd_doc_slp_Submatrix_const_iterator_operator_eq[] = R"doc()doc";

constexpr char mkd_doc_slp_Submatrix_const_iterator_operator_inc[] = R"doc()doc";

constexpr char mkd_doc_slp_Submatrix_const_iterator_operator_inc_2[] = R"doc()doc";

constexpr char mkd_doc_slp_Submatrix_const_iterator_operator_mul[] = R"doc()doc";

constexpr char mkd_doc_slp_Submatrix_crbegin[] =
R"doc(Returns const reverse begin iterator.

Returns:
    Const reverse begin iterator.

)doc";

constexpr char mkd_doc_slp_Submatrix_crend[] =
R"doc(Returns const reverse end iterator.

Returns:
    Const reverse end iterator.

)doc";

constexpr char mkd_doc_slp_Submatrix_cwise_transform[] =
R"doc(Transforms the matrix coefficient-wise with a unary operator.

Args:
    unary_op: The unary operator to use for the transform operation.

Template Args:
    F: Unary operator type.

Returns:
    Result of the unary operator. Its element type is the operator's
    return type.

)doc";

constexpr char mkd_doc_slp_Submatrix_dot[] =
R"doc(Returns the dot product with another vector.

For complex vectors, this vector's elements are conjugated.

Args:
    other: The other vector.

Returns:
    The dot product.

Precondition:
    other is a vector with the same number of elements.

)doc";

constexpr char mkd_doc_slp_Submatrix_end[] =
R"doc(Returns end iterator.

Returns:
    End iterator.

)doc";

constexpr char mkd_doc_slp_Submatrix_end_2[] =
R"doc(Returns end iterator.

Returns:
    End iterator.

)doc";

constexpr char mkd_doc_slp_Submatrix_exp[] =
R"doc(Returns the matrix exponential.

Returns:
    The matrix exponential.

)doc";

constexpr char mkd_doc_slp_Submatrix_imag[] =
R"doc(Returns the imaginary part of each element.

Returns:
    The imaginary part of each element.

)doc";

constexpr char mkd_doc_slp_Submatrix_iterator[] = R"doc()doc";

constexpr char mkd_doc_slp_Submatrix_iterator_iterator[] = R"doc()doc";

constexpr char mkd_doc_slp_Submatrix_iterator_iterator_2[] = R"doc()doc";

constexpr char mkd_doc_slp_Submatrix_iterator_m_index[] = R"doc()doc";

constexpr char mkd_doc_slp_Submatrix_iterator_m_mat[] = R"doc()doc";

constexpr char mkd_doc_slp_Submatrix_iterator_operator_dec[] = R"doc()doc";

constexpr char mkd_doc_slp_Submatrix_iterator_operator_dec_2[] = R"doc()doc";

constexpr char mkd_doc_slp_Submatrix_iterator_operator_eq[] = R"doc()doc";

constexpr char mkd_doc_slp_Submatrix_iterator_operator_inc[] = R"doc()doc";

constexpr char mkd_doc_slp_Submatrix_iterator_operator_inc_2[] = R"doc()doc";

constexpr char mkd_doc_slp_Submatrix_iterator_operator_mul[] = R"doc()doc";

constexpr char mkd_doc_slp_Submatrix_m_cols[] = R"doc()doc";

constexpr char mkd_doc_slp_Submatrix_m_mat[] = R"doc()doc";

constexpr char mkd_doc_slp_Submatrix_m_rows[] = R"doc()doc";

constexpr char mkd_doc_slp_Submatrix_norm[] =
R"doc(Returns the 2-norm of a vector or the Frobenius norm of a matrix.

The norm isn't differentiable at zero. For constraints and costs that
can reach zero norm, use squared_norm().

Returns:
    The norm of the submatrix.

)doc";

constexpr char mkd_doc_slp_Submatrix_operator_T0_Element[] =
R"doc(Implicit conversion operator from a submatrix whose type is 1x1 to its
element.

)doc";

constexpr char mkd_doc_slp_Submatrix_operator_T0_Element_2[] =
R"doc(Explicit conversion operator from a 1x1 submatrix to its element.

Precondition:
    The submatrix is 1x1.

)doc";

constexpr char mkd_doc_slp_Submatrix_operator_array[] =
R"doc(Returns the element at the given row and column.

Args:
    row: The row.
    col: The column.

Returns:
    The element at the given row and column.

Precondition:
    0 ≤ row < rows().

Precondition:
    0 ≤ col < cols().

)doc";

constexpr char mkd_doc_slp_Submatrix_operator_array_2[] =
R"doc(Returns the element at the given row and column.

Args:
    row: The row.
    col: The column.

Returns:
    The element at the given row and column.

Precondition:
    0 ≤ row < rows().

Precondition:
    0 ≤ col < cols().

)doc";

constexpr char mkd_doc_slp_Submatrix_operator_array_3[] =
R"doc(Returns the element at the given index.

Args:
    index: The index.

Returns:
    The element at the given index.

Precondition:
    0 ≤ index < rows() · cols().

)doc";

constexpr char mkd_doc_slp_Submatrix_operator_array_4[] =
R"doc(Returns the element at the given index.

Args:
    index: The index.

Returns:
    The element at the given index.

Precondition:
    0 ≤ index < rows() · cols().

)doc";

constexpr char mkd_doc_slp_Submatrix_operator_array_5[] =
R"doc(Returns a slice of the submatrix.

Args:
    row_slice: The row slice.
    col_slice: The column slice.

Returns:
    A slice of the submatrix.

)doc";

constexpr char mkd_doc_slp_Submatrix_operator_array_6[] =
R"doc(Returns a slice of the submatrix.

Args:
    row_slice: The row slice.
    col_slice: The column slice.

Returns:
    A slice of the submatrix.

)doc";

constexpr char mkd_doc_slp_Submatrix_operator_array_7[] =
R"doc(Returns a slice of the submatrix from resolved row and column indices.

Args:
    row_slice: The submatrix's rows in the slice.
    col_slice: The submatrix's columns in the slice.

Returns:
    A slice of the submatrix.

)doc";

constexpr char mkd_doc_slp_Submatrix_operator_array_8[] =
R"doc(Returns a slice of the submatrix from resolved row and column indices.

Args:
    row_slice: The submatrix's rows in the slice.
    col_slice: The submatrix's columns in the slice.

Returns:
    A slice of the submatrix.

)doc";

constexpr char mkd_doc_slp_Submatrix_operator_array_9[] =
R"doc(Returns a slice of the vector.

Args:
    slice: The slice.

Returns:
    A slice of the vector with the same orientation.

)doc";

constexpr char mkd_doc_slp_Submatrix_operator_array_10[] =
R"doc(Returns a slice of the vector.

Args:
    slice: The slice.

Returns:
    A slice of the vector with the same orientation.

)doc";

constexpr char mkd_doc_slp_Submatrix_operator_assign[] =
R"doc(Assigns a Submatrix to the block.

Args:
    values: Submatrix of values.

Returns:
    This submatrix.

Precondition:
    values has the same dimensions as the submatrix.

)doc";

constexpr char mkd_doc_slp_Submatrix_operator_assign_2[] =
R"doc(Assigns a Submatrix to the block.

Args:
    values: Submatrix of values.

Returns:
    This submatrix.

Precondition:
    values has the same dimensions as the submatrix.

)doc";

constexpr char mkd_doc_slp_Submatrix_operator_assign_3[] =
R"doc(Assigns a scalar to the block.

Args:
    value: Value to assign.

Returns:
    This submatrix.

Precondition:
    The submatrix is 1x1.

)doc";

constexpr char mkd_doc_slp_Submatrix_operator_assign_4[] =
R"doc(Assigns an Eigen matrix to the block.

Args:
    values: Eigen matrix of values to assign.

Template Args:
    Derived: Eigen matrix type.

Returns:
    This submatrix.

Precondition:
    values has the same dimensions as the submatrix.

)doc";

constexpr char mkd_doc_slp_Submatrix_operator_assign_5[] =
R"doc(Assigns a matrix to the block.

Args:
    values: Matrix of values.

Returns:
    This submatrix.

Precondition:
    values has the same dimensions as the submatrix.

)doc";

constexpr char mkd_doc_slp_Submatrix_operator_assign_6[] =
R"doc(Assigns a matrix to the block.

Args:
    values: Matrix of values.

Returns:
    This submatrix.

Precondition:
    values has the same dimensions as the submatrix.

)doc";

constexpr char mkd_doc_slp_Submatrix_operator_iadd[] =
R"doc(Compound addition-assignment operator.

Args:
    rhs: Operand to add.

Returns:
    Result of addition.

Precondition:
    rhs has the same dimensions as the submatrix.

)doc";

constexpr char mkd_doc_slp_Submatrix_operator_iadd_2[] =
R"doc(Compound addition-assignment operator.

Args:
    rhs: Operand to add.

Returns:
    Result of addition.

Precondition:
    The submatrix is 1x1.

)doc";

constexpr char mkd_doc_slp_Submatrix_operator_idiv[] =
R"doc(Compound matrix division-assignment operator.

Args:
    rhs: Operand to divide.

Returns:
    Result of division.

)doc";

constexpr char mkd_doc_slp_Submatrix_operator_imul[] =
R"doc(Compound matrix multiplication-assignment operator.

Args:
    rhs: Operand to multiply.

Returns:
    Result of multiplication.

Precondition:
    rhs is square with as many rows as the submatrix has columns.

)doc";

constexpr char mkd_doc_slp_Submatrix_operator_imul_2[] =
R"doc(Compound matrix multiplication-assignment operator.

Args:
    rhs: Operand to multiply.

Returns:
    Result of multiplication.

)doc";

constexpr char mkd_doc_slp_Submatrix_operator_isub[] =
R"doc(Compound subtraction-assignment operator.

Args:
    rhs: Operand to subtract.

Returns:
    Result of subtraction.

Precondition:
    rhs has the same dimensions as the submatrix.

)doc";

constexpr char mkd_doc_slp_Submatrix_operator_isub_2[] =
R"doc(Compound subtraction-assignment operator.

Args:
    rhs: Operand to subtract.

Returns:
    Result of subtraction.

Precondition:
    The submatrix is 1x1.

)doc";

constexpr char mkd_doc_slp_Submatrix_rbegin[] =
R"doc(Returns reverse begin iterator.

Returns:
    Reverse begin iterator.

)doc";

constexpr char mkd_doc_slp_Submatrix_rbegin_2[] =
R"doc(Returns const reverse begin iterator.

Returns:
    Const reverse begin iterator.

)doc";

constexpr char mkd_doc_slp_Submatrix_real[] =
R"doc(Returns the real part of each element.

Returns:
    The real part of each element.

)doc";

constexpr char mkd_doc_slp_Submatrix_rend[] =
R"doc(Returns reverse end iterator.

Returns:
    Reverse end iterator.

)doc";

constexpr char mkd_doc_slp_Submatrix_rend_2[] =
R"doc(Returns const reverse end iterator.

Returns:
    Const reverse end iterator.

)doc";

constexpr char mkd_doc_slp_Submatrix_row[] =
R"doc(Returns a row slice of the submatrix.

Args:
    row: The row to slice.

Returns:
    A row slice of the submatrix.

Precondition:
    0 ≤ row < rows().

)doc";

constexpr char mkd_doc_slp_Submatrix_row_2[] =
R"doc(Returns a row slice of the submatrix.

Args:
    row: The row to slice.

Returns:
    A row slice of the submatrix.

Precondition:
    0 ≤ row < rows().

)doc";

constexpr char mkd_doc_slp_Submatrix_rows[] =
R"doc(Returns the number of rows in the matrix.

Returns:
    The number of rows in the matrix.

)doc";

constexpr char mkd_doc_slp_Submatrix_set_value[] =
R"doc(Assigns a scalar to the block.

Args:
    value: Value to assign.

Precondition:
    The submatrix is 1x1.

)doc";

constexpr char mkd_doc_slp_Submatrix_set_value_2[] =
R"doc(Sets the block's internal values.

Args:
    values: Eigen matrix of values.

Template Args:
    Derived: Eigen matrix type.

Precondition:
    values has the same dimensions as the submatrix.

)doc";

constexpr char mkd_doc_slp_Submatrix_size[] =
R"doc(Returns number of elements in matrix.

Returns:
    Number of elements in matrix.

)doc";

constexpr char mkd_doc_slp_Submatrix_squared_norm[] =
R"doc(Returns the squared norm of the submatrix, the sum of its elements'
squared magnitudes.

Returns:
    The squared norm of the submatrix.

)doc";

constexpr char mkd_doc_slp_Submatrix_trace[] =
R"doc(Returns the trace of the submatrix, the sum of its diagonal.

Returns:
    The trace of the submatrix.

Precondition:
    The submatrix is square.

)doc";

constexpr char mkd_doc_slp_Submatrix_value[] =
R"doc(Returns an element of the submatrix.

Args:
    row: The row of the element to return.
    col: The column of the element to return.

Returns:
    An element of the submatrix.

)doc";

constexpr char mkd_doc_slp_Submatrix_value_2[] =
R"doc(Returns an element of the submatrix.

Args:
    index: The index of the element to return.

Returns:
    An element of the submatrix.

Precondition:
    0 ≤ index < rows() · cols().

)doc";

constexpr char mkd_doc_slp_Submatrix_value_3[] =
R"doc(Returns the contents of the submatrix.

Returns:
    The contents of the submatrix.

)doc";

constexpr char mkd_doc_slp_Submatrix_view[] =
R"doc(Returns a block of the submatrix with the given compile-time shape.

Args:
    row_offset: The row offset of the block selection.
    col_offset: The column offset of the block selection.
    block_rows: The number of rows in the block selection.
    block_cols: The number of columns in the block selection.

Template Args:
    R: Number of block rows at compile time.
    C: Number of block columns at compile time.

Returns:
    A block of the submatrix.

)doc";

constexpr char mkd_doc_slp_Submatrix_view_2[] =
R"doc(Returns a block of the submatrix with the given compile-time shape.

Args:
    row_offset: The row offset of the block selection.
    col_offset: The column offset of the block selection.
    block_rows: The number of rows in the block selection.
    block_cols: The number of columns in the block selection.

Template Args:
    R: Number of block rows at compile time.
    C: Number of block columns at compile time.

Returns:
    A block of the submatrix.

)doc";

constexpr char mkd_doc_slp_TimestepMethod[] = R"doc(Enum describing the type of system timestep.)doc";

constexpr char mkd_doc_slp_TimestepMethod_FIXED[] = R"doc(The timestep is a fixed constant.)doc";

constexpr char mkd_doc_slp_TimestepMethod_VARIABLE[] = R"doc(The timesteps are allowed to vary as independent decision variables.)doc";

constexpr char mkd_doc_slp_TimestepMethod_VARIABLE_SINGLE[] =
R"doc(The timesteps are equal length but allowed to vary as a single
decision variable.)doc";

constexpr char mkd_doc_slp_TranscriptionMethod[] =
R"doc(Enum describing an OCP transcription method.

https://underactuated.mit.edu/trajopt.html goes into more detail on
transcription methods.)doc";

constexpr char mkd_doc_slp_TranscriptionMethod_DIRECT_TRANSCRIPTION[] =
R"doc(The state at each knot point is made of decision variables constrained
to the integrated dynamics from the previous knot point. The input is
held constant over each timestep.

This supports explicit ODEs and discrete dynamics. Explicit ODEs are
integrated with rk4(), which is unstable when the timestep exceeds
2.785 times the system's fastest time constant.)doc";

constexpr char mkd_doc_slp_TranscriptionMethod_HERMITE_SIMPSON_COLLOCATION[] =
R"doc(The trajectory is modeled as a series of cubic polynomials where the
centerpoint slope is constrained. The input varies linearly between
knot points. This is often just called direct collocation.

This requires an explicit ODE. It's stable at timesteps too long for
rk4(), but doesn't damp dynamics much faster than the timestep.)doc";

constexpr char mkd_doc_slp_TranscriptionMethod_RADAU_COLLOCATION[] =
R"doc(The trajectory is modeled as a series of cubic polynomials, one per
timestep, that satisfy the dynamics at the timestep's three Radau IIA
collocation points. The input is held constant over each timestep. The
states at the two interior collocation points are extra decision
variables.

This requires an explicit ODE. It's stable for any timestep and damps
dynamics much faster than the timestep.)doc";

constexpr char mkd_doc_slp_TranscriptionMethod_SINGLE_SHOOTING[] =
R"doc(The state at each knot point is an explicit function of the initial
state and all previous inputs. The input is held constant over each
timestep.

This supports explicit ODEs and discrete dynamics. Explicit ODEs are
integrated with rk4(), which is unstable when the timestep exceeds
2.785 times the system's fastest time constant.)doc";

constexpr char mkd_doc_slp_Twist2[] =
R"doc(A 2D twist of autodiff expressions.

A twist is a velocity, or the change in pose from moving at a constant
velocity for some time. It has a linear part (dx, dy) and an angular
part dθ.

exp() treats the twist as a change in pose with dθ in radians. It
returns the pose reached by moving from the identity along an arc of
constant curvature. Pose2::log() is its inverse.

`pose * twist.exp()` applies the twist intrinsically, in the pose's
own frame. `twist.exp() * pose` applies it extrinsically, in the world
frame.

To integrate a constant velocity, with its angular part in rad/s,
multiply it by a duration first: `pose * (velocity * dt).exp()`.

Template Args:
    Scalar_: Scalar type.)doc";

constexpr char mkd_doc_slp_Twist2_Twist2[] =
R"doc(Constructs a twist from its linear and angular parts.

Args:
    linear: The linear part (dx, dy).
    angular: The angular part dθ.

Precondition:
    linear is 2x1.

)doc";

constexpr char mkd_doc_slp_Twist2_angular[] =
R"doc(Returns the angular part dθ.

Returns:
    The angular part.

)doc";

constexpr char mkd_doc_slp_Twist2_angular_2[] =
R"doc(Returns the angular part dθ.

Returns:
    The angular part.

)doc";

constexpr char mkd_doc_slp_Twist2_exp[] =
R"doc(Returns the pose reached by moving along this twist from the identity.

This is the exponential map of SE(2). Its value and derivatives are
accurate for all twists, including those with zero angular part.

Returns:
    The pose.

)doc";

constexpr char mkd_doc_slp_Twist2_linear[] =
R"doc(Returns the linear part (dx, dy).

Returns:
    The linear part.

)doc";

constexpr char mkd_doc_slp_Twist2_linear_2[] =
R"doc(Returns the linear part (dx, dy).

Returns:
    The linear part.

)doc";

constexpr char mkd_doc_slp_Twist2_m_angular[] = R"doc()doc";

constexpr char mkd_doc_slp_Twist2_m_linear[] = R"doc()doc";

constexpr char mkd_doc_slp_Twist3[] =
R"doc(A 3D twist of autodiff expressions.

A twist is a velocity, or the change in pose from moving at a constant
velocity for some time. It has a linear part (dx, dy, dz) and an
angular part (rx, ry, rz). The angular part is a rotation vector.

exp() treats the twist as a change in pose with its angular part in
radians. It returns the pose reached by moving from the identity along
a screw motion. Pose3::log() is its inverse.

`pose * twist.exp()` applies the twist intrinsically, in the pose's
own frame. `twist.exp() * pose` applies it extrinsically, in the world
frame.

To integrate a constant velocity, with its angular part in rad/s,
multiply it by a duration first: `pose * (velocity * dt).exp()`.

Template Args:
    Scalar_: Scalar type.)doc";

constexpr char mkd_doc_slp_Twist3_Twist3[] =
R"doc(Constructs a twist from its linear and angular parts.

Args:
    linear: The linear part (dx, dy, dz).
    angular: The angular part (rx, ry, rz).

Precondition:
    linear is 3x1.

Precondition:
    angular is 3x1.

)doc";

constexpr char mkd_doc_slp_Twist3_angular[] =
R"doc(Returns the angular part (rx, ry, rz).

Returns:
    The angular part.

)doc";

constexpr char mkd_doc_slp_Twist3_angular_2[] =
R"doc(Returns the angular part (rx, ry, rz).

Returns:
    The angular part.

)doc";

constexpr char mkd_doc_slp_Twist3_exp[] =
R"doc(Returns the pose reached by moving along this twist from the identity.

This is the exponential map of SE(3). Its value and derivatives are
accurate for all twists, including those with zero angular part.

Returns:
    The pose.

)doc";

constexpr char mkd_doc_slp_Twist3_linear[] =
R"doc(Returns the linear part (dx, dy, dz).

Returns:
    The linear part.

)doc";

constexpr char mkd_doc_slp_Twist3_linear_2[] =
R"doc(Returns the linear part (dx, dy, dz).

Returns:
    The linear part.

)doc";

constexpr char mkd_doc_slp_Twist3_m_angular[] = R"doc()doc";

constexpr char mkd_doc_slp_Twist3_m_linear[] = R"doc()doc";

constexpr char mkd_doc_slp_UnitVector[] =
R"doc(A unit-length column vector of autodiff expressions.

UnitVectors are created by Problem::unit_vector_decision_variable(n),
which keeps them on the unit sphere during the solve, from constant
Eigen vectors, and by operations that preserve unit length, like
negation and rotation. Operations that don't preserve unit length,
like addition and scaling, return a RealVector.

Elements are read-only. A UnitVector converts implicitly to a
RealVector or RealMatrix for use in general expressions.

A unit vector's tangent coordinates are in an orthonormal basis of its
tangent space, which depends on its current value.

Template Args:
    Scalar_: Scalar type.)doc";

constexpr char mkd_doc_slp_UnitVector_T[] =
R"doc(Returns the transpose.

Returns:
    The transpose.

)doc";

constexpr char mkd_doc_slp_UnitVector_UnitVector[] =
R"doc(Constructs a constant unit vector from the normalized values.

Args:
    values: The values.

Precondition:
    values is a column vector.

Precondition:
    values has nonzero norm.

)doc";

constexpr char mkd_doc_slp_UnitVector_UnitVector_2[] =
R"doc(Constructs a unit vector of decision variables or parameters.

Args:
    variable: The variable.

)doc";

constexpr char mkd_doc_slp_UnitVector_UnitVector_3[] = R"doc()doc";

constexpr char mkd_doc_slp_UnitVector_begin[] =
R"doc(Returns an iterator to the beginning of the vector.

Returns:
    An iterator to the beginning of the vector.

)doc";

constexpr char mkd_doc_slp_UnitVector_cols[] =
R"doc(Returns the number of columns, which is always 1.

Returns:
    The number of columns.

)doc";

constexpr char mkd_doc_slp_UnitVector_dot[] =
R"doc(Returns the dot product with another vector.

Args:
    rhs: The other vector.

Returns:
    The dot product.

Precondition:
    rhs has as many rows as the vector.

)doc";

constexpr char mkd_doc_slp_UnitVector_end[] =
R"doc(Returns an iterator to the end of the vector.

Returns:
    An iterator to the end of the vector.

)doc";

constexpr char mkd_doc_slp_UnitVector_m_storage[] = R"doc()doc";

constexpr char mkd_doc_slp_UnitVector_m_variable[] = R"doc()doc";

constexpr char mkd_doc_slp_UnitVector_operator_array[] =
R"doc(Returns an element.

Args:
    row: The row of the element to return.

Returns:
    An element.

Precondition:
    0 ≤ row < rows().

)doc";

constexpr char mkd_doc_slp_UnitVector_operator_array_2[] =
R"doc(Returns an element.

Args:
    row: The row of the element to return.
    col: The column of the element to return.

Returns:
    An element.

Precondition:
    0 ≤ row < rows().

Precondition:
    col = 0.

)doc";

constexpr char mkd_doc_slp_UnitVector_operator_slp_Matrix[] =
R"doc(Implicit conversion to a RealVector or RealMatrix.

Template Args:
    Cols: Number of columns at compile time: 1 or Dynamic.

Returns:
    The vector as a column vector.

)doc";

constexpr char mkd_doc_slp_UnitVector_rows[] =
R"doc(Returns the number of rows.

Returns:
    The number of rows.

)doc";

constexpr char mkd_doc_slp_UnitVector_set_value[] =
R"doc(Sets the vector's values to the normalized values.

Args:
    values: The values.

Precondition:
    values is a column vector with as many rows as the vector.

Precondition:
    values has nonzero norm.

)doc";

constexpr char mkd_doc_slp_UnitVector_tangent_displacement[] = R"doc()doc";

constexpr char mkd_doc_slp_UnitVector_tangent_variables[] = R"doc()doc";

constexpr char mkd_doc_slp_UnitVector_value[] =
R"doc(Returns an element's value.

Args:
    row: The row of the element whose value to return.

Returns:
    An element's value.

Precondition:
    0 ≤ row < rows().

)doc";

constexpr char mkd_doc_slp_UnitVector_value_2[] =
R"doc(Returns the vector's values.

Returns:
    The vector's values.

)doc";

constexpr char mkd_doc_slp_abs[] =
R"doc(abs() for Complexes: the magnitude √(a² + b²).

The magnitude isn't differentiable at zero.

Args:
    x: The argument.

Template Args:
    Z: Complex type.

Returns:
    The magnitude of x.

)doc";

constexpr char mkd_doc_slp_abs_2[] =
R"doc(abs() for Reals.

The magnitude isn't differentiable at zero.

Args:
    x: The argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The absolute value of x.

)doc";

constexpr char mkd_doc_slp_acos[] =
R"doc(acos() for Complexes.

Args:
    x: The argument.

Template Args:
    Z: Complex type.

Returns:
    The arccosine of x.

)doc";

constexpr char mkd_doc_slp_acos_2[] =
R"doc(acos() for Reals.

Args:
    x: The argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The arccosine of x.

)doc";

constexpr char mkd_doc_slp_arg[] =
R"doc(arg() for Complexes: the angle atan2(b, a) in radians.

The angle isn't differentiable at zero or continuous across the
negative real axis.

Args:
    x: The argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The angle of x in radians.

)doc";

constexpr char mkd_doc_slp_asin[] =
R"doc(asin() for Complexes.

Args:
    x: The argument.

Template Args:
    Z: Complex type.

Returns:
    The arcsine of x.

)doc";

constexpr char mkd_doc_slp_asin_2[] =
R"doc(asin() for Reals.

Args:
    x: The argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The arcsine of x.

)doc";

constexpr char mkd_doc_slp_atan[] =
R"doc(atan() for Complexes.

Args:
    x: The argument.

Template Args:
    Z: Complex type.

Returns:
    The arctangent of x.

)doc";

constexpr char mkd_doc_slp_atan_2[] =
R"doc(atan() for Reals.

Args:
    x: The argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The arctangent of x.

)doc";

constexpr char mkd_doc_slp_atan2[] =
R"doc(atan2() for Reals.

Args:
    y: The y argument.
    x: The x argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The angle of the point (x, y) in radians.

)doc";

constexpr char mkd_doc_slp_atan2_2[] =
R"doc(atan2() for Reals.

Args:
    y: The y argument.
    x: The x argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The angle of the point (x, y) in radians.

)doc";

constexpr char mkd_doc_slp_atan2_3[] =
R"doc(atan2() for Reals.

Args:
    y: The y argument.
    x: The x argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The angle of the point (x, y) in radians.

)doc";

constexpr char mkd_doc_slp_block[] =
R"doc(Assembles a matrix from a nested list of blocks.

Args:
    list: The nested list of blocks.

Template Args:
    Element: Element type.

Returns:
    The assembled matrix.

Precondition:
    Blocks in the same row have the same number of rows. In [[A, B],
    [C]], A.rows() = B.rows().

Precondition:
    Every block row has the same number of columns. In [[A, B], [C]],
    [A, B].cols() = C.cols().

)doc";

constexpr char mkd_doc_slp_block_2[] =
R"doc(Assembles a RealMatrix from a nested list of blocks.

This overload is for blocks that convert to RealMatrix, like
expressions of Eigen matrices.

Args:
    list: The nested list of blocks.

Template Args:
    Scalar: Scalar type.

Returns:
    The assembled matrix.

Precondition:
    Blocks in the same row have the same number of rows. In [[A, B],
    [C]], A.rows() = B.rows().

Precondition:
    Every block row has the same number of columns. In [[A, B], [C]],
    [A, B].cols() = C.cols().

)doc";

constexpr char mkd_doc_slp_block_3[] =
R"doc(Assembles a RealMatrix from a nested list of blocks.

This overload is for Python bindings only.

Args:
    list: The nested list of blocks.

Template Args:
    Scalar: Scalar type.

Returns:
    The assembled matrix.

Precondition:
    Blocks in the same row have the same number of rows. In [[A, B],
    [C]], A.rows() = B.rows().

Precondition:
    Every block row has the same number of columns. In [[A, B], [C]],
    [A, B].cols() = C.cols().

)doc";

constexpr char mkd_doc_slp_block_4[] =
R"doc(Assembles a ComplexMatrix from a nested list of blocks.

This overload is for blocks that convert to ComplexMatrix, like
expressions of Eigen matrices.

Args:
    list: The nested list of blocks.

Template Args:
    Scalar: Scalar type.

Returns:
    The assembled matrix.

Precondition:
    Blocks in the same row have the same number of rows. In [[A, B],
    [C]], A.rows() = B.rows().

Precondition:
    Every block row has the same number of columns. In [[A, B], [C]],
    [A, B].cols() = C.cols().

)doc";

constexpr char mkd_doc_slp_block_5[] =
R"doc(Assembles a ComplexMatrix from a nested list of blocks.

This overload is for Python bindings only.

Args:
    list: The nested list of blocks.

Template Args:
    Scalar: Scalar type.

Returns:
    The assembled matrix.

Precondition:
    Blocks in the same row have the same number of rows. In [[A, B],
    [C]], A.rows() = B.rows().

Precondition:
    Every block row has the same number of columns. In [[A, B], [C]],
    [A, B].cols() = C.cols().

)doc";

constexpr char mkd_doc_slp_block_diag[] =
R"doc(Assembles a block diagonal matrix from blocks.

The blocks go along the diagonal in order, and every element outside
them is zero. The blocks don't have to be square. A scalar is a 1 × 1
block.

Args:
    blocks: The blocks, which are matrices and scalars.

Template Args:
    Blocks: Block types.

Returns:
    The assembled matrix.

)doc";

constexpr char mkd_doc_slp_bounds[] =
R"doc(Helper function for creating bound constraints.

Args:
    l: Lower bound.
    x: Real to bound.
    u: Upper bound.

Template Args:
    L: Lower bound type.
    X: Type of the Real to bound.
    U: Upper bound type.
    Scalar: Scalar type.

Returns:
    The bound constraints.

)doc";

constexpr char mkd_doc_slp_cauchy_loss[] =
R"doc(Returns the Cauchy loss of a squared residual, c² log(1 + r²/c²).

The loss is r² for r ≪ c, and residuals much larger than c barely
affect the solution. The loss isn't convex in r for r > c.

Args:
    r_sq: The squared residual r², such as a vector residual's squared
          norm.
    c: The scale.

Template Args:
    Scalar: Scalar type.

Returns:
    The loss.

Precondition:
    c > 0.

)doc";

constexpr char mkd_doc_slp_cbrt[] =
R"doc(cbrt() for Reals.

Args:
    x: The argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The cube root of x.

)doc";

constexpr char mkd_doc_slp_clamp[] =
R"doc(clamp() for Reals.

Returns lo if x < lo, hi if x > hi, and x otherwise.

Args:
    x: The argument.
    lo: The lower bound.
    hi: The upper bound.

Template Args:
    Scalar: Scalar type.

Returns:
    x clamped to [lo, hi].

Precondition:
    lo ≤ hi.

)doc";

constexpr char mkd_doc_slp_conj[] =
R"doc(conj() for Complexes.

Args:
    x: The argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The complex conjugate of x.

)doc";

constexpr char mkd_doc_slp_cos[] =
R"doc(cos() for Complexes.

Args:
    x: The argument.

Template Args:
    Z: Complex type.

Returns:
    The cosine of x.

)doc";

constexpr char mkd_doc_slp_cos_2[] =
R"doc(cos() for Reals.

Args:
    x: The argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The cosine of x.

)doc";

constexpr char mkd_doc_slp_cosh[] =
R"doc(cosh() for Complexes.

Args:
    x: The argument.

Template Args:
    Z: Complex type.

Returns:
    The hyperbolic cosine of x.

)doc";

constexpr char mkd_doc_slp_cosh_2[] =
R"doc(cosh() for Reals.

Args:
    x: The argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The hyperbolic cosine of x.

)doc";

constexpr char mkd_doc_slp_covariance[] =
R"doc(Returns an estimate's covariance at the last solve's solution.

Call this after solve() and before changing the problem or its
parameters' values.

The covariance is SΣSᵀ, where S is Problem::sensitivity() of the
estimate to the measurements. It's exact to first order in the
measurement noise.

Args:
    problem: The problem.
    estimate: The estimate, which is an expression of the decision
              variables and parameters.
    measurements: The measurements, which are parameters.
    Σ: The measurements' noise covariance matrix.

Template Args:
    Scalar: Scalar type.

Returns:
    The covariance, or no value if Problem::sensitivity() returns no
    value.

Precondition:
    Σ is square with one row per measurement coordinate.

)doc";

constexpr char mkd_doc_slp_covariance_2[] =
R"doc(Returns a manifold point estimate's covariance at the last solve's
solution.

Call this after solve() and before changing the problem or its
parameters' values.

Args:
    problem: The problem.
    estimate: The estimate, which is an expression of the decision
              variables and parameters. A manifold point's covariance
              is over its ManifoldPoint::tangent_displacement().
    measurements: The measurements, which are parameters.
    Σ: The measurements' noise covariance matrix.

Template Args:
    Scalar: Scalar type.

Returns:
    The covariance, or no value if Problem::sensitivity() returns no
    value.

Precondition:
    Σ is square with one row per measurement coordinate.

)doc";

constexpr char mkd_doc_slp_covariance_3[] =
R"doc(Returns an estimate's covariance from a measurement on a manifold at
the last solve's solution.

Call this after solve() and before changing the problem or its
parameters' values.

Args:
    problem: The problem.
    estimate: The estimate, which is an expression of the decision
              variables and parameters.
    measurement: The measurement, which is a parameter.
    Σ: The measurement's noise covariance matrix. A manifold point's
       covariance is over its ManifoldPoint::tangent_variables().

Template Args:
    Scalar: Scalar type.

Returns:
    The covariance, or no value if Problem::sensitivity() returns no
    value.

Precondition:
    Σ is square with one row per measurement coordinate.

)doc";

constexpr char mkd_doc_slp_covariance_4[] =
R"doc(Returns a manifold point estimate's covariance from a measurement on a
manifold at the last solve's solution.

Call this after solve() and before changing the problem or its
parameters' values.

Args:
    problem: The problem.
    estimate: The estimate, which is an expression of the decision
              variables and parameters. A manifold point's covariance
              is over its ManifoldPoint::tangent_displacement().
    measurement: The measurement, which is a parameter.
    Σ: The measurement's noise covariance matrix. A manifold point's
       covariance is over its ManifoldPoint::tangent_variables().

Template Args:
    Scalar: Scalar type.

Returns:
    The covariance, or no value if Problem::sensitivity() returns no
    value.

Precondition:
    Σ is square with one row per measurement coordinate.

)doc";

constexpr char mkd_doc_slp_cross[] =
R"doc(Returns the cross product of two 2D or 3D vectors.

Args:
    a: The first vector.
    b: The second vector.

Template Args:
    LHS: Type of a.
    RHS: Type of b.
    Scalar: Scalar type.

Returns:
    a × b, with one element in 2D and three in 3D.

Precondition:
    a and b are both 2D or both 3D column vectors.

)doc";

constexpr char mkd_doc_slp_cwise_transform[] =
R"doc(Transforms two matrix operands coefficient-wise with a binary
operator.

At least one operand is a matrix of autodiff expressions.

Args:
    lhs: The left-hand side of the binary operator.
    rhs: The right-hand side of the binary operator.
    binary_op: The binary operator to use for the transform operation.

Template Args:
    LHS: Left-hand side operand type.
    RHS: Right-hand side operand type.
    F: Binary operator type.

Returns:
    Result of the binary operator. Its element type is the operator's
    return type.

Precondition:
    lhs and rhs have the same dimensions.

)doc";

constexpr char mkd_doc_slp_detail_assemble_blocks[] =
R"doc(Assembles a matrix from a nested list of blocks.

Args:
    list: The nested list of blocks.

Template Args:
    Matrix: Matrix type.
    List: Nested list type.

Returns:
    The assembled matrix.

Precondition:
    Blocks in the same row have the same number of rows. In [[A, B],
    [C]], A.rows() = B.rows().

Precondition:
    Every block row has the same number of columns. In [[A, B], [C]],
    [A, B].cols() = C.cols().

)doc";

constexpr char mkd_doc_slp_detail_atan2_over_norm[] =
R"doc(Returns atan2(n, w)/n, where n = √n².

Near n = 0, atan2(n, w)/n loses precision, and its derivatives are
infinite at n = 0. Where w > 0 and n is small relative to w, this uses

  atan2(n, w)/n = 1/w atan(√t)/√t
                = 1/w (1 − t/3 + t²/5 − t³/7 + …)

with t = n²/w², a series in n² that's smooth at n = 0. Truncating it
after t⁷ makes its Hessian error grow like n¹⁴, and the atan2 form's
Hessian roundoff grows like ε/n³, so they cross at t ≈ ε^(2/17).

The result is infinite at n = 0 with w < 0.

Args:
    n_sq: n².
    w: w.

Returns:
    atan2(n, w)/n.

)doc";

constexpr char mkd_doc_slp_detail_elements[] =
R"doc(Returns a matrix's elements in row-major order.

Args:
    matrix: The matrix.

Template Args:
    Scalar: Scalar type.

Returns:
    The elements.

)doc";

constexpr char mkd_doc_slp_detail_exp_pade[] =
R"doc(Returns the numerator P and denominator Q of the (13, 13) Padé
approximant of a square matrix's exponential, exp(A)Q ≈ P.

Args:
    A: The matrix.

Template Args:
    Matrix: Matrix type.
    Scalar: Scalar type.

Returns:
    The numerator and denominator.

)doc";

constexpr char mkd_doc_slp_detail_gradient_tree[] =
R"doc(Returns the variable's gradient tree.

This function lazily allocates variables, so elements of the returned
RealMatrix will be empty if the corresponding element of wrt had no
adjoint. Ensure Real::expr isn't nullptr before calling member
functions.

Args:
    top_list: Topologically sorted graph from parent to child.
    wrt: Variables with respect to which to compute the gradient.

Template Args:
    Scalar: Scalar type.

Returns:
    The variable's gradient tree.

Precondition:
    wrt is a column vector.

)doc";

constexpr char mkd_doc_slp_detail_gradient_tree_2[] = R"doc()doc";

constexpr char mkd_doc_slp_detail_solve[] =
R"doc(Solves the matrix equation AX = B for X.

Args:
    A: The left-hand side.
    B: The right-hand side.

Template Args:
    Element: Element type.
    RHS: Type of B.

Returns:
    The solution X.

Precondition:
    A.rows() = B.rows().

)doc";

constexpr char mkd_doc_slp_detail_solve_closed_form[] =
R"doc(Solves the matrix equation AX = B for X with a closed-form inverse of
A.

Args:
    A: The left-hand side.
    B: The right-hand side.

Template Args:
    MatA: Type of A.
    MatB: Type of B.

Returns:
    The solution X.

Precondition:
    A is square with 1 to 4 rows.

)doc";

constexpr char mkd_doc_slp_detail_sphere_log[] =
R"doc(Returns the sphere's logarithm map log_b(a) in an orthonormal basis of
b's tangent space.

log_b(a) is the tangent vector at b that points toward a, with length
equal to the angle between a and b. Its only zero is a = b.

The basis comes from a Householder reflection built around b's current
value. It's valid unless b later moves to that reflection's one
singular point, which is more than 90° from b's current value.

Args:
    a: The unit vector the logarithm points to.
    b: The unit vector whose tangent space the logarithm is in.

Returns:
    The n − 1 components of log_b(a).

Precondition:
    a and b have the same dimension.

)doc";

constexpr char mkd_doc_slp_erf[] =
R"doc(erf() for Reals.

Args:
    x: The argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The error function of x.

)doc";

constexpr char mkd_doc_slp_exp[] =
R"doc(exp() for Complexes.

Args:
    x: The argument.

Template Args:
    Z: Complex type.

Returns:
    e raised to the power x.

)doc";

constexpr char mkd_doc_slp_exp_2[] =
R"doc(Returns the pose reached by moving along this twist from the identity.

This is the exponential map of SE(2). Its value and derivatives are
accurate for all twists, including those with zero angular part.

Returns:
    The pose.

)doc";

constexpr char mkd_doc_slp_exp_3[] =
R"doc(Returns the pose reached by moving along this twist from the identity.

This is the exponential map of SE(3). Its value and derivatives are
accurate for all twists, including those with zero angular part.

Returns:
    The pose.

)doc";

constexpr char mkd_doc_slp_exp_4[] =
R"doc(exp() for Reals.

Args:
    x: The argument.

Template Args:
    Scalar: Scalar type.

Returns:
    e raised to the power x.

)doc";

constexpr char mkd_doc_slp_exp_5[] =
R"doc(Returns the similarity transform reached by moving along this twist
from the identity.

This is the exponential map of Sim(2). Its value and derivatives are
accurate for all twists, including those with zero angular or log-
scale parts.

Returns:
    The similarity transform.

)doc";

constexpr char mkd_doc_slp_exp_6[] =
R"doc(Returns the similarity transform reached by moving along this twist
from the identity.

This is the exponential map of Sim(3). Its value and derivatives are
accurate for all twists, including those with zero angular or log-
scale parts.

Returns:
    The similarity transform.

)doc";

constexpr char mkd_doc_slp_geman_mcclure_loss[] =
R"doc(Returns the Geman–McClure loss of a squared residual, c²r²/(c² + r²).

The loss is r² for r ≪ c, and residuals much larger than c have almost
no effect on the solution. The loss isn't convex in r for r > c/√3.

Args:
    r_sq: The squared residual r², such as a vector residual's squared
          norm.
    c: The scale.

Template Args:
    Scalar: Scalar type.

Returns:
    The loss.

Precondition:
    c > 0.

)doc";

constexpr char mkd_doc_slp_hypot[] =
R"doc(hypot() for Reals.

Args:
    x: The x argument.
    y: The y argument.

Template Args:
    Scalar: Scalar type.

Returns:
    √(x² + y²).

)doc";

constexpr char mkd_doc_slp_hypot_2[] =
R"doc(hypot() for Reals.

Args:
    x: The x argument.
    y: The y argument.

Template Args:
    Scalar: Scalar type.

Returns:
    √(x² + y²).

)doc";

constexpr char mkd_doc_slp_hypot_3[] =
R"doc(hypot() for Reals.

Args:
    x: The x argument.
    y: The y argument.

Template Args:
    Scalar: Scalar type.

Returns:
    √(x² + y²).

)doc";

constexpr char mkd_doc_slp_hypot_4[] =
R"doc(hypot() for Reals.

Args:
    x: The x argument.
    y: The y argument.
    z: The z argument.

Template Args:
    Scalar: Scalar type.

Returns:
    √(x² + y² + z²).

)doc";

constexpr char mkd_doc_slp_if_else[] =
R"doc(Returns t if the equality constraint cond is satisfied, otherwise f.

Args:
    cond: A scalar equality constraint.
    t: Value selected when cond is satisfied.
    f: Value selected when cond is violated.

Template Args:
    Scalar: Scalar type.
    T: Type of the value selected when cond is satisfied.
    F: Type of the value selected when cond is violated.

Returns:
    t if cond is satisfied, otherwise f.

)doc";

constexpr char mkd_doc_slp_if_else_2[] =
R"doc(Returns t if the inequality constraint cond is satisfied, otherwise f.

Args:
    cond: A scalar inequality constraint.
    t: Value selected when cond is satisfied.
    f: Value selected when cond is violated.

Template Args:
    Scalar: Scalar type.
    T: Type of the value selected when cond is satisfied.
    F: Type of the value selected when cond is violated.

Returns:
    t if cond is satisfied, otherwise f.

)doc";

constexpr char mkd_doc_slp_if_else_3[] =
R"doc(Returns t if the equality constraint cond is satisfied, otherwise f.

For example, if_else(x == y, t, f) returns t if x = y, otherwise f.

The condition is evaluated on the current values of its operands each
time the result is evaluated, and the gradient only flows through the
selected branch. Both branches are evaluated regardless of which one
is selected.

Args:
    cond: A scalar equality constraint.
    t: Value selected when cond is satisfied.
    f: Value selected when cond is violated.

Template Args:
    Scalar: Scalar type.

Returns:
    t if cond is satisfied, otherwise f.

Precondition:
    cond is a single constraint.

)doc";

constexpr char mkd_doc_slp_if_else_4[] =
R"doc(Returns t if the inequality constraint cond is satisfied, otherwise f.

For example, if_else(x < y, t, f) returns t if x < y, otherwise f.
Strict comparisons (< and >) exclude equality and non-strict
comparisons (≤ and ≥) include it.

The condition is evaluated on the current values of its operands each
time the result is evaluated, and the gradient only flows through the
selected branch. Both branches are evaluated regardless of which one
is selected.

Args:
    cond: A scalar inequality constraint.
    t: Value selected when cond is satisfied.
    f: Value selected when cond is violated.

Template Args:
    Scalar: Scalar type.

Returns:
    t if cond is satisfied, otherwise f.

Precondition:
    cond is a single constraint.

)doc";

constexpr char mkd_doc_slp_imag[] =
R"doc(imag() for Complexes.

Args:
    x: The argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The imaginary part of x.

)doc";

constexpr char mkd_doc_slp_log[] =
R"doc(log() for Complexes.

Args:
    x: The argument.

Template Args:
    Z: Complex type.

Returns:
    The natural logarithm of x.

)doc";

constexpr char mkd_doc_slp_log_2[] =
R"doc(log() for Reals.

Args:
    x: The argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The natural logarithm of x.

)doc";

constexpr char mkd_doc_slp_log10[] =
R"doc(log10() for Complexes.

Args:
    x: The argument.

Template Args:
    Z: Complex type.

Returns:
    The base-10 logarithm of x.

)doc";

constexpr char mkd_doc_slp_log10_2[] =
R"doc(log10() for Reals.

Args:
    x: The argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The base-10 logarithm of x.

)doc";

constexpr char mkd_doc_slp_make_constraints[] = R"doc()doc";

constexpr char mkd_doc_slp_make_constraints_2[] = R"doc()doc";

constexpr char mkd_doc_slp_make_constraints_3[] = R"doc()doc";

constexpr char mkd_doc_slp_make_constraints_4[] = R"doc()doc";

constexpr char mkd_doc_slp_max[] =
R"doc(max() for Reals.

Returns the greater of a and b. If the values are equivalent, returns
a.

Args:
    a: The a argument.
    b: The b argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The greater of a and b.

)doc";

constexpr char mkd_doc_slp_max_2[] =
R"doc(max() for Reals.

Returns the greater of a and b. If the values are equivalent, returns
a.

Args:
    a: The a argument.
    b: The b argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The greater of a and b.

)doc";

constexpr char mkd_doc_slp_max_3[] =
R"doc(max() for Reals.

Returns the greater of a and b. If the values are equivalent, returns
a.

Args:
    a: The a argument.
    b: The b argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The greater of a and b.

)doc";

constexpr char mkd_doc_slp_min[] =
R"doc(min() for Reals.

Returns the lesser of a and b. If the values are equivalent, returns
a.

Args:
    a: The a argument.
    b: The b argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The lesser of a and b.

)doc";

constexpr char mkd_doc_slp_min_2[] =
R"doc(min() for Reals.

Returns the lesser of a and b. If the values are equivalent, returns
a.

Args:
    a: The a argument.
    b: The b argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The lesser of a and b.

)doc";

constexpr char mkd_doc_slp_min_3[] =
R"doc(min() for Reals.

Returns the lesser of a and b. If the values are equivalent, returns
a.

Args:
    a: The a argument.
    b: The b argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The lesser of a and b.

)doc";

constexpr char mkd_doc_slp_operator_add[] =
R"doc(Real-std::complex addition operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Template Args:
    Scalar: Scalar type.

Returns:
    Result of addition.

)doc";

constexpr char mkd_doc_slp_operator_add_2[] =
R"doc(std::complex-Real addition operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Template Args:
    Scalar: Scalar type.

Returns:
    Result of addition.

)doc";

constexpr char mkd_doc_slp_operator_add_3[] =
R"doc(Unary plus operator.

Args:
    lhs: Operand for unary plus.

Template Args:
    Mat: Operand type.

Returns:
    A copy of the operand.

)doc";

constexpr char mkd_doc_slp_operator_add_4[] =
R"doc(Binary addition operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Template Args:
    LHS: Operator left-hand side type.
    RHS: Operator right-hand side type.
    Scalar: Scalar type.

Returns:
    Result of addition.

Precondition:
    lhs and rhs have the same dimensions.

)doc";

constexpr char mkd_doc_slp_operator_add_5[] =
R"doc(Binary addition operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Template Args:
    LHS: Operator left-hand side type.
    RHS: Operator right-hand side type.
    Scalar: Scalar type.

Returns:
    Result of addition.

Precondition:
    lhs and rhs have the same dimensions.

)doc";

constexpr char mkd_doc_slp_operator_add_6[] =
R"doc(Adds two similarity twists.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Returns:
    The sum.

)doc";

constexpr char mkd_doc_slp_operator_add_7[] =
R"doc(Adds two similarity twists.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Returns:
    The sum.

)doc";

constexpr char mkd_doc_slp_operator_add_8[] =
R"doc(Adds two twists.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Returns:
    The sum.

)doc";

constexpr char mkd_doc_slp_operator_add_9[] =
R"doc(Adds two twists.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Returns:
    The sum.

)doc";

constexpr char mkd_doc_slp_operator_add_10[] =
R"doc(Unary plus operator.

Args:
    v: The vector.

Returns:
    The vector.

)doc";

constexpr char mkd_doc_slp_operator_add_11[] =
R"doc(Addition operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Returns:
    The sum.

)doc";

constexpr char mkd_doc_slp_operator_add_12[] =
R"doc(Addition operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Returns:
    The sum.

)doc";

constexpr char mkd_doc_slp_operator_add_13[] =
R"doc(Addition operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Returns:
    The sum.

)doc";

constexpr char mkd_doc_slp_operator_div[] =
R"doc(Real-std::complex division operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Template Args:
    Scalar: Scalar type.

Returns:
    Result of division.

)doc";

constexpr char mkd_doc_slp_operator_div_2[] =
R"doc(std::complex-Real division operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Template Args:
    Scalar: Scalar type.

Returns:
    Result of division.

)doc";

constexpr char mkd_doc_slp_operator_div_3[] =
R"doc(Binary division operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Template Args:
    LHS: Operator left-hand side type.
    RHS: Operator right-hand side type.
    Scalar: Scalar type.

Returns:
    Result of division.

)doc";

constexpr char mkd_doc_slp_operator_div_4[] =
R"doc(Binary division operator for a 1x1 matrix divisor.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Template Args:
    LHS: Operator left-hand side type.
    RHS: Operator right-hand side type.
    Scalar: Scalar type.

Returns:
    Result of division.

)doc";

constexpr char mkd_doc_slp_operator_div_5[] =
R"doc(Binary division operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Template Args:
    LHS: Operator left-hand side type.
    RHS: Operator right-hand side type.
    Scalar: Scalar type.

Returns:
    Result of division.

)doc";

constexpr char mkd_doc_slp_operator_div_6[] =
R"doc(Binary division operator for a 1x1 matrix divisor.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Template Args:
    LHS: Operator left-hand side type.
    RHS: Operator right-hand side type.
    Scalar: Scalar type.

Returns:
    Result of division.

)doc";

constexpr char mkd_doc_slp_operator_div_7[] =
R"doc(Division operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Returns:
    The quotient.

)doc";

constexpr char mkd_doc_slp_operator_eq[] =
R"doc(Equality operator that returns equality constraints on the real and
imaginary parts of two Complexes.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Template Args:
    Scalar: Scalar type.

Returns:
    The equality constraints.

)doc";

constexpr char mkd_doc_slp_operator_eq_2[] =
R"doc(Equality operator that returns equality constraints on the real and
imaginary parts of a Complex and a scalar.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Template Args:
    Scalar: Scalar type.
    RHS: Right-hand side type.

Returns:
    The equality constraints.

)doc";

constexpr char mkd_doc_slp_operator_eq_3[] =
R"doc(Equality operator that returns equality constraints on the real and
imaginary parts of a scalar and a Complex.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Template Args:
    Scalar: Scalar type.
    LHS: Left-hand side type.

Returns:
    The equality constraints.

)doc";

constexpr char mkd_doc_slp_operator_eq_4[] =
R"doc(Equality operator that returns equality constraints on the real and
imaginary parts of a Real and a std::complex.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Template Args:
    Scalar: Scalar type.

Returns:
    The equality constraints.

)doc";

constexpr char mkd_doc_slp_operator_eq_5[] =
R"doc(Equality operator that returns equality constraints on the real and
imaginary parts of a std::complex and a Real.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Template Args:
    Scalar: Scalar type.

Returns:
    The equality constraints.

)doc";

constexpr char mkd_doc_slp_operator_eq_6[] =
R"doc(Equality operator that returns an equality constraint for two lines.

The constraint is two equations in rhs's frame: lhs's direction has no
component along rhs's y-axis, and neither does the difference of the
lines' closest points to the origin. Its only solutions are equal
lines, with either sign of direction.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Returns:
    The equality constraint.

)doc";

constexpr char mkd_doc_slp_operator_eq_7[] =
R"doc(Equality operator that returns an equality constraint for two lines.

The constraint is four equations in rhs's frame: lhs's direction has
no components along rhs's x- and y-axes, and neither does the
difference of the lines' closest points to the origin. Its only
solutions are equal lines, with either sign of direction.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Returns:
    The equality constraint.

)doc";

constexpr char mkd_doc_slp_operator_eq_8[] =
R"doc(Equality operator that returns equality constraints on the real and
imaginary parts of each entry of two matrices.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Template Args:
    LHS: Left-hand side type.
    RHS: Right-hand side type.
    Scalar: Scalar type.

Returns:
    The equality constraints.

Precondition:
    lhs and rhs have the same dimensions.

)doc";

constexpr char mkd_doc_slp_operator_eq_9[] =
R"doc(Equality operator that returns equality constraints on the real and
imaginary parts of each entry of a matrix and a scalar.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Template Args:
    LHS: Left-hand side type.
    RHS: Right-hand side type.
    Scalar: Scalar type.

Returns:
    The equality constraints.

)doc";

constexpr char mkd_doc_slp_operator_eq_10[] =
R"doc(Equality operator that returns equality constraints on the real and
imaginary parts of each entry of a scalar and a matrix.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Template Args:
    LHS: Left-hand side type.
    RHS: Right-hand side type.
    Scalar: Scalar type.

Returns:
    The equality constraints.

)doc";

constexpr char mkd_doc_slp_operator_eq_11[] =
R"doc(Equality operator that returns an equality constraint for two poses.

The constraint is that the translations are equal and the rotations
are equal. See Rotation2's operator==.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Returns:
    The equality constraint.

)doc";

constexpr char mkd_doc_slp_operator_eq_12[] =
R"doc(Equality operator that returns an equality constraint for two poses.

The constraint is that the translations are equal and the rotations
are equal. See Rotation3's operator==.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Returns:
    The equality constraint.

)doc";

constexpr char mkd_doc_slp_operator_eq_13[] =
R"doc(Equality operator that returns an equality constraint for two Reals.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Template Args:
    LHS: Left-hand side type.
    RHS: Right-hand side type.
    Scalar: Scalar type.

Returns:
    The equality constraint.

)doc";

constexpr char mkd_doc_slp_operator_eq_14[] =
R"doc(Equality operator that returns an equality constraint for two Reals.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Template Args:
    LHS: Left-hand side type.
    RHS: Right-hand side type.
    Scalar: Scalar type.

Returns:
    The equality constraint.

)doc";

constexpr char mkd_doc_slp_operator_eq_15[] =
R"doc(Equality operator that returns an equality constraint for two Reals.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Template Args:
    LHS: Left-hand side type.
    RHS: Right-hand side type.
    Scalar: Scalar type.

Returns:
    The equality constraint.

)doc";

constexpr char mkd_doc_slp_operator_eq_16[] =
R"doc(Equality operator that returns an equality constraint for two
rotations.

The constraint is that the angle of lhs relative to rhs is zero. Its
only solution is lhs = rhs, and it's well-conditioned for rotations up
to π apart.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Returns:
    The equality constraint.

)doc";

constexpr char mkd_doc_slp_operator_eq_17[] =
R"doc(Equality operator that returns an equality constraint for two
rotations.

The constraint is that the rotation vector of lhs relative to rhs is
zero. Its only solution is lhs = rhs (as rotations, so q and −q are
both solutions), and it's well-conditioned for rotations up to π
apart.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Returns:
    The equality constraint.

)doc";

constexpr char mkd_doc_slp_operator_eq_18[] =
R"doc(Equality operator that returns an equality constraint for two
similarity transforms.

The constraint is that the translations are equal, the rotations are
equal, and the log scales are equal. See Rotation2's operator==.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Returns:
    The equality constraint.

)doc";

constexpr char mkd_doc_slp_operator_eq_19[] =
R"doc(Equality operator that returns an equality constraint for two
similarity transforms.

The constraint is that the translations are equal, the rotations are
equal, and the log scales are equal. See Rotation3's operator==.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Returns:
    The equality constraint.

)doc";

constexpr char mkd_doc_slp_operator_eq_20[] =
R"doc(Equality operator that returns an equality constraint for two
similarity twists.

The constraint is that the linear parts are equal, the angular parts
are equal, and the log-scale parts are equal.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Returns:
    The equality constraint.

)doc";

constexpr char mkd_doc_slp_operator_eq_21[] =
R"doc(Equality operator that returns an equality constraint for two
similarity twists.

The constraint is that the linear parts are equal, the angular parts
are equal, and the log-scale parts are equal.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Returns:
    The equality constraint.

)doc";

constexpr char mkd_doc_slp_operator_eq_22[] =
R"doc(Equality operator that returns an equality constraint for two twists.

The constraint is that the linear parts are equal and the angular
parts are equal.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Returns:
    The equality constraint.

)doc";

constexpr char mkd_doc_slp_operator_eq_23[] =
R"doc(Equality operator that returns an equality constraint for two twists.

The constraint is that the linear parts are equal and the angular
parts are equal.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Returns:
    The equality constraint.

)doc";

constexpr char mkd_doc_slp_operator_eq_24[] =
R"doc(Equality operator that returns an equality constraint for two unit
vectors.

The constraint is that the angle between the vectors is zero. Unit
vectors in ℝⁿ have n − 1 degrees of freedom, so it's n − 1 equations
instead of the n redundant equations of lhs − rhs = 0. Its only
solution is lhs = rhs.

If both vectors are decision variables, the constraint is built around
rhs's value when it's created, so set initial values first.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Returns:
    The equality constraint.

)doc";

constexpr char mkd_doc_slp_operator_eq_25[] =
R"doc(Equality operator that returns an equality constraint for a unit
vector and a constant direction.

The direction is normalized. See operator==(const UnitVector&, const
UnitVector&).

Args:
    lhs: Left-hand side.
    rhs: Right-hand side. It must have nonzero norm.

Returns:
    The equality constraint.

)doc";

constexpr char mkd_doc_slp_operator_eq_26[] =
R"doc(Equality operator that returns an equality constraint for a constant
direction and a unit vector.

The direction is normalized. See operator==(const UnitVector&, const
UnitVector&).

Args:
    lhs: Left-hand side. It must have nonzero norm.
    rhs: Right-hand side.

Returns:
    The equality constraint.

)doc";

constexpr char mkd_doc_slp_operator_ge[] =
R"doc(Greater-than-or-equal-to comparison operator that returns an
inequality constraint for two Reals.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Template Args:
    LHS: Left-hand side type.
    RHS: Right-hand side type.
    Scalar: Scalar type.

Returns:
    The inequality constraint.

)doc";

constexpr char mkd_doc_slp_operator_ge_2[] =
R"doc(Greater-than-or-equal-to comparison operator that returns an
inequality constraint for two Reals.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Template Args:
    LHS: Left-hand side type.
    RHS: Right-hand side type.
    Scalar: Scalar type.

Returns:
    The inequality constraint.

)doc";

constexpr char mkd_doc_slp_operator_ge_3[] =
R"doc(Greater-than-or-equal-to comparison operator that returns an
inequality constraint for two Reals.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Template Args:
    LHS: Left-hand side type.
    RHS: Right-hand side type.
    Scalar: Scalar type.

Returns:
    The inequality constraint.

)doc";

constexpr char mkd_doc_slp_operator_gt[] =
R"doc(Greater-than comparison operator that returns an inequality constraint
for two Reals.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Template Args:
    LHS: Left-hand side type.
    RHS: Right-hand side type.
    Scalar: Scalar type.

Returns:
    The inequality constraint.

)doc";

constexpr char mkd_doc_slp_operator_le[] =
R"doc(Less-than-or-equal-to comparison operator that returns an inequality
constraint for two Reals.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Template Args:
    LHS: Left-hand side type.
    RHS: Right-hand side type.
    Scalar: Scalar type.

Returns:
    The inequality constraint.

)doc";

constexpr char mkd_doc_slp_operator_lt[] =
R"doc(Less-than comparison operator that returns an inequality constraint
for two Reals.

Args:
    lhs: Left-hand side.
    rhs: Right-hand side.

Template Args:
    LHS: Left-hand side type.
    RHS: Right-hand side type.
    Scalar: Scalar type.

Returns:
    The inequality constraint.

)doc";

constexpr char mkd_doc_slp_operator_mul[] =
R"doc(Real-std::complex multiplication operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Template Args:
    Scalar: Scalar type.

Returns:
    Result of multiplication.

)doc";

constexpr char mkd_doc_slp_operator_mul_2[] =
R"doc(std::complex-Real multiplication operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Template Args:
    Scalar: Scalar type.

Returns:
    Result of multiplication.

)doc";

constexpr char mkd_doc_slp_operator_mul_3[] =
R"doc(Transforms a 2D line.

The result contains the transformed points of the line.

Args:
    lhs: The pose.
    rhs: The line.

Returns:
    The transformed line.

)doc";

constexpr char mkd_doc_slp_operator_mul_4[] =
R"doc(Transforms a 3D line.

The result contains the transformed points of the line.

Args:
    lhs: The pose.
    rhs: The line.

Returns:
    The transformed line.

)doc";

constexpr char mkd_doc_slp_operator_mul_5[] =
R"doc(Matrix multiplication operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Template Args:
    LHS: Operator left-hand side type.
    RHS: Operator right-hand side type.
    Scalar: Scalar type.

Returns:
    Result of multiplication.

Precondition:
    lhs.cols() = rhs.rows().

)doc";

constexpr char mkd_doc_slp_operator_mul_6[] =
R"doc(Matrix multiplication operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Template Args:
    LHS: Operator left-hand side type.
    RHS: Operator right-hand side type.
    Scalar: Scalar type.

Returns:
    Result of multiplication.

Precondition:
    lhs.cols() = rhs.rows().

)doc";

constexpr char mkd_doc_slp_operator_mul_7[] =
R"doc(Transforms a point.

Projective transforms aren't supported.

Args:
    lhs: The transform.
    rhs: The point.

Template Args:
    Scalar: Scalar type.
    Dim: The transform's dimension.
    Mode: The transform's mode.
    Options: The transform's storage options.

Returns:
    The transformed point.

Precondition:
    rhs has as many rows as the transform's dimension.

)doc";

constexpr char mkd_doc_slp_operator_mul_8[] =
R"doc(Matrix-scalar multiplication operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Template Args:
    LHS: Operator left-hand side type.
    RHS: Operator right-hand side type.
    Scalar: Scalar type.

Returns:
    Result of multiplication.

)doc";

constexpr char mkd_doc_slp_operator_mul_9[] =
R"doc(Scalar-matrix multiplication operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Template Args:
    LHS: Operator left-hand side type.
    RHS: Operator right-hand side type.
    Scalar: Scalar type.

Returns:
    Result of multiplication.

)doc";

constexpr char mkd_doc_slp_operator_mul_10[] =
R"doc(Matrix-scalar multiplication operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Template Args:
    LHS: Operator left-hand side type.
    RHS: Operator right-hand side type.
    Scalar: Scalar type.

Returns:
    Result of multiplication.

)doc";

constexpr char mkd_doc_slp_operator_mul_11[] =
R"doc(Scalar-matrix multiplication operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Template Args:
    LHS: Operator left-hand side type.
    RHS: Operator right-hand side type.
    Scalar: Scalar type.

Returns:
    Result of multiplication.

)doc";

constexpr char mkd_doc_slp_operator_mul_12[] =
R"doc(Transforms a 2D point.

The result is Rp + t, where p is the point, and R and t are the pose's
rotation and translation.

Args:
    lhs: The pose.
    rhs: The point.

Returns:
    The transformed point.

Precondition:
    rhs is 2D.

)doc";

constexpr char mkd_doc_slp_operator_mul_13[] =
R"doc(Composes two poses.

lhs * rhs transforms by rhs, then by lhs. If rhs is a pose in lhs's
frame, the result is that pose in lhs's parent frame.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Returns:
    The composed pose.

)doc";

constexpr char mkd_doc_slp_operator_mul_14[] =
R"doc(Transforms a 3D point.

The result is Rp + t, where p is the point, and R and t are the pose's
rotation and translation.

Args:
    lhs: The pose.
    rhs: The point.

Returns:
    The transformed point.

Precondition:
    rhs is 3D.

)doc";

constexpr char mkd_doc_slp_operator_mul_15[] =
R"doc(Composes two poses.

lhs * rhs transforms by rhs, then by lhs. If rhs is a pose in lhs's
frame, the result is that pose in lhs's parent frame.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Returns:
    The composed pose.

)doc";

constexpr char mkd_doc_slp_operator_mul_16[] =
R"doc(Composes two rotations with complex multiplication.

lhs * rhs rotates by rhs, then by lhs, so the angles add.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Returns:
    The composed rotation.

)doc";

constexpr char mkd_doc_slp_operator_mul_17[] =
R"doc(Rotates a 2D vector.

Args:
    lhs: The rotation.
    rhs: The vector.

Returns:
    The rotated vector.

Precondition:
    rhs is 2D.

)doc";

constexpr char mkd_doc_slp_operator_mul_18[] =
R"doc(Rotates a 2D unit vector.

Args:
    lhs: The rotation.
    rhs: The unit vector.

Returns:
    The rotated unit vector.

Precondition:
    rhs is 2D.

)doc";

constexpr char mkd_doc_slp_operator_mul_19[] =
R"doc(Composes two rotations with the Hamilton product.

lhs * rhs rotates by rhs, then by lhs.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Returns:
    The composed rotation.

)doc";

constexpr char mkd_doc_slp_operator_mul_20[] =
R"doc(Rotates a 3D vector.

Args:
    lhs: The rotation.
    rhs: The vector.

Returns:
    The rotated vector.

Precondition:
    rhs is 3D.

)doc";

constexpr char mkd_doc_slp_operator_mul_21[] =
R"doc(Rotates a 3D unit vector.

Args:
    lhs: The rotation.
    rhs: The unit vector.

Returns:
    The rotated unit vector.

Precondition:
    rhs is 3D.

)doc";

constexpr char mkd_doc_slp_operator_mul_22[] =
R"doc(Transforms a 2D point.

The result is sRp + t, where p is the point, and s, R, and t are the
similarity transform's scale, rotation, and translation.

Args:
    lhs: The similarity transform.
    rhs: The point.

Returns:
    The transformed point.

Precondition:
    rhs is 2D.

)doc";

constexpr char mkd_doc_slp_operator_mul_23[] =
R"doc(Composes two similarity transforms.

lhs * rhs transforms by rhs, then by lhs. If rhs is a similarity
transform in lhs's frame, the result is that transform in lhs's parent
frame.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Returns:
    The composed similarity transform.

)doc";

constexpr char mkd_doc_slp_operator_mul_24[] =
R"doc(Transforms a 3D point.

The result is sRp + t, where p is the point, and s, R, and t are the
similarity transform's scale, rotation, and translation.

Args:
    lhs: The similarity transform.
    rhs: The point.

Returns:
    The transformed point.

Precondition:
    rhs is 3D.

)doc";

constexpr char mkd_doc_slp_operator_mul_25[] =
R"doc(Composes two similarity transforms.

lhs * rhs transforms by rhs, then by lhs. If rhs is a similarity
transform in lhs's frame, the result is that transform in lhs's parent
frame.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Returns:
    The composed similarity transform.

)doc";

constexpr char mkd_doc_slp_operator_mul_26[] =
R"doc(Scales a similarity twist.

Args:
    lhs: The similarity twist.
    rhs: The factor.

Returns:
    The scaled similarity twist.

)doc";

constexpr char mkd_doc_slp_operator_mul_27[] =
R"doc(Scales a similarity twist.

Args:
    lhs: The factor.
    rhs: The similarity twist.

Returns:
    The scaled similarity twist.

)doc";

constexpr char mkd_doc_slp_operator_mul_28[] =
R"doc(Scales a similarity twist.

Args:
    lhs: The similarity twist.
    rhs: The factor.

Returns:
    The scaled similarity twist.

)doc";

constexpr char mkd_doc_slp_operator_mul_29[] =
R"doc(Scales a similarity twist.

Args:
    lhs: The factor.
    rhs: The similarity twist.

Returns:
    The scaled similarity twist.

)doc";

constexpr char mkd_doc_slp_operator_mul_30[] =
R"doc(Scales a twist.

Args:
    lhs: The twist.
    rhs: The factor.

Returns:
    The scaled twist.

)doc";

constexpr char mkd_doc_slp_operator_mul_31[] =
R"doc(Scales a twist.

Args:
    lhs: The factor.
    rhs: The twist.

Returns:
    The scaled twist.

)doc";

constexpr char mkd_doc_slp_operator_mul_32[] =
R"doc(Scales a twist.

Args:
    lhs: The twist.
    rhs: The factor.

Returns:
    The scaled twist.

)doc";

constexpr char mkd_doc_slp_operator_mul_33[] =
R"doc(Scales a twist.

Args:
    lhs: The factor.
    rhs: The twist.

Returns:
    The scaled twist.

)doc";

constexpr char mkd_doc_slp_operator_mul_34[] =
R"doc(Multiplication operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Returns:
    The product.

)doc";

constexpr char mkd_doc_slp_operator_mul_35[] =
R"doc(Multiplication operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Returns:
    The product.

)doc";

constexpr char mkd_doc_slp_operator_mul_36[] =
R"doc(Multiplication operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Returns:
    The product.

)doc";

constexpr char mkd_doc_slp_operator_mul_37[] =
R"doc(Multiplication operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Returns:
    The product.

)doc";

constexpr char mkd_doc_slp_operator_sub[] =
R"doc(Real-std::complex subtraction operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Template Args:
    Scalar: Scalar type.

Returns:
    Result of subtraction.

)doc";

constexpr char mkd_doc_slp_operator_sub_2[] =
R"doc(std::complex-Real subtraction operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Template Args:
    Scalar: Scalar type.

Returns:
    Result of subtraction.

)doc";

constexpr char mkd_doc_slp_operator_sub_3[] =
R"doc(Unary minus operator.

Args:
    lhs: Operand for unary minus.

Template Args:
    Mat: Operand type.

Returns:
    Result of unary minus.

)doc";

constexpr char mkd_doc_slp_operator_sub_4[] =
R"doc(Binary subtraction operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Template Args:
    LHS: Operator left-hand side type.
    RHS: Operator right-hand side type.
    Scalar: Scalar type.

Returns:
    Result of subtraction.

Precondition:
    lhs and rhs have the same dimensions.

)doc";

constexpr char mkd_doc_slp_operator_sub_5[] =
R"doc(Binary subtraction operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Template Args:
    LHS: Operator left-hand side type.
    RHS: Operator right-hand side type.
    Scalar: Scalar type.

Returns:
    Result of subtraction.

Precondition:
    lhs and rhs have the same dimensions.

)doc";

constexpr char mkd_doc_slp_operator_sub_6[] =
R"doc(Subtracts two similarity twists.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Returns:
    The difference.

)doc";

constexpr char mkd_doc_slp_operator_sub_7[] =
R"doc(Negates a similarity twist.

Args:
    twist: The similarity twist.

Returns:
    The negated similarity twist.

)doc";

constexpr char mkd_doc_slp_operator_sub_8[] =
R"doc(Subtracts two similarity twists.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Returns:
    The difference.

)doc";

constexpr char mkd_doc_slp_operator_sub_9[] =
R"doc(Negates a similarity twist.

Args:
    twist: The similarity twist.

Returns:
    The negated similarity twist.

)doc";

constexpr char mkd_doc_slp_operator_sub_10[] =
R"doc(Subtracts two twists.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Returns:
    The difference.

)doc";

constexpr char mkd_doc_slp_operator_sub_11[] =
R"doc(Negates a twist.

Args:
    twist: The twist.

Returns:
    The negated twist.

)doc";

constexpr char mkd_doc_slp_operator_sub_12[] =
R"doc(Subtracts two twists.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Returns:
    The difference.

)doc";

constexpr char mkd_doc_slp_operator_sub_13[] =
R"doc(Negates a twist.

Args:
    twist: The twist.

Returns:
    The negated twist.

)doc";

constexpr char mkd_doc_slp_operator_sub_14[] =
R"doc(Unary minus operator.

Args:
    v: The vector.

Returns:
    The negated vector, which is also unit-length.

)doc";

constexpr char mkd_doc_slp_operator_sub_15[] =
R"doc(Subtraction operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Returns:
    The difference.

)doc";

constexpr char mkd_doc_slp_operator_sub_16[] =
R"doc(Subtraction operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Returns:
    The difference.

)doc";

constexpr char mkd_doc_slp_operator_sub_17[] =
R"doc(Subtraction operator.

Args:
    lhs: Operator left-hand side.
    rhs: Operator right-hand side.

Returns:
    The difference.

)doc";

constexpr char mkd_doc_slp_polar[] =
R"doc(polar() for Complexes.

Args:
    magnitude: The magnitude r.
    angle: The angle θ in radians.

Template Args:
    Scalar: Scalar type.

Returns:
    The complex number with the given magnitude and angle.

)doc";

constexpr char mkd_doc_slp_pow[] =
R"doc(pow() for Complexes.

Args:
    base: The base.
    power: The power.

Template Args:
    Base: Base type.
    Z: Complex type.

Returns:
    The base raised to the power.

)doc";

constexpr char mkd_doc_slp_pow_2[] =
R"doc(pow() for Complexes.

Args:
    base: The base.
    power: The power.

Template Args:
    Z: Complex type.
    Power: Power type.

Returns:
    The base raised to the power.

)doc";

constexpr char mkd_doc_slp_pow_3[] =
R"doc(pow() for Complexes.

Args:
    base: The base.
    power: The power.

Template Args:
    Z: Complex type.

Returns:
    The base raised to the power.

)doc";

constexpr char mkd_doc_slp_pow_4[] =
R"doc(pow() for Reals.

Args:
    base: The base.
    power: The power.

Template Args:
    Scalar: Scalar type.

Returns:
    The base raised to the power.

)doc";

constexpr char mkd_doc_slp_pow_5[] =
R"doc(pow() for Reals.

Args:
    base: The base.
    power: The power.

Template Args:
    Scalar: Scalar type.

Returns:
    The base raised to the power.

)doc";

constexpr char mkd_doc_slp_pow_6[] =
R"doc(pow() for Reals.

Args:
    base: The base.
    power: The power.

Template Args:
    Scalar: Scalar type.

Returns:
    The base raised to the power.

)doc";

constexpr char mkd_doc_slp_pseudo_huber_loss[] =
R"doc(Returns the pseudo-Huber loss of a squared residual, 2δ²(√(1 + r²/δ²)
− 1).

The loss is r² for r ≪ δ, and a large residual's pull on the solution,
the loss's derivative with respect to r, approaches 2δ. The loss is
convex in r.

Args:
    r_sq: The squared residual r², such as a vector residual's squared
          norm.
    δ: The scale.

Template Args:
    Scalar: Scalar type.

Returns:
    The loss.

Precondition:
    δ > 0.

)doc";

constexpr char mkd_doc_slp_real[] =
R"doc(real() for Complexes.

Args:
    x: The argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The real part of x.

)doc";

constexpr char mkd_doc_slp_rk4[] =
R"doc(Integrates the dynamics dx/dt = f(x, u) over a timestep with 4th-order
Runge-Kutta.

x can be a scalar, vector, rotation, pose, twist, or tuple of them. f
returns the derivative of x, which is a tuple if x is. The derivatives
are:


  

* Scalar, vector, or twist: the same type


  

* Rotation2: the angular velocity in rad/s


  

* Rotation3: the angular velocity in rad/s in the rotation's own
  frame,
    as a 3x1 vector


  

* Pose2: the velocity in the pose's own frame, as a Twist2


  

* Pose3: the velocity in the pose's own frame, as a Twist3




For a position and velocity in the world frame, use a vector and a
rotation instead of a pose.

Args:
    f: The dynamics f(x, u).
    x: The state at the start of the timestep.
    u: The input, which is held constant over the timestep.
    dt: The timestep in seconds.

Returns:
    The state at the end of the timestep.

)doc";

constexpr char mkd_doc_slp_sign[] =
R"doc(sign() for Reals.

Args:
    x: The argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The sign of x.

)doc";

constexpr char mkd_doc_slp_sin[] =
R"doc(sin() for Complexes.

Args:
    x: The argument.

Template Args:
    Z: Complex type.

Returns:
    The sine of x.

)doc";

constexpr char mkd_doc_slp_sin_2[] =
R"doc(sin() for Reals.

Args:
    x: The argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The sine of x.

)doc";

constexpr char mkd_doc_slp_sinh[] =
R"doc(sinh() for Complexes.

Args:
    x: The argument.

Template Args:
    Z: Complex type.

Returns:
    The hyperbolic sine of x.

)doc";

constexpr char mkd_doc_slp_sinh_2[] =
R"doc(sinh() for Reals.

Args:
    x: The argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The hyperbolic sine of x.

)doc";

constexpr char mkd_doc_slp_solve[] =
R"doc(Solves the matrix equation AX = B for X.

Args:
    A: The left-hand side.
    B: The right-hand side.

Template Args:
    Scalar: Scalar type.
    RHS: Type of B.

Returns:
    The solution X.

)doc";

constexpr char mkd_doc_slp_solve_2[] =
R"doc(Solves the matrix equation AX = B for X.

Args:
    A: The left-hand side.
    B: The right-hand side.

Template Args:
    Scalar: Scalar type.
    RHS: Type of B.

Returns:
    The solution X.

)doc";

constexpr char mkd_doc_slp_sqrt[] =
R"doc(sqrt() for Complexes.

The square root isn't differentiable at zero.

Args:
    x: The argument.

Template Args:
    Z: Complex type.

Returns:
    The square root of x.

)doc";

constexpr char mkd_doc_slp_sqrt_2[] =
R"doc(sqrt() for Reals.

The square root isn't differentiable at zero.

Args:
    x: The argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The square root of x.

)doc";

constexpr char mkd_doc_slp_tan[] =
R"doc(tan() for Complexes.

Args:
    x: The argument.

Template Args:
    Z: Complex type.

Returns:
    The tangent of x.

)doc";

constexpr char mkd_doc_slp_tan_2[] =
R"doc(tan() for Reals.

Args:
    x: The argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The tangent of x.

)doc";

constexpr char mkd_doc_slp_tanh[] =
R"doc(tanh() for Complexes.

Args:
    x: The argument.

Template Args:
    Z: Complex type.

Returns:
    The hyperbolic tangent of x.

)doc";

constexpr char mkd_doc_slp_tanh_2[] =
R"doc(tanh() for Reals.

Args:
    x: The argument.

Template Args:
    Scalar: Scalar type.

Returns:
    The hyperbolic tangent of x.

)doc";

#if defined(__GNUG__)
#pragma GCC diagnostic pop
#endif

