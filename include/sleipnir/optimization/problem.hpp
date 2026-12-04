// Copyright (c) Sleipnir contributors

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <iterator>
#include <limits>  // IWYU pragma: keep
#include <memory>
#include <optional>
#include <ranges>
#include <utility>

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <gch/small_vector.hpp>

#include "sleipnir/autodiff/complex.hpp"
#include "sleipnir/autodiff/expression.hpp"
#include "sleipnir/autodiff/expression_type.hpp"
#include "sleipnir/autodiff/gradient.hpp"
#include "sleipnir/autodiff/hessian.hpp"
#include "sleipnir/autodiff/jacobian.hpp"
#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/autodiff/pose2.hpp"
#include "sleipnir/autodiff/pose3.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/autodiff/rotation2.hpp"
#include "sleipnir/autodiff/rotation3.hpp"
#include "sleipnir/autodiff/similarity2.hpp"
#include "sleipnir/autodiff/similarity3.hpp"
#include "sleipnir/autodiff/unit_vector.hpp"
#include "sleipnir/optimization/lint.hpp"
#include "sleipnir/optimization/solver/control_flow.hpp"
#include "sleipnir/optimization/solver/exit_status.hpp"
#include "sleipnir/optimization/solver/ipm.hpp"
#include "sleipnir/optimization/solver/ipm_matrix_callbacks.hpp"
#include "sleipnir/optimization/solver/iteration_info.hpp"
#include "sleipnir/optimization/solver/newton.hpp"
#include "sleipnir/optimization/solver/newton_matrix_callbacks.hpp"
#include "sleipnir/optimization/solver/options.hpp"
#include "sleipnir/optimization/solver/sqp.hpp"
#include "sleipnir/optimization/solver/sqp_matrix_callbacks.hpp"
#include "sleipnir/optimization/solver/util/bounds.hpp"
#include "sleipnir/optimization/solver/util/problem_scaling.hpp"
#include "sleipnir/optimization/solver/util/product_manifold.hpp"
#include "sleipnir/optimization/solver/util/so2_manifold.hpp"
#include "sleipnir/optimization/solver/util/so3_manifold.hpp"
#include "sleipnir/optimization/solver/util/sphere_manifold.hpp"
#include "sleipnir/optimization/solver/util/time_trace.hpp"
#include "sleipnir/util/assert.hpp"
#include "sleipnir/util/empty.hpp"
#include "sleipnir/util/print.hpp"
#include "sleipnir/util/print_diagnostics.hpp"
#include "sleipnir/util/spy.hpp"
#include "sleipnir/util/symbol_exports.hpp"
#include "sleipnir/util/time_tracer.hpp"

namespace slp {

/// This class allows the user to pose a constrained nonlinear optimization
/// problem in natural mathematical notation and solve it.
///
/// This class supports problems of the form:
///
/// ```
///       minₓ f(x)
/// subject to cₑ(x) = 0
///            cᵢ(x) ≥ 0
/// ```
///
/// where f(x) is the scalar cost function, x is the vector of decision
/// variables (variables the solver can tweak to minimize the cost function),
/// cᵢ(x) are the inequality constraints, and cₑ(x) are the equality
/// constraints. Constraints are equations or inequalities of the decision
/// variables that constrain what values the solver is allowed to use when
/// searching for an optimal solution.
///
/// The nice thing about this class is users don't have to put their system in
/// the form shown above manually; they can write it in natural mathematical
/// form and it'll be converted for them.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class Problem {
 public:
  /// Constructs the optimization problem.
  Problem() noexcept = default;

  /// Creates a decision variable in the optimization problem.
  ///
  /// Decision variables have an initial value of zero.
  ///
  /// @return A decision variable in the optimization problem.
  [[nodiscard]]
  Real<Scalar> real_decision_variable() {
    m_manifold.append_euclidean(1);
    m_decision_variables.emplace_back();
    return m_decision_variables.back();
  }

  /// Creates a column vector of decision variables in the optimization
  /// problem.
  ///
  /// Decision variables have an initial value of zero.
  ///
  /// @param rows Number of vector rows.
  /// @return A column vector of decision variables in the optimization
  ///     problem.
  [[nodiscard]]
  RealVector<Scalar> real_decision_variable(int rows) {
    return real_decision_variable(rows, 1);
  }

  /// Creates a matrix of decision variables in the optimization problem.
  ///
  /// Decision variables have an initial value of zero.
  ///
  /// @param rows Number of matrix rows.
  /// @param cols Number of matrix columns.
  /// @return A matrix of decision variables in the optimization problem.
  [[nodiscard]]
  RealMatrix<Scalar> real_decision_variable(int rows, int cols) {
    m_manifold.append_euclidean(rows * cols);
    return create_decision_variables(rows, cols);
  }

  /// Creates a parameter in the optimization problem.
  ///
  /// A parameter is a constant whose value can be changed between solves with
  /// set_value(). Unlike constants, parameters aren't folded into expressions.
  ///
  /// Parameters have an initial value of zero.
  ///
  /// @return A parameter in the optimization problem.
  [[nodiscard]]
  Real<Scalar> real_parameter() {
    return Real{
        detail::make_expression_ptr<detail::ParameterExpression<Scalar>>()};
  }

  /// Creates a column vector of parameters in the optimization problem.
  ///
  /// A parameter is a constant whose value can be changed between solves with
  /// set_value(). Unlike constants, parameters aren't folded into expressions.
  ///
  /// Parameters have an initial value of zero.
  ///
  /// @param rows Number of vector rows.
  /// @return A column vector of parameters in the optimization problem.
  [[nodiscard]]
  RealVector<Scalar> real_parameter(int rows) {
    return real_parameter(rows, 1);
  }

  /// Creates a matrix of parameters in the optimization problem.
  ///
  /// A parameter is a constant whose value can be changed between solves with
  /// set_value(). Unlike constants, parameters aren't folded into expressions.
  ///
  /// Parameters have an initial value of zero.
  ///
  /// @param rows Number of matrix rows.
  /// @param cols Number of matrix columns.
  /// @return A matrix of parameters in the optimization problem.
  [[nodiscard]]
  RealMatrix<Scalar> real_parameter(int rows, int cols) {
    RealMatrix<Scalar> params{detail::empty, rows, cols};

    for (auto& param : params) {
      param = real_parameter();
    }

    return params;
  }

  /// Creates a complex decision variable in the optimization problem.
  ///
  /// The real and imaginary parts are two real decision variables. Complex
  /// decision variables have an initial value of zero.
  ///
  /// @return A complex decision variable in the optimization problem.
  [[nodiscard]]
  auto complex_decision_variable()
    requires std::floating_point<Scalar>
  {
    return Complex{real_decision_variable(), real_decision_variable()};
  }

  /// Creates a column vector of complex decision variables in the
  /// optimization problem.
  ///
  /// The real and imaginary parts of each entry are two real decision
  /// variables. Complex decision variables have an initial value of zero.
  ///
  /// @param rows Number of vector rows.
  /// @return A column vector of complex decision variables in the optimization
  ///     problem.
  [[nodiscard]]
  auto complex_decision_variable(int rows)
    requires std::floating_point<Scalar>
  {
    return ComplexVector<Scalar>{complex_decision_variable(rows, 1)};
  }

  /// Creates a matrix of complex decision variables in the optimization
  /// problem.
  ///
  /// The real and imaginary parts of each entry are two real decision
  /// variables. Complex decision variables have an initial value of zero.
  ///
  /// @param rows Number of matrix rows.
  /// @param cols Number of matrix columns.
  /// @return A matrix of complex decision variables in the optimization
  ///     problem.
  [[nodiscard]]
  auto complex_decision_variable(int rows, int cols)
    requires std::floating_point<Scalar>
  {
    m_decision_variables.reserve(m_decision_variables.size() + 2 * rows * cols);

    ComplexMatrix<Scalar> vars{detail::empty, rows, cols};

    for (auto& var : vars) {
      var = complex_decision_variable();
    }

    return vars;
  }

  /// Creates a complex parameter in the optimization problem.
  ///
  /// A parameter is a constant whose value can be changed between solves with
  /// set_value(). Unlike constants, parameters aren't folded into expressions.
  ///
  /// Complex parameters have an initial value of zero.
  ///
  /// @return A complex parameter in the optimization problem.
  [[nodiscard]]
  auto complex_parameter()
    requires std::floating_point<Scalar>
  {
    return Complex{real_parameter(), real_parameter()};
  }

  /// Creates a column vector of complex parameters in the optimization
  /// problem.
  ///
  /// A parameter is a constant whose value can be changed between solves with
  /// set_value(). Unlike constants, parameters aren't folded into expressions.
  ///
  /// Complex parameters have an initial value of zero.
  ///
  /// @param rows Number of vector rows.
  /// @return A column vector of complex parameters in the optimization problem.
  [[nodiscard]]
  auto complex_parameter(int rows)
    requires std::floating_point<Scalar>
  {
    return ComplexVector<Scalar>{complex_parameter(rows, 1)};
  }

  /// Creates a matrix of complex parameters in the optimization problem.
  ///
  /// A parameter is a constant whose value can be changed between solves with
  /// set_value(). Unlike constants, parameters aren't folded into expressions.
  ///
  /// Complex parameters have an initial value of zero.
  ///
  /// @param rows Number of matrix rows.
  /// @param cols Number of matrix columns.
  /// @return A matrix of complex parameters in the optimization problem.
  [[nodiscard]]
  auto complex_parameter(int rows, int cols)
    requires std::floating_point<Scalar>
  {
    ComplexMatrix<Scalar> params{detail::empty, rows, cols};

    for (auto& param : params) {
      param = complex_parameter();
    }

    return params;
  }

  /// Creates a unit vector of decision variables in the optimization problem.
  ///
  /// The solver keeps the vector on the unit sphere by stepping along the
  /// sphere instead of through ℝⁿ, so no equality constraint is needed.
  ///
  /// The vector has an initial value of e₁ = [1, 0, …, 0]ᵀ. Values set
  /// elsewhere are normalized when the solve starts.
  ///
  /// @param rows The vector's dimension.
  /// @pre rows ≥ 2.
  /// @return A unit vector of decision variables in the optimization problem.
  [[nodiscard]]
  UnitVector<Scalar> unit_vector_decision_variable(int rows) {
    slp_assert(rows >= 2);

    m_manifold.append(sphere_manifold<Scalar>, rows);
    RealVector<Scalar> x = create_decision_variables(rows, 1);
    x[0].set_value(Scalar(1));

    // The vector is the second-order Taylor expansion of the retraction
    //
    //   Rₓ(p) = (x + Bp)/‖x + Bp‖
    //
    // in tangent variables p (see tangent_variables()), where B is the tangent
    // basis at x (see set_decision_variables()). ‖x‖ = 1, Bᵀx = 0, and
    // BᵀB = I, so ‖x + Bp‖ = √(1 + ‖p‖²), and
    //
    //   1/√(1 + ‖p‖²) = 1 − ‖p‖²/2 + O(‖p‖⁴)
    //   Rₓ(p) = x + Bp − x‖p‖²/2 + O(‖p‖³)
    RealVector<Scalar> p = tangent_variables(rows - 1);
    RealMatrix<Scalar> B = real_parameter(rows, rows - 1);
    m_tangent_bases.emplace_back(
        static_cast<int>(m_decision_variables.size()) - rows, B);

    Real<Scalar> p_norm_sq = (p.T() * p)[0];
    UnitVector<Scalar> unit_vector{
        RealVector<Scalar>{x + B * p - x * (p_norm_sq / Scalar(2))}};
    unit_vector.m_base.emplace(std::move(x));
    return unit_vector;
  }

  /// Creates a unit vector of parameters in the optimization problem.
  ///
  /// A parameter is a constant whose value can be changed between solves with
  /// set_value(). Unlike constants, parameters aren't folded into expressions.
  ///
  /// The vector has an initial value of e₁ = [1, 0, …, 0]ᵀ, and set_value()
  /// normalizes its argument.
  ///
  /// @param rows The vector's dimension.
  /// @pre rows ≥ 2.
  /// @return A unit vector of parameters in the optimization problem.
  [[nodiscard]]
  UnitVector<Scalar> unit_vector_parameter(int rows) {
    slp_assert(rows >= 2);

    RealVector<Scalar> params = real_parameter(rows);
    params[0].set_value(Scalar(1));
    return UnitVector{std::move(params)};
  }

  /// Creates a 2D rotation decision variable in the optimization problem.
  ///
  /// The solver keeps the rotation's complex number unit-length by stepping
  /// along SO(2) instead of through ℝ², so no equality constraint is needed.
  ///
  /// The rotation has an initial value of zero radians. Values set elsewhere
  /// are normalized when the solve starts.
  ///
  /// @return A 2D rotation of decision variables in the optimization problem.
  [[nodiscard]]
  Rotation2<Scalar> rotation2_decision_variable() {
    m_manifold.append(so2_manifold<Scalar>);
    RealMatrix<Scalar> z = create_decision_variables(2, 1);
    z[0].set_value(Scalar(1));

    // The rotation is the second-order Taylor expansion of the retraction
    //
    //   R_z(p) = z exp(ip)
    //
    // in a tangent variable p (see tangent_variables()), where
    //
    //   exp(ip) = cos p + i sin p = 1 − p²/2 + ip + O(p³)
    Real<Scalar> p = tangent_variables(1)[0];
    Rotation2<Scalar> exp_ip{Scalar(1) - p * p / Scalar(2), p};
    Rotation2<Scalar> rotation = Rotation2<Scalar>{z[0], z[1]} * exp_ip;
    rotation.m_base.emplace(z[0], z[1]);
    return rotation;
  }

  /// Creates a 2D rotation parameter in the optimization problem.
  ///
  /// A parameter is a constant whose value can be changed between solves with
  /// set_value(). Unlike constants, parameters aren't folded into expressions.
  ///
  /// The rotation's complex number is two parameters. The rotation has an
  /// initial value of zero radians.
  ///
  /// @return A 2D rotation of parameters in the optimization problem.
  [[nodiscard]]
  Rotation2<Scalar> rotation2_parameter() {
    RealMatrix<Scalar> z = real_parameter(2);
    z[0].set_value(Scalar(1));
    return Rotation2{z[0], z[1]};
  }

  /// Creates a 3D rotation decision variable in the optimization problem.
  ///
  /// The solver keeps the quaternion unit-length by stepping along SO(3)
  /// instead of through ℝ⁴, so no equality constraint is needed.
  ///
  /// The rotation has an initial value of the identity. Values set elsewhere
  /// are normalized when the solve starts.
  ///
  /// @return A 3D rotation of decision variables in the optimization problem.
  [[nodiscard]]
  Rotation3<Scalar> rotation3_decision_variable() {
    m_manifold.append(so3_manifold<Scalar>);
    RealMatrix<Scalar> q = create_decision_variables(4, 1);
    q[0].set_value(Scalar(1));

    // The rotation is the second-order Taylor expansion of the retraction
    //
    //   R_q(p) = q exp(p/2)
    //
    // in tangent variables p (see tangent_variables()), where
    //
    //   exp(p/2) = (cos(‖p‖/2), sin(‖p‖/2) p/‖p‖)
    //            = (1 − ‖p‖²/8, p/2) + O(‖p‖³)
    //
    // in (w, x, y, z) order.
    RealVector<Scalar> p = tangent_variables(3);
    Real<Scalar> p_norm_sq = (p.T() * p)[0];
    Rotation3<Scalar> exp_half_p{Scalar(1) - p_norm_sq / Scalar(8),
                                 p[0] / Scalar(2), p[1] / Scalar(2),
                                 p[2] / Scalar(2)};
    Rotation3<Scalar> rotation =
        Rotation3<Scalar>{q[0], q[1], q[2], q[3]} * exp_half_p;
    rotation.m_base.emplace(q[0], q[1], q[2], q[3]);
    return rotation;
  }

  /// Creates a 3D rotation parameter in the optimization problem.
  ///
  /// A parameter is a constant whose value can be changed between solves with
  /// set_value(). Unlike constants, parameters aren't folded into expressions.
  ///
  /// The rotation's quaternion is four parameters. The rotation has an initial
  /// value of the identity, and set_value() normalizes its argument.
  ///
  /// @return A 3D rotation of parameters in the optimization problem.
  [[nodiscard]]
  Rotation3<Scalar> rotation3_parameter() {
    RealMatrix<Scalar> q = real_parameter(4);
    q[0].set_value(Scalar(1));
    return Rotation3{q[0], q[1], q[2], q[3]};
  }

  /// Creates a 2D pose decision variable in the optimization problem.
  ///
  /// The translation is two ordinary decision variables, and the rotation is a
  /// 2D rotation decision variable (see rotation2_decision_variable()).
  ///
  /// The pose has an initial value of the identity.
  ///
  /// @return A 2D pose of decision variables in the optimization problem.
  [[nodiscard]]
  Pose2<Scalar> pose2_decision_variable() {
    // Create components separately because MSVC has incorrect evaluation order:
    // https://developercommunity.visualstudio.com/t/Incorrect-evaluation-order-of-initialize/10993665
    auto translation = real_decision_variable(2);
    auto rotation = rotation2_decision_variable();
    return Pose2{std::move(translation), std::move(rotation)};
  }

  /// Creates a 2D pose parameter in the optimization problem.
  ///
  /// A parameter is a constant whose value can be changed between solves with
  /// set_value(). Unlike constants, parameters aren't folded into expressions.
  ///
  /// The pose's translation is two parameters, and its rotation is a
  /// 2D rotation parameter (see rotation2_parameter()). Set their values
  /// through translation() and rotation().
  ///
  /// The pose has an initial value of the identity.
  ///
  /// @return A 2D pose of parameters in the optimization problem.
  [[nodiscard]]
  Pose2<Scalar> pose2_parameter() {
    // Create components separately because MSVC has incorrect evaluation order:
    // https://developercommunity.visualstudio.com/t/Incorrect-evaluation-order-of-initialize/10993665
    auto translation = real_parameter(2);
    auto rotation = rotation2_parameter();
    return Pose2{std::move(translation), std::move(rotation)};
  }

  /// Creates a 3D pose decision variable in the optimization problem.
  ///
  /// The translation is three ordinary decision variables, and the rotation is
  /// a 3D rotation decision variable (see rotation3_decision_variable()).
  ///
  /// The pose has an initial value of the identity.
  ///
  /// @return A 3D pose of decision variables in the optimization problem.
  [[nodiscard]]
  Pose3<Scalar> pose3_decision_variable() {
    // Create components separately because MSVC has incorrect evaluation order:
    // https://developercommunity.visualstudio.com/t/Incorrect-evaluation-order-of-initialize/10993665
    auto translation = real_decision_variable(3);
    auto rotation = rotation3_decision_variable();
    return Pose3{std::move(translation), std::move(rotation)};
  }

  /// Creates a 3D pose parameter in the optimization problem.
  ///
  /// A parameter is a constant whose value can be changed between solves with
  /// set_value(). Unlike constants, parameters aren't folded into expressions.
  ///
  /// The pose's translation is three parameters, and its rotation is a
  /// 3D rotation parameter (see rotation3_parameter()). Set their values
  /// through translation() and rotation().
  ///
  /// The pose has an initial value of the identity.
  ///
  /// @return A 3D pose of parameters in the optimization problem.
  [[nodiscard]]
  Pose3<Scalar> pose3_parameter() {
    // Create components separately because MSVC has incorrect evaluation order:
    // https://developercommunity.visualstudio.com/t/Incorrect-evaluation-order-of-initialize/10993665
    auto translation = real_parameter(3);
    auto rotation = rotation3_parameter();
    return Pose3{std::move(translation), std::move(rotation)};
  }

  /// Creates a 2D similarity transform decision variable in the optimization
  /// problem.
  ///
  /// The translation is two ordinary decision variables, the rotation is a 2D
  /// rotation decision variable (see rotation2_decision_variable()), and the
  /// log scale is an ordinary decision variable.
  ///
  /// The similarity transform has an initial value of the identity.
  ///
  /// @return A 2D similarity transform of decision variables in the
  ///     optimization problem.
  [[nodiscard]]
  Similarity2<Scalar> similarity2_decision_variable() {
    // Create components separately because MSVC has incorrect evaluation order:
    // https://developercommunity.visualstudio.com/t/Incorrect-evaluation-order-of-initialize/10993665
    auto translation = real_decision_variable(2);
    auto rotation = rotation2_decision_variable();
    auto log_scale = real_decision_variable();
    return Similarity2{std::move(translation), std::move(rotation),
                       std::move(log_scale)};
  }

  /// Creates a 2D similarity transform parameter in the optimization problem.
  ///
  /// A parameter is a constant whose value can be changed between solves with
  /// set_value(). Unlike constants, parameters aren't folded into expressions.
  ///
  /// The similarity transform's translation is two parameters, its rotation is
  /// a 2D rotation parameter (see rotation2_parameter()), and its log scale
  /// is a parameter. Set their values through translation(), rotation(), and
  /// log_scale().
  ///
  /// The similarity transform has an initial value of the identity.
  ///
  /// @return A 2D similarity transform of parameters in the optimization
  ///     problem.
  [[nodiscard]]
  Similarity2<Scalar> similarity2_parameter() {
    // Create components separately because MSVC has incorrect evaluation order:
    // https://developercommunity.visualstudio.com/t/Incorrect-evaluation-order-of-initialize/10993665
    auto translation = real_parameter(2);
    auto rotation = rotation2_parameter();
    auto log_scale = real_parameter();
    return Similarity2{std::move(translation), std::move(rotation),
                       std::move(log_scale)};
  }

  /// Creates a 3D similarity transform decision variable in the optimization
  /// problem.
  ///
  /// The translation is three ordinary decision variables, the rotation is a 3D
  /// rotation decision variable (see rotation3_decision_variable()), and the
  /// log scale is an ordinary decision variable.
  ///
  /// The similarity transform has an initial value of the identity.
  ///
  /// @return A 3D similarity transform of decision variables in the
  ///     optimization problem.
  [[nodiscard]]
  Similarity3<Scalar> similarity3_decision_variable() {
    // Create components separately because MSVC has incorrect evaluation order:
    // https://developercommunity.visualstudio.com/t/Incorrect-evaluation-order-of-initialize/10993665
    auto translation = real_decision_variable(3);
    auto rotation = rotation3_decision_variable();
    auto log_scale = real_decision_variable();
    return Similarity3{std::move(translation), std::move(rotation),
                       std::move(log_scale)};
  }

  /// Creates a 3D similarity transform parameter in the optimization problem.
  ///
  /// A parameter is a constant whose value can be changed between solves with
  /// set_value(). Unlike constants, parameters aren't folded into expressions.
  ///
  /// The similarity transform's translation is three parameters, its rotation
  /// is a 3D rotation parameter (see rotation3_parameter()), and its log scale
  /// is a parameter. Set their values through translation(), rotation(), and
  /// log_scale().
  ///
  /// The similarity transform has an initial value of the identity.
  ///
  /// @return A 3D similarity transform of parameters in the optimization
  ///     problem.
  [[nodiscard]]
  Similarity3<Scalar> similarity3_parameter() {
    // Create components separately because MSVC has incorrect evaluation order:
    // https://developercommunity.visualstudio.com/t/Incorrect-evaluation-order-of-initialize/10993665
    auto translation = real_parameter(3);
    auto rotation = rotation3_parameter();
    auto log_scale = real_parameter();
    return Similarity3{std::move(translation), std::move(rotation),
                       std::move(log_scale)};
  }

  /// Tells the solver to minimize the output of the given cost function.
  ///
  /// Note that this is optional. If only constraints are specified, the solver
  /// will find the closest solution to the initial conditions that's in the
  /// feasible set.
  ///
  /// @param cost The cost function to minimize. A Matrix<Real<Scalar>, 1, 1>
  ///     will implicitly convert to a Real.
  void minimize(const Real<Scalar>& cost) { m_f = cost; }

  /// Tells the solver to minimize the output of the given cost function.
  ///
  /// Note that this is optional. If only constraints are specified, the solver
  /// will find the closest solution to the initial conditions that's in the
  /// feasible set.
  ///
  /// @param cost The cost function to minimize. A Matrix<Real<Scalar>, 1, 1>
  ///     will implicitly convert to a Real.
  void minimize(Real<Scalar>&& cost) { m_f = std::move(cost); }

  /// Tells the solver to maximize the output of the given objective function.
  ///
  /// Note that this is optional. If only constraints are specified, the solver
  /// will find the closest solution to the initial conditions that's in the
  /// feasible set.
  ///
  /// @param objective The objective function to maximize. A
  ///     Matrix<Real<Scalar>, 1, 1> will implicitly convert to a Real.
  void maximize(const Real<Scalar>& objective) {
    // Maximizing a cost function is the same as minimizing its negative
    m_f = -objective;
  }

  /// Tells the solver to maximize the output of the given objective function.
  ///
  /// Note that this is optional. If only constraints are specified, the solver
  /// will find the closest solution to the initial conditions that's in the
  /// feasible set.
  ///
  /// @param objective The objective function to maximize. A
  ///     Matrix<Real<Scalar>, 1, 1> will implicitly convert to a Real.
  void maximize(Real<Scalar>&& objective) {
    // Maximizing a cost function is the same as minimizing its negative
    m_f = -std::move(objective);
  }

  /// Tells the solver to solve the problem while satisfying the given equality
  /// constraint.
  ///
  /// @param constraint The constraint to satisfy.
  void subject_to(const EqualityConstraints<Scalar>& constraint) {
    m_equality_constraints.reserve(m_equality_constraints.size() +
                                   constraint.constraints.size());
    std::ranges::copy(constraint.constraints,
                      std::back_inserter(m_equality_constraints));
  }

  /// Tells the solver to solve the problem while satisfying the given equality
  /// constraint.
  ///
  /// @param constraint The constraint to satisfy.
  void subject_to(EqualityConstraints<Scalar>&& constraint) {
    m_equality_constraints.reserve(m_equality_constraints.size() +
                                   constraint.constraints.size());
    std::ranges::copy(constraint.constraints,
                      std::back_inserter(m_equality_constraints));
  }

  /// Tells the solver to solve the problem while satisfying the given
  /// inequality constraint.
  ///
  /// @param constraint The constraint to satisfy.
  void subject_to(const InequalityConstraints<Scalar>& constraint) {
    m_inequality_constraints.reserve(m_inequality_constraints.size() +
                                     constraint.constraints.size());
    std::ranges::copy(constraint.constraints,
                      std::back_inserter(m_inequality_constraints));
  }

  /// Tells the solver to solve the problem while satisfying the given
  /// inequality constraint.
  ///
  /// @param constraint The constraint to satisfy.
  void subject_to(InequalityConstraints<Scalar>&& constraint) {
    m_inequality_constraints.reserve(m_inequality_constraints.size() +
                                     constraint.constraints.size());
    std::ranges::copy(constraint.constraints,
                      std::back_inserter(m_inequality_constraints));
  }

  /// Returns the cost function's type.
  ///
  /// @return The cost function's type.
  ExpressionType cost_function_type() const {
    if (m_f) {
      return m_f.value().type();
    } else {
      return ExpressionType::NONE;
    }
  }

  /// Returns the type of the highest order equality constraint.
  ///
  /// @return The type of the highest order equality constraint.
  ExpressionType equality_constraint_type() const {
    if (!m_equality_constraints.empty()) {
      return std::ranges::max(m_equality_constraints, {}, &Real<Scalar>::type)
          .type();
    } else {
      return ExpressionType::NONE;
    }
  }

  /// Returns the type of the highest order inequality constraint.
  ///
  /// @return The type of the highest order inequality constraint.
  ExpressionType inequality_constraint_type() const {
    if (!m_inequality_constraints.empty()) {
      return std::ranges::max(m_inequality_constraints, {}, &Real<Scalar>::type)
          .type();
    } else {
      return ExpressionType::NONE;
    }
  }

  /// Checks the problem's formulation for issues and suggests improvements.
  ///
  /// Linting analyzes the cost function and constraints without changing or
  /// solving the problem. It reports:
  ///
  /// <ul>
  ///   <li>Decision variables that don't appear in the cost function or any
  ///     constraint.</li>
  ///   <li>Constraints that don't depend on any decision variables.</li>
  ///   <li>Equality constraints that keep decision variables on a sphere,
  ///     which a unit vector or rotation decision variable does without a
  ///     constraint.</li>
  ///   <li>Linear constraints on the same linear combination of decision
  ///     variables that are redundant, conflict, or form an equality
  ///     constraint.</li>
  ///   <li>Functions of decision variables that aren't differentiable
  ///     everywhere, in forms with a differentiable replacement: abs(a) ≤ b,
  ///     max(a, b) ≤ c, min(a, b) ≥ c, a norm compared to a constant, and a
  ///     cost function that's a norm.</li>
  ///   <li>Coefficients of the cost function or linear constraints that span
  ///     so many orders of magnitude that the solver loses precision, when
  ///     rescaling decision variables or constraints fixes it.</li>
  /// </ul>
  ///
  /// Values in the findings, such as constraint values and bounds, use the
  /// decision variables' and parameters' current values.
  ///
  /// @return The findings, which are empty if there's nothing to improve.
  [[nodiscard]]
  gch::small_vector<LintFinding> lint() const {
    return detail::lint<Scalar>(
        m_decision_variables, m_manifold.nonlinear_segments(), m_f,
        m_equality_constraints, m_inequality_constraints);
  }

  /// Solves the optimization problem. The solution will be stored in the
  /// original variables used to construct the problem.
  ///
  /// @param options Solver options.
  /// @param spy Enables writing sparsity patterns of H, Aₑ, and Aᵢ to files
  ///     named H.spy, A_e.spy, and A_i.spy respectively during solve. Use
  ///     tools/spy.py to plot them.
  /// @return The solver status.
  ExitStatus solve(const Options<Scalar>& options = Options<Scalar>{},
                   bool spy = false) {
    if (options.diagnostics) {
      print_exit_conditions(options);
      print_problem_analysis();
    }

    // Create the initial value column vector
    DenseVector x{m_decision_variables.size()};
    for (size_t i = 0; i < m_decision_variables.size(); ++i) {
      x[i] = m_decision_variables[i].value();
    }

    // Move the initial guess onto the manifold
    m_manifold.project(x);

    // If the problem is empty or constant, there's nothing to do
    if (cost_function_type() <= ExpressionType::PARAMETER &&
        equality_constraint_type() <= ExpressionType::PARAMETER &&
        inequality_constraint_type() <= ExpressionType::PARAMETER) {
      if (options.diagnostics) {
        slp::println("\nInvoking no-op solver\n");
      }

      RealVector<Scalar>{m_decision_variables}.set_value(x);
      return ExitStatus::SUCCESS;
    }

    // Solve the optimization problem
    ExitStatus status;
    if (m_equality_constraints.empty() && m_inequality_constraints.empty()) {
      if (options.diagnostics) {
        slp::println("\nInvoking Newton solver\n");
      }

      status = solve_newton(options, spy, x);
    } else if (m_inequality_constraints.empty()) {
      if (options.diagnostics) {
        slp::println("\nInvoking SQP solver\n");
      }

      status = solve_sqp(options, spy, x);
    } else {
      if (options.diagnostics) {
        slp::println("\nInvoking IPM solver\n");
      }

      status = solve_ipm(options, spy, x);
    }

    if (options.diagnostics) {
      slp::println("\nExit: {}", status);
    }

    // Assign the solution to the original Real instances
    RealVector<Scalar>{m_decision_variables}.set_value(x);

    return status;
  }

  /// Adds a callback to be called at the beginning of each solver iteration.
  ///
  /// The callback for this overload should return void.
  ///
  /// @param callback The callback.
  template <typename F>
    requires requires(F callback, const IterationInfo<Scalar>& info) {
      { callback(info) } -> std::same_as<void>;
    }
  void add_callback(F&& callback) {
    m_iteration_callbacks.emplace_back(
        [=, callback =
                std::forward<F>(callback)](const IterationInfo<Scalar>& info) {
          callback(info);
          return ControlFlow::CONTINUE;
        });
  }

  /// Adds a callback to be called at the beginning of each solver iteration.
  ///
  /// The callback for this overload should return ControlFlow.
  ///
  /// @param callback The callback. Returning ControlFlow::BREAK from the
  ///     callback stops solving and returns the solution so far.
  template <typename F>
    requires requires(F callback, const IterationInfo<Scalar>& info) {
      { callback(info) } -> std::same_as<ControlFlow>;
    }
  void add_callback(F&& callback) {
    m_iteration_callbacks.emplace_back(std::forward<F>(callback));
  }

  /// Clears the registered callbacks.
  void clear_callbacks() { m_iteration_callbacks.clear(); }

  /// Adds a callback to be called at the beginning of each solver iteration.
  ///
  /// Language bindings should call this in the Problem constructor to register
  /// callbacks that shouldn't be removed by clear_callbacks(). Persistent
  /// callbacks run after non-persistent callbacks.
  ///
  /// @param callback The callback. Returning ControlFlow::BREAK from the
  ///     callback stops solving and returns the solution so far.
  template <typename F>
    requires requires(F callback, const IterationInfo<Scalar>& info) {
      { callback(info) } -> std::same_as<ControlFlow>;
    }
  void add_persistent_callback(F&& callback) {
    m_persistent_iteration_callbacks.emplace_back(std::forward<F>(callback));
  }

 private:
  using DenseVector = Eigen::VectorX<Scalar>;

  // The list of decision variables, which are the root of the problem's
  // expression tree
  gch::small_vector<Real<Scalar>> m_decision_variables;

  // The manifold the decision variables lie on
  ProductManifold<Scalar> m_manifold;

  // The cost function: f(x)
  std::optional<Real<Scalar>> m_f;

  // The list of equality constraints: cₑ(x) = 0
  gch::small_vector<Real<Scalar>> m_equality_constraints;

  // The list of inequality constraints: cᵢ(x) ≥ 0
  gch::small_vector<Real<Scalar>> m_inequality_constraints;

  // The iteration callbacks
  gch::small_vector<
      std::function<ControlFlow(const IterationInfo<Scalar>& info)>>
      m_iteration_callbacks;
  gch::small_vector<
      std::function<ControlFlow(const IterationInfo<Scalar>& info)>>
      m_persistent_iteration_callbacks;

  // The tangent variables of the nonlinear segments, in order. Autodiff
  // differentiates with respect to them, and they stay zero.
  gch::small_vector<Real<Scalar>> m_tangent_variables;

  // Each unit vector decision variable's index in the decision variables and
  // its tangent basis
  gch::small_vector<std::pair<int, RealMatrix<Scalar>>> m_tangent_bases;

  // Returns a nonlinear segment's tangent variables p.
  //
  // The segment's value is the second-order Taylor expansion of the retraction
  // Rₓ(p) about p = 0, where x is the segment's decision variables. The solvers
  // use the first and second derivatives of the cost and constraints with
  // respect to p at p = 0. By the chain rule, these depend only on the first
  // and second derivatives of Rₓ(p) at p = 0. The expansion has the same first
  // and second derivatives there.
  RealVector<Scalar> tangent_variables(int rows) {
    RealVector<Scalar> p(rows);
    for (int i = 0; i < rows; ++i) {
      m_tangent_variables.push_back(p[i]);
    }
    return p;
  }

  // Sets the decision variables to x and each unit vector's tangent basis to
  // the basis the sphere's retraction uses at x
  void set_decision_variables(RealVector<Scalar>& x_ad, const DenseVector& x) {
    x_ad.set_value(x);
    for (auto& [offset, B] : m_tangent_bases) {
      B.set_value(
          SphereManifold<Scalar>::tangent_basis(x.segment(offset, B.rows())));
    }
  }

  // Returns the variables autodiff differentiates with respect to: the
  // Euclidean decision variables and the nonlinear segments' tangent variables,
  // in tangent coordinate order
  gch::small_vector<Real<Scalar>> derivative_variables() {
    if (m_tangent_variables.empty()) {
      return m_decision_variables;
    }

    gch::small_vector<Real<Scalar>> wrt;
    wrt.reserve(m_manifold.tangent_dimension());
    int ambient = 0;
    auto tangent = m_tangent_variables.begin();
    for (const auto& segment : m_manifold.nonlinear_segments()) {
      while (ambient < segment.ambient_offset()) {
        wrt.push_back(m_decision_variables[ambient++]);
      }
      for (int i = 0; i < segment.tangent_size(); ++i) {
        wrt.push_back(*tangent++);
      }
      ambient += segment.ambient_size();
    }
    while (ambient < static_cast<int>(m_decision_variables.size())) {
      wrt.push_back(m_decision_variables[ambient++]);
    }
    return wrt;
  }

  // Appends a matrix of decision variables without recording which manifold
  // they lie on
  RealMatrix<Scalar> create_decision_variables(int rows, int cols) {
    m_decision_variables.reserve(m_decision_variables.size() + rows * cols);

    RealMatrix<Scalar> vars{detail::empty, rows, cols};

    for (int row = 0; row < rows; ++row) {
      for (int col = 0; col < cols; ++col) {
        m_decision_variables.emplace_back();
        vars[row, col] = m_decision_variables.back();
      }
    }

    return vars;
  }

  ExitStatus solve_newton(const Options<Scalar>& options,
                          [[maybe_unused]] bool spy, DenseVector& x) {
    using SparseMatrix = Eigen::SparseMatrix<Scalar>;
    using SparseVector = Eigen::SparseVector<Scalar>;
    using enum SetupTimeTracerID;

    RealVector<Scalar> x_ad{m_decision_variables};
    RealVector<Scalar> wrt{derivative_variables()};

    // Set up cost function
    Real f = m_f.value_or(Scalar(0));

    gch::small_vector<
        std::function<ControlFlow(const IterationInfo<Scalar>& info)>>
        iteration_callbacks;
    for (const auto& callback : m_iteration_callbacks) {
      iteration_callbacks.emplace_back(callback);
    }
    for (const auto& callback : m_persistent_iteration_callbacks) {
      iteration_callbacks.emplace_back(callback);
    }

    TimeTracerTree<SetupTimeTracer, newton_setup_time_trace> ad_setup_tracers{
        options.diagnostics};
    ScopedTimeTracer setup_tracer{ad_setup_tracers[SETUP]};

    // Set up gradient autodiff
    PhaseTimeTracer phase_tracer{ad_setup_tracers[GRADIENT]};
    Gradient g{f, wrt};

    // Set up Lagrangian Hessian autodiff
    phase_tracer.next(ad_setup_tracers[HESSIAN]);
    Hessian<Scalar, Eigen::Lower> H{f, wrt};

    phase_tracer.stop();
    setup_tracer.stop();

    if (options.diagnostics) {
      print_setup_diagnostics(ad_setup_tracers);
    }

#ifndef SLEIPNIR_DISABLE_DIAGNOSTICS
    // Sparsity pattern files written when spy flag is set
    std::unique_ptr<Spy<Scalar>> H_spy;

    if (spy) {
      H_spy = std::make_unique<Spy<Scalar>>(
          "H.spy", "Hessian", "Decision variables", "Decision variables");
      iteration_callbacks.push_back([&](const IterationInfo<Scalar>& info) {
        H_spy->add(info.H);
        return ControlFlow::CONTINUE;
      });
    }
#endif

    // Automatically scale the cost. The problem scaling procedure is
    // described in more detail in docs/algorithms.md#problem-scaling.
    set_decision_variables(x_ad, x);
    const ProblemScaling<Scalar> scaling{g.value()};

    NewtonMatrixCallbacks<Scalar> matrix_callbacks{
        m_manifold,
        [&](const DenseVector& x) -> Scalar {
          set_decision_variables(x_ad, x);
          return scaling.f * f.value();
        },
        [&](const DenseVector& x) -> SparseVector {
          set_decision_variables(x_ad, x);
          return scaling.f * g.value();
        },
        [&](const DenseVector& x) -> SparseMatrix {
          set_decision_variables(x_ad, x);
          return scaling.f * H.value();
        },
        scaling};

    // Invoke Newton solver
    return newton<Scalar>(matrix_callbacks, iteration_callbacks, options, x);
  }

  ExitStatus solve_sqp(const Options<Scalar>& options,
                       [[maybe_unused]] bool spy, DenseVector& x) {
    using SparseMatrix = Eigen::SparseMatrix<Scalar>;
    using SparseVector = Eigen::SparseVector<Scalar>;
    using enum SetupTimeTracerID;

    RealVector<Scalar> x_ad{m_decision_variables};
    RealVector<Scalar> wrt{derivative_variables()};

    // Set up cost function
    Real f = m_f.value_or(Scalar(0));

    int num_equality_constraints = m_equality_constraints.size();

    gch::small_vector<
        std::function<ControlFlow(const IterationInfo<Scalar>& info)>>
        iteration_callbacks;
    for (const auto& callback : m_iteration_callbacks) {
      iteration_callbacks.emplace_back(callback);
    }
    for (const auto& callback : m_persistent_iteration_callbacks) {
      iteration_callbacks.emplace_back(callback);
    }

    RealVector<Scalar> c_e_ad{m_equality_constraints};
    RealVector<Scalar> y_ad(num_equality_constraints);

    TimeTracerTree<SetupTimeTracer, sqp_setup_time_trace> ad_setup_tracers{
        options.diagnostics};
    ScopedTimeTracer setup_tracer{ad_setup_tracers[SETUP]};

    // Set up gradient autodiff
    PhaseTimeTracer phase_tracer{ad_setup_tracers[GRADIENT]};
    Gradient g{f, wrt};

    phase_tracer.next(ad_setup_tracers[HESSIAN]);

    // Set up cost part of Lagrangian Hessian autodiff
    PhaseTimeTracer hessian_phase_tracer{ad_setup_tracers[HESSIAN_COST]};
    Hessian<Scalar, Eigen::Lower> H_f{f, wrt};

    // Set up constraint part of Lagrangian Hessian autodiff
    hessian_phase_tracer.next(ad_setup_tracers[HESSIAN_CONSTRAINTS]);
    Hessian<Scalar, Eigen::Lower> H_c{-y_ad.T() * c_e_ad, wrt};

    hessian_phase_tracer.stop();

    // Set up equality constraint Jacobian autodiff
    phase_tracer.next(ad_setup_tracers[EQUALITY_JACOBIAN]);
    Jacobian A_e{c_e_ad, wrt};

    phase_tracer.stop();
    setup_tracer.stop();

    if (options.diagnostics) {
      print_setup_diagnostics(ad_setup_tracers);
    }

#ifndef SLEIPNIR_DISABLE_DIAGNOSTICS
    // Sparsity pattern files written when spy flag is set
    std::unique_ptr<Spy<Scalar>> H_spy;
    std::unique_ptr<Spy<Scalar>> A_e_spy;

    if (spy) {
      H_spy = std::make_unique<Spy<Scalar>>(
          "H.spy", "Hessian", "Decision variables", "Decision variables");
      A_e_spy = std::make_unique<Spy<Scalar>>(
          "A_e.spy", "Equality constraint Jacobian", "Constraints",
          "Decision variables");
      iteration_callbacks.push_back([&](const IterationInfo<Scalar>& info) {
        H_spy->add(info.H);
        A_e_spy->add(info.A_e);
        return ControlFlow::CONTINUE;
      });
    }
#endif

    // Automatically scale the cost and constraints. The problem scaling
    // procedure is described in more detail in
    // docs/algorithms.md#problem-scaling.
    set_decision_variables(x_ad, x);
    const ProblemScaling<Scalar> scaling{g.value(), A_e.value()};

    SQPMatrixCallbacks<Scalar> matrix_callbacks{
        m_manifold,
        num_equality_constraints,
        [&](const DenseVector& x) -> Scalar {
          set_decision_variables(x_ad, x);
          return scaling.f * f.value();
        },
        [&](const DenseVector& x) -> SparseVector {
          set_decision_variables(x_ad, x);
          return scaling.f * g.value();
        },
        [&](const DenseVector& x, const DenseVector& y) -> SparseMatrix {
          set_decision_variables(x_ad, x);
          y_ad.set_value(scaling.c_e.cwiseProduct(y));
          return scaling.f * H_f.value() + H_c.value();
        },
        [&](const DenseVector& x, const DenseVector& y) -> SparseMatrix {
          set_decision_variables(x_ad, x);
          y_ad.set_value(scaling.c_e.cwiseProduct(y));
          return H_c.value();
        },
        [&](const DenseVector& x) -> DenseVector {
          set_decision_variables(x_ad, x);
          return scaling.c_e.cwiseProduct(c_e_ad.value());
        },
        [&](const DenseVector& x) -> SparseMatrix {
          set_decision_variables(x_ad, x);
          return scaling.c_e.asDiagonal() * A_e.value();
        },
        scaling};

    // Invoke SQP solver
    return sqp<Scalar>(matrix_callbacks, iteration_callbacks, options, x);
  }

  ExitStatus solve_ipm(const Options<Scalar>& options,
                       [[maybe_unused]] bool spy, DenseVector& x) {
    using SparseMatrix = Eigen::SparseMatrix<Scalar>;
    using SparseVector = Eigen::SparseVector<Scalar>;
    using enum SetupTimeTracerID;

    RealVector<Scalar> x_ad{m_decision_variables};
    gch::small_vector<Real<Scalar>> wrt_variables = derivative_variables();
    RealVector<Scalar> wrt{wrt_variables};

    // Set up cost function
    Real f = m_f.value_or(Scalar(0));

    int num_equality_constraints = m_equality_constraints.size();
    int num_inequality_constraints = m_inequality_constraints.size();

    gch::small_vector<
        std::function<ControlFlow(const IterationInfo<Scalar>& info)>>
        iteration_callbacks;
    for (const auto& callback : m_iteration_callbacks) {
      iteration_callbacks.emplace_back(callback);
    }
    for (const auto& callback : m_persistent_iteration_callbacks) {
      iteration_callbacks.emplace_back(callback);
    }

    RealVector<Scalar> c_e_ad{m_equality_constraints};
    RealVector<Scalar> c_i_ad{m_inequality_constraints};
    RealVector<Scalar> y_ad(num_equality_constraints);
    RealVector<Scalar> z_ad(num_inequality_constraints);

    TimeTracerTree<SetupTimeTracer, ipm_setup_time_trace> ad_setup_tracers{
        options.diagnostics};
    ScopedTimeTracer setup_tracer{ad_setup_tracers[SETUP]};

    // Set up gradient autodiff
    PhaseTimeTracer phase_tracer{ad_setup_tracers[GRADIENT]};
    Gradient g{f, wrt};

    phase_tracer.next(ad_setup_tracers[HESSIAN]);

    // Set up cost part of Lagrangian Hessian autodiff
    PhaseTimeTracer hessian_phase_tracer{ad_setup_tracers[HESSIAN_COST]};
    Hessian<Scalar, Eigen::Lower> H_f{f, wrt};

    // Set up constraint part of Lagrangian Hessian autodiff
    hessian_phase_tracer.next(ad_setup_tracers[HESSIAN_CONSTRAINTS]);
    Hessian<Scalar, Eigen::Lower> H_c{-y_ad.T() * c_e_ad - z_ad.T() * c_i_ad,
                                      wrt};

    hessian_phase_tracer.stop();

    // Set up equality constraint Jacobian autodiff
    phase_tracer.next(ad_setup_tracers[EQUALITY_JACOBIAN]);
    Jacobian A_e{c_e_ad, wrt};

    // Set up inequality constraint Jacobian autodiff
    phase_tracer.next(ad_setup_tracers[INEQUALITY_JACOBIAN]);
    Jacobian A_i{c_i_ad, wrt};

    phase_tracer.stop();
    setup_tracer.stop();

    if (options.diagnostics) {
      print_setup_diagnostics(ad_setup_tracers);
    }

#ifndef SLEIPNIR_DISABLE_DIAGNOSTICS
    // Sparsity pattern files written when spy flag is set
    std::unique_ptr<Spy<Scalar>> H_spy;
    std::unique_ptr<Spy<Scalar>> A_e_spy;
    std::unique_ptr<Spy<Scalar>> A_i_spy;

    if (spy) {
      H_spy = std::make_unique<Spy<Scalar>>(
          "H.spy", "Hessian", "Decision variables", "Decision variables");
      A_e_spy = std::make_unique<Spy<Scalar>>(
          "A_e.spy", "Equality constraint Jacobian", "Constraints",
          "Decision variables");
      A_i_spy = std::make_unique<Spy<Scalar>>(
          "A_i.spy", "Inequality constraint Jacobian", "Constraints",
          "Decision variables");
      iteration_callbacks.push_back([&](const IterationInfo<Scalar>& info) {
        H_spy->add(info.H);
        A_e_spy->add(info.A_e);
        A_i_spy->add(info.A_i);
        return ControlFlow::CONTINUE;
      });
    }
#endif

    const auto [bound_constraint_mask, bounds, conflicting_bound_indices] =
        get_bounds<Scalar>(wrt_variables, m_inequality_constraints,
                           A_i.value());
    if (!conflicting_bound_indices.empty()) {
      if (options.diagnostics) {
        print_bound_constraint_global_infeasibility_error(
            conflicting_bound_indices);
      }
      return ExitStatus::GLOBALLY_INFEASIBLE;
    }

#ifdef SLEIPNIR_ENABLE_BOUND_PROJECTION
    // The bounds are indexed by tangent coordinate. Only Euclidean decision
    // variables, whose tangent coordinates are themselves, can be bounded.
    gch::small_vector<std::pair<Scalar, Scalar>> decision_variable_bounds(
        x.rows(), {-std::numeric_limits<Scalar>::infinity(),
                   std::numeric_limits<Scalar>::infinity()});
    for (const auto& run : m_manifold.euclidean_runs()) {
      std::copy_n(bounds.begin() + run.tangent_offset, run.size,
                  decision_variable_bounds.begin() + run.ambient_offset);
    }
    project_onto_bounds(x, decision_variable_bounds);
#endif

    // Automatically scale the cost and constraints. The problem scaling
    // procedure is described in more detail in
    // docs/algorithms.md#problem-scaling.
    set_decision_variables(x_ad, x);
    const ProblemScaling<Scalar> scaling{g.value(), A_e.value(), A_i.value()};

    IPMMatrixCallbacks<Scalar> matrix_callbacks{
        m_manifold,
        num_equality_constraints,
        num_inequality_constraints,
        [&](const DenseVector& x) -> Scalar {
          set_decision_variables(x_ad, x);
          return scaling.f * f.value();
        },
        [&](const DenseVector& x) -> SparseVector {
          set_decision_variables(x_ad, x);
          return scaling.f * g.value();
        },
        [&](const DenseVector& x, const DenseVector& y,
            const DenseVector& z) -> SparseMatrix {
          set_decision_variables(x_ad, x);
          y_ad.set_value(scaling.c_e.cwiseProduct(y));
          z_ad.set_value(scaling.c_i.cwiseProduct(z));
          return scaling.f * H_f.value() + H_c.value();
        },
        [&](const DenseVector& x, const DenseVector& y,
            const DenseVector& z) -> SparseMatrix {
          set_decision_variables(x_ad, x);
          y_ad.set_value(scaling.c_e.cwiseProduct(y));
          z_ad.set_value(scaling.c_i.cwiseProduct(z));
          return H_c.value();
        },
        [&](const DenseVector& x) -> DenseVector {
          set_decision_variables(x_ad, x);
          return scaling.c_e.cwiseProduct(c_e_ad.value());
        },
        [&](const DenseVector& x) -> SparseMatrix {
          set_decision_variables(x_ad, x);
          return scaling.c_e.asDiagonal() * A_e.value();
        },
        [&](const DenseVector& x) -> DenseVector {
          set_decision_variables(x_ad, x);
          return scaling.c_i.cwiseProduct(c_i_ad.value());
        },
        [&](const DenseVector& x) -> SparseMatrix {
          set_decision_variables(x_ad, x);
          return scaling.c_i.asDiagonal() * A_i.value();
        },
        scaling};

    // Invoke interior-point method solver
    return ipm<Scalar>(matrix_callbacks, iteration_callbacks, options,
#ifdef SLEIPNIR_ENABLE_BOUND_PROJECTION
                       bound_constraint_mask,
#endif
                       x);
  }

  void print_exit_conditions(const Options<Scalar>& options) {
    // Print possible exit conditions
    slp::println("User-configured exit conditions:");
    slp::println("  ↳ error below {}", options.tolerance);
    if (!m_iteration_callbacks.empty() ||
        !m_persistent_iteration_callbacks.empty()) {
      slp::println("  ↳ iteration callback requested stop");
    }
    if (std::isfinite(options.max_iterations)) {
      slp::println("  ↳ executed {} iterations", options.max_iterations);
    }
    if (std::isfinite(options.timeout.count())) {
      slp::println("  ↳ {} elapsed", options.timeout);
    }
  }

  void print_problem_analysis() {
    constexpr std::array types{"no",     "constant",  "parameter",
                               "linear", "quadratic", "nonlinear"};

    // Print problem structure
    slp::println("\nProblem structure:");
    slp::println("  ↳ {} cost function",
                 types[std::to_underlying(cost_function_type())]);
    slp::println("  ↳ {} equality constraints",
                 types[std::to_underlying(equality_constraint_type())]);
    slp::println("  ↳ {} inequality constraints",
                 types[std::to_underlying(inequality_constraint_type())]);

    if (m_decision_variables.size() == 1) {
      slp::print("\n1 decision variable\n");
    } else {
      slp::print("\n{} decision variables\n", m_decision_variables.size());
    }

    auto print_constraint_types =
        [](const gch::small_vector<Real<Scalar>>& constraints) {
          std::array<size_t, 6> counts{};
          for (const auto& constraint : constraints) {
            ++counts[std::to_underlying(constraint.type())];
          }
          for (const auto& [count, name] : std::views::zip(
                   counts, std::array{"empty", "constant", "parameter",
                                      "linear", "quadratic", "nonlinear"})) {
            if (count > 0) {
              slp::println("  ↳ {} {}", count, name);
            }
          }
        };

    // Print constraint types
    if (m_equality_constraints.size() == 1) {
      slp::println("1 equality constraint");
    } else {
      slp::println("{} equality constraints", m_equality_constraints.size());
    }
    print_constraint_types(m_equality_constraints);
    if (m_inequality_constraints.size() == 1) {
      slp::println("1 inequality constraint");
    } else {
      slp::println("{} inequality constraints",
                   m_inequality_constraints.size());
    }
    print_constraint_types(m_inequality_constraints);
  }
};

extern template class EXPORT_TEMPLATE_DECLARE(SLEIPNIR_DLLEXPORT)
Problem<double>;

}  // namespace slp
