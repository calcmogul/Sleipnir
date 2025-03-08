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
#include <optional>
#include <ranges>
#include <type_traits>
#include <utility>

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <gch/small_vector.hpp>

#include "sleipnir/autodiff/complex.hpp"
#include "sleipnir/autodiff/detail/expression.hpp"
#include "sleipnir/autodiff/expression_type.hpp"
#include "sleipnir/autodiff/gradient.hpp"
#include "sleipnir/autodiff/hessian.hpp"
#include "sleipnir/autodiff/jacobian.hpp"
#include "sleipnir/autodiff/manifold/manifold.hpp"
#include "sleipnir/autodiff/manifold/manifold_point.hpp"
#include "sleipnir/autodiff/manifold/manifold_variable.hpp"
#include "sleipnir/autodiff/manifold/so2_manifold.hpp"
#include "sleipnir/autodiff/manifold/so3_manifold.hpp"
#include "sleipnir/autodiff/manifold/sphere_manifold.hpp"
#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/autodiff/pose2.hpp"
#include "sleipnir/autodiff/pose3.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/autodiff/rotation2.hpp"
#include "sleipnir/autodiff/rotation3.hpp"
#include "sleipnir/autodiff/similarity2.hpp"
#include "sleipnir/autodiff/similarity3.hpp"
#include "sleipnir/autodiff/unit_vector.hpp"
#include "sleipnir/optimization/solver/al.hpp"
#include "sleipnir/optimization/solver/al_matrix_callbacks.hpp"
#include "sleipnir/optimization/solver/control_flow.hpp"
#include "sleipnir/optimization/solver/detail/bounds.hpp"
#include "sleipnir/optimization/solver/detail/kkt_system.hpp"
#include "sleipnir/optimization/solver/detail/time_trace.hpp"
#include "sleipnir/optimization/solver/exit_status.hpp"
#include "sleipnir/optimization/solver/ipm.hpp"
#include "sleipnir/optimization/solver/ipm_matrix_callbacks.hpp"
#include "sleipnir/optimization/solver/iterates.hpp"
#include "sleipnir/optimization/solver/iteration_info.hpp"
#include "sleipnir/optimization/solver/newton.hpp"
#include "sleipnir/optimization/solver/newton_matrix_callbacks.hpp"
#include "sleipnir/optimization/solver/options.hpp"
#include "sleipnir/optimization/solver/problem_scaling.hpp"
#include "sleipnir/optimization/solver/product_manifold.hpp"
#include "sleipnir/optimization/solver/sqp.hpp"
#include "sleipnir/optimization/solver/sqp_matrix_callbacks.hpp"
#include "sleipnir/util/assert.hpp"
#include "sleipnir/util/detail/empty.hpp"
#include "sleipnir/util/detail/print.hpp"
#include "sleipnir/util/detail/print_diagnostics.hpp"
#include "sleipnir/util/detail/spy.hpp"
#include "sleipnir/util/detail/time_tracer.hpp"
#include "sleipnir/util/symbol_exports.hpp"

namespace slp {

namespace detail {

/// Returns a matrix's elements in row-major order.
///
/// @tparam Scalar Scalar type.
/// @param matrix The matrix.
/// @return The elements.
template <typename Scalar>
RealVector<Scalar> elements(const RealMatrix<Scalar>& matrix) {
  RealVector<Scalar> result{detail::empty, matrix.rows() * matrix.cols(), 1};
  std::copy(matrix.begin(), matrix.end(), result.begin());
  return result;
}

}  // namespace detail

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
  /// Real decision variables have an initial value of zero.
  ///
  /// @return A decision variable in the optimization problem.
  [[nodiscard]]
  Real<Scalar> real_decision_variable() {
    m_product_manifold.append_euclidean(1);
    m_decision_variables.emplace_back();
    m_tangent_variables.push_back(m_decision_variables.back());
    return m_decision_variables.back();
  }

  /// Creates a column vector of decision variables in the optimization
  /// problem.
  ///
  /// Real decision variables have an initial value of zero.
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
  /// Real decision variables have an initial value of zero.
  ///
  /// @param rows Number of matrix rows.
  /// @param cols Number of matrix columns.
  /// @return A matrix of decision variables in the optimization problem.
  [[nodiscard]]
  RealMatrix<Scalar> real_decision_variable(int rows, int cols) {
    m_product_manifold.append_euclidean(rows * cols);
    RealMatrix<Scalar> vars(rows, cols);
    m_decision_variables.insert(m_decision_variables.end(), vars.begin(),
                                vars.end());
    m_tangent_variables.insert(m_tangent_variables.end(), vars.begin(),
                               vars.end());
    return vars;
  }

  /// Creates a parameter in the optimization problem.
  ///
  /// A parameter is a constant whose value can be changed between solves with
  /// set_value(). Unlike constants, parameters aren't folded into expressions.
  ///
  /// Real parameters have an initial value of zero.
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
  /// Real parameters have an initial value of zero.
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
  /// Real parameters have an initial value of zero.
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
  /// Complex decision variables have an initial value of zero.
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
  /// Complex decision variables have an initial value of zero.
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
  /// Complex decision variables have an initial value of zero.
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
  /// Unit vector decision variables have an initial value of
  /// e₁ = [1, 0, …, 0]ᵀ.
  ///
  /// @param rows The vector's dimension.
  /// @pre rows ≥ 2.
  /// @return A unit vector of decision variables in the optimization problem.
  [[nodiscard]]
  UnitVector<Scalar> unit_vector_decision_variable(int rows) {
    return UnitVector<Scalar>{
        manifold_decision_variable(SphereManifold<Scalar>{rows})};
  }

  /// Creates a unit vector of parameters in the optimization problem.
  ///
  /// A parameter is a constant whose value can be changed between solves with
  /// set_value(). Unlike constants, parameters aren't folded into expressions.
  ///
  /// Unit vector parameters have an initial value of e₁ = [1, 0, …, 0]ᵀ.
  ///
  /// @param rows The vector's dimension.
  /// @pre rows ≥ 2.
  /// @return A unit vector of parameters in the optimization problem.
  [[nodiscard]]
  UnitVector<Scalar> unit_vector_parameter(int rows) {
    return UnitVector<Scalar>{manifold_parameter(SphereManifold<Scalar>{rows})};
  }

  /// Creates a 2D rotation decision variable in the optimization problem.
  ///
  /// 2D rotation decision variables have an initial value of zero radians.
  ///
  /// @return A 2D rotation of decision variables in the optimization problem.
  [[nodiscard]]
  Rotation2<Scalar> rotation2_decision_variable() {
    return Rotation2<Scalar>{manifold_decision_variable(SO2Manifold<Scalar>{})};
  }

  /// Creates a 2D rotation parameter in the optimization problem.
  ///
  /// A parameter is a constant whose value can be changed between solves with
  /// set_value(). Unlike constants, parameters aren't folded into expressions.
  ///
  /// 2D rotation parameters have an initial value of zero radians.
  ///
  /// @return A 2D rotation of parameters in the optimization problem.
  [[nodiscard]]
  Rotation2<Scalar> rotation2_parameter() {
    return Rotation2<Scalar>{manifold_parameter(SO2Manifold<Scalar>{})};
  }

  /// Creates a 3D rotation decision variable in the optimization problem.
  ///
  /// 3D rotation decision variables have an initial value of the identity.
  ///
  /// @return A 3D rotation of decision variables in the optimization problem.
  [[nodiscard]]
  Rotation3<Scalar> rotation3_decision_variable() {
    return Rotation3<Scalar>{manifold_decision_variable(SO3Manifold<Scalar>{})};
  }

  /// Creates a 3D rotation parameter in the optimization problem.
  ///
  /// A parameter is a constant whose value can be changed between solves with
  /// set_value(). Unlike constants, parameters aren't folded into expressions.
  ///
  /// 3D rotation parameters have an initial value of the identity.
  ///
  /// @return A 3D rotation of parameters in the optimization problem.
  [[nodiscard]]
  Rotation3<Scalar> rotation3_parameter() {
    return Rotation3<Scalar>{manifold_parameter(SO3Manifold<Scalar>{})};
  }

  /// Creates a 2D pose decision variable in the optimization problem.
  ///
  /// 2D pose decision variables have an initial value of the identity.
  ///
  /// @return A 2D pose of decision variables in the optimization problem.
  [[nodiscard]]
  Pose2<Scalar> pose2_decision_variable() {
    // The solver steps over ℝ² × SO(2): it adds the step to the translation and
    // moves the rotation along SO(2) independently. It doesn't move the pose
    // along SE(2) twists. Both reach the same poses; only the path of the
    // iterates differs.
    //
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
  /// 2D pose parameters have an initial value of the identity. Set their
  /// values through translation() and rotation().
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
  /// 3D pose decision variables have an initial value of the identity.
  ///
  /// @return A 3D pose of decision variables in the optimization problem.
  [[nodiscard]]
  Pose3<Scalar> pose3_decision_variable() {
    // The solver steps over ℝ³ × SO(3): it adds the step to the translation and
    // moves the rotation along SO(3) independently. It doesn't move the pose
    // along SE(3) twists. Both reach the same poses; only the path of the
    // iterates differs.
    //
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
  /// 3D pose parameters have an initial value of the identity. Set their
  /// values through translation() and rotation().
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
  /// 2D similarity transform decision variables have an initial value of the
  /// identity.
  ///
  /// @return A 2D similarity transform of decision variables in the
  ///     optimization problem.
  [[nodiscard]]
  Similarity2<Scalar> similarity2_decision_variable() {
    // The solver steps over ℝ² × SO(2) × ℝ: it adds the step to the translation
    // and log scale and moves the rotation along SO(2) independently. It
    // doesn't move the transform along Sim(2) twists. Both reach the same
    // transforms; only the path of the iterates differs.
    //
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
  /// 2D similarity transform parameters have an initial value of the identity.
  /// Set their values through translation(), rotation(), and log_scale().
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
  /// 3D similarity transform decision variables have an initial value of the
  /// identity.
  ///
  /// @return A 3D similarity transform of decision variables in the
  ///     optimization problem.
  [[nodiscard]]
  Similarity3<Scalar> similarity3_decision_variable() {
    // The solver steps over ℝ³ × SO(3) × ℝ: it adds the step to the translation
    // and log scale and moves the rotation along SO(3) independently. It
    // doesn't move the transform along Sim(3) twists. Both reach the same
    // transforms; only the path of the iterates differs.
    //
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
  /// 3D similarity transform parameters have an initial value of the identity.
  /// Set their values through translation(), rotation(), and log_scale().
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

  /// Creates a decision variable on a manifold in the optimization problem.
  ///
  /// The solver keeps the point on the manifold by stepping along it instead of
  /// through the ambient space, so no equality constraint is needed.
  ///
  /// The point has an initial value of manifold.initial_value().
  ///
  /// @tparam M The manifold's type.
  /// @param manifold The manifold. The problem stores a copy.
  /// @return A point of decision variables on the manifold.
  template <typename M>
    requires std::derived_from<std::remove_cvref_t<M>, Manifold<Scalar>>
  [[nodiscard]]
  ManifoldVariable<std::remove_cvref_t<M>> manifold_decision_variable(
      M&& manifold) {
    // The solver sees points as column-major matrices
    RealMatrix<Scalar> x(manifold.rows(), manifold.cols());
    for (int col = 0; col < x.cols(); ++col) {
      for (int row = 0; row < x.rows(); ++row) {
        m_decision_variables.push_back(x[row, col]);
      }
    }

    RealVector<Scalar> p(manifold.tangent_size());
    m_tangent_variables.insert(m_tangent_variables.end(), p.begin(), p.end());

    m_product_manifold.append(manifold);

    return ManifoldVariable<std::remove_cvref_t<M>>{std::forward<M>(manifold),
                                                    std::move(x), std::move(p)};
  }

  /// Creates a parameter on a manifold in the optimization problem.
  ///
  /// A parameter is a constant whose value can be changed between solves with
  /// set_value(). Unlike constants, parameters aren't folded into expressions.
  ///
  /// The point has an initial value of manifold.initial_value().
  ///
  /// @tparam M The manifold's type.
  /// @param manifold The manifold. The parameter stores a copy.
  /// @return A point of parameters on the manifold.
  template <typename M>
    requires std::derived_from<std::remove_cvref_t<M>, Manifold<Scalar>>
  [[nodiscard]]
  ManifoldVariable<std::remove_cvref_t<M>> manifold_parameter(M&& manifold) {
    RealMatrix<Scalar> x = real_parameter(manifold.rows(), manifold.cols());

    // p is always zero. Derivatives use it to represent small moves of the
    // point.
    RealVector<Scalar> p = real_parameter(manifold.tangent_size());

    return ManifoldVariable<std::remove_cvref_t<M>>{std::forward<M>(manifold),
                                                    std::move(x), std::move(p)};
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

    m_solution.reset();

    // Create the initial value column vector
    DenseVector x{m_decision_variables.size()};
    for (size_t i = 0; i < m_decision_variables.size(); ++i) {
      x[i] = m_decision_variables[i].value();
    }

    // If the problem is empty or constant, there's nothing to do
    if (cost_function_type() <= ExpressionType::PARAMETER &&
        equality_constraint_type() <= ExpressionType::PARAMETER &&
        inequality_constraint_type() <= ExpressionType::PARAMETER) {
      if (options.diagnostics) {
        detail::println("\nInvoking no-op solver\n");
      }

      RealVector<Scalar>{m_decision_variables}.set_value(x);
      return ExitStatus::SUCCESS;
    }

    // Solve the optimization problem
    ExitStatus status;
    if (m_equality_constraints.empty() && m_inequality_constraints.empty()) {
      if (options.diagnostics) {
        detail::println("\nInvoking Newton solver\n");
      }

      status = solve_newton(options, spy, x);
    } else if (m_inequality_constraints.empty()) {
      if (options.diagnostics) {
        detail::println("\nInvoking SQP solver\n");
      }

      status = solve_sqp(options, spy, x);
    } else {
      if (options.diagnostics) {
        detail::println("\nInvoking augmented Lagrangian solver\n");
      }

      status = solve_al(options, spy, x);
    }

    if (options.diagnostics) {
      detail::println("\nExit: {}", status);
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

  /// Returns the sensitivity of outputs to parameters at the last solve's
  /// solution.
  ///
  /// The sensitivity is the derivative of the outputs with respect to the
  /// parameters when the problem is re-solved after each parameter change. Its
  /// element (i, j) is the derivative of outputs[i] with respect to
  /// parameters[j].
  ///
  /// To propagate measurement noise to an estimate, use covariance().
  ///
  /// If some decision variables can change without affecting the cost or
  /// violating a constraint, the solution isn't unique, and sensitivity()
  /// returns no value whether or not the outputs depend on them. To make the
  /// solution unique, add constraints or cost terms that determine those
  /// variables.
  ///
  /// Where a parameter change would make an inequality constraint become active
  /// or inactive, the derivative doesn't exist, and the sensitivity is a smooth
  /// approximation.
  ///
  /// @param outputs The outputs, which are expressions of the decision
  ///     variables and parameters.
  /// @param parameters The parameters.
  /// @pre No element of parameters is a decision variable or an expression.
  /// @pre The problem and parameter values haven't changed since the last call
  ///     to solve().
  /// @return The sensitivity, or no value if the last solve didn't succeed or
  ///     its solution isn't unique or has redundant constraints.
  std::optional<Eigen::MatrixX<Scalar>> sensitivity(
      const RealMatrix<Scalar>& outputs, const RealMatrix<Scalar>& parameters) {
    using DenseMatrix = Eigen::MatrixX<Scalar>;

    const RealVector<Scalar> output_coordinates = detail::elements(outputs);
    const RealVector<Scalar> parameter_coordinates =
        detail::elements(parameters);

    slp_assert(std::all_of(parameter_coordinates.begin(),
                           parameter_coordinates.end(),
                           [](const auto& coordinate) {
                             return coordinate.expr->name() == "parameter";
                           }));

    if (!m_solution) {
      return std::nullopt;
    }

    const auto derivative = solution_derivative(parameter_coordinates);
    if (!derivative) {
      return std::nullopt;
    }

    // The outputs' total derivative: ∂o/∂x dx/dp + ∂o/∂p
    const int num_tangent_variables = m_tangent_variables.size();
    const DenseMatrix J_o =
        Jacobian<Scalar>{output_coordinates, derivative->wrt}.value();
    return DenseMatrix{J_o.leftCols(num_tangent_variables) * derivative->dx_dp +
                       J_o.rightCols(parameter_coordinates.rows())};
  }

  /// Returns the sensitivity of a manifold point to parameters at the last
  /// solve's solution.
  ///
  /// @param output The manifold point, whose coordinates are its
  ///     ManifoldPoint::tangent_displacement().
  /// @param parameters The parameters.
  /// @pre No element of parameters is a decision variable or an expression.
  /// @pre The problem and parameter values haven't changed since the last call
  ///     to solve().
  /// @return The sensitivity, or no value if the last solve didn't succeed or
  ///     its solution isn't unique or has redundant constraints.
  std::optional<Eigen::MatrixX<Scalar>> sensitivity(
      const ManifoldPoint<Scalar>& output,
      const RealMatrix<Scalar>& parameters) {
    return sensitivity(output.tangent_displacement(), parameters);
  }

  /// Returns the sensitivity of outputs to a parameter on a manifold at the
  /// last solve's solution.
  ///
  /// @param outputs The outputs, which are expressions of the decision
  ///     variables and parameters.
  /// @param parameter The parameter, whose coordinates are its
  ///     ManifoldPoint::tangent_variables().
  /// @pre parameter is a parameter, not a decision variable or an expression.
  /// @pre The problem and parameter values haven't changed since the last call
  ///     to solve().
  /// @return The sensitivity, or no value if the last solve didn't succeed or
  ///     its solution isn't unique or has redundant constraints.
  std::optional<Eigen::MatrixX<Scalar>> sensitivity(
      const RealMatrix<Scalar>& outputs,
      const ManifoldPoint<Scalar>& parameter) {
    return sensitivity(outputs, parameter.tangent_variables());
  }

  /// Returns the sensitivity of a manifold point to a parameter on a manifold
  /// at the last solve's solution.
  ///
  /// @param output The manifold point, whose coordinates are its
  ///     ManifoldPoint::tangent_displacement().
  /// @param parameter The parameter, whose coordinates are its
  ///     ManifoldPoint::tangent_variables().
  /// @pre parameter is a parameter, not a decision variable or an expression.
  /// @pre The problem and parameter values haven't changed since the last call
  ///     to solve().
  /// @return The sensitivity, or no value if the last solve didn't succeed or
  ///     its solution isn't unique or has redundant constraints.
  std::optional<Eigen::MatrixX<Scalar>> sensitivity(
      const ManifoldPoint<Scalar>& output,
      const ManifoldPoint<Scalar>& parameter) {
    return sensitivity(output.tangent_displacement(),
                       parameter.tangent_variables());
  }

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

  // The derivative of the last solve's solution with respect to the parameters
  struct SolutionDerivative {
    // The tangent variables, then the parameters' coordinates
    RealVector<Scalar> wrt;

    // The derivative of the solution's tangent coordinates with respect to the
    // parameters' coordinates
    Eigen::MatrixX<Scalar> dx_dp;
  };

  // Factorizes the solver's KKT system at the last solve's solution and
  // differentiates the solution with respect to the parameters' coordinates.
  // Returns no value if the factorization fails or needs regularization.
  std::optional<SolutionDerivative> solution_derivative(
      const RealVector<Scalar>& parameter_coordinates) {
    using SparseMatrix = Eigen::SparseMatrix<Scalar>;
    using SparseVector = Eigen::SparseVector<Scalar>;
    using DenseMatrix = Eigen::MatrixX<Scalar>;

    const auto& [scaling, y, s, z] = *m_solution;

    const int num_tangent_variables = m_tangent_variables.size();
    const int num_parameters = parameter_coordinates.rows();

    // Differentiate with respect to the tangent variables, then the
    // parameters. The tangent variables are zero at the solution, so dx/dp
    // below is the solution's motion in tangent coordinates.
    const RealVector<Scalar> wrt{block<Scalar>(
        {{RealVector<Scalar>{m_tangent_variables}}, {parameter_coordinates}})};

    // The scaled problem's Lagrangian, which the solver used:
    //
    //   L = d_f f − (dₑ ∘ y)ᵀcₑ − (dᵢ ∘ z)ᵀcᵢ
    const Real<Scalar> L =
        scaling.f * m_f.value_or(Scalar(0)) -
        (scaling.c_e.cwiseProduct(y).transpose() *
             RealVector<Scalar>{m_equality_constraints} +
         scaling.c_i.cwiseProduct(z).transpose() *
             RealVector<Scalar>{m_inequality_constraints})[0];

    // The lower triangle of [∇²ₓₓL ∇²ₓₚL; ∇²ₚₓL ∇²ₚₚL]
    const SparseMatrix H_full = Hessian<Scalar, Eigen::Lower>{L, wrt}.value();
    const SparseMatrix H =
        H_full.topLeftCorner(num_tangent_variables, num_tangent_variables);
    const SparseMatrix H_xp =
        H_full.bottomLeftCorner(num_parameters, num_tangent_variables)
            .transpose();

    // The scaled constraint Jacobians with respect to x and p
    const SparseMatrix J_e =
        scaling.c_e.asDiagonal() *
        Jacobian<Scalar>{RealVector<Scalar>{m_equality_constraints}, wrt}
            .value();
    const SparseMatrix A_e = J_e.leftCols(num_tangent_variables);
    const SparseMatrix dc_e_dp = J_e.rightCols(num_parameters);
    const SparseMatrix J_i =
        scaling.c_i.asDiagonal() *
        Jacobian<Scalar>{RealVector<Scalar>{m_inequality_constraints}, wrt}
            .value();
    const SparseMatrix A_i = J_i.leftCols(num_tangent_variables);
    const SparseMatrix dc_i_dp = J_i.rightCols(num_parameters);

    // Differentiating the KKT conditions with respect to p gives the solver's
    // Newton-KKT system with the parameter derivatives in place of the
    // residuals, so each column of dx/dp is a step of that system. The
    // derivative exists if the system has the ideal inertia unregularized.
    SolutionDerivative derivative{
        .wrt = wrt,
        .dx_dp = DenseMatrix(num_tangent_variables, num_parameters)};
    if (m_equality_constraints.empty() && m_inequality_constraints.empty()) {
      // Hpˣ = −∇f with ∇f → ∇²ₓₚL
      detail::NewtonKKTSystem<Scalar> system{H};
      if (!system.factorize(H) ||
          system.hessian_regularization() != Scalar(0)) {
        return std::nullopt;
      }
      for (int col = 0; col < num_parameters; ++col) {
        derivative.dx_dp.col(col) =
            system.solve(SparseVector{H_xp.col(col)}).p_x;
      }
    } else if (m_inequality_constraints.empty()) {
      // ∇f → ∇²ₓₚL, y → 0, and cₑ → ∂cₑ/∂p
      detail::SQPKKTSystem<Scalar> system{H, A_e};
      system.build(H, A_e);
      if (!system.factorize() || system.hessian_regularization() != Scalar(0) ||
          system.constraint_jacobian_regularization() != Scalar(0)) {
        return std::nullopt;
      }
      const DenseVector y_zero = DenseVector::Zero(y.rows());
      for (int col = 0; col < num_parameters; ++col) {
        derivative.dx_dp.col(col) =
            system
                .solve(SparseVector{H_xp.col(col)}, A_e, y_zero,
                       DenseVector{dc_e_dp.col(col)})
                .p_x;
      }
    } else {
      // ∇f → ∇²ₓₚL, y → 0, μ → 0, cₑ → ∂cₑ/∂p, and cᵢ − s → ∂cᵢ/∂p
      detail::IPMKKTSystem<Scalar> system{H, A_e, A_i};
      system.build(H, A_e, A_i, s, z);
      if (!system.factorize() || system.hessian_regularization() != Scalar(0) ||
          system.constraint_jacobian_regularization() != Scalar(0)) {
        return std::nullopt;
      }
      const DenseVector y_zero = DenseVector::Zero(y.rows());
      for (int col = 0; col < num_parameters; ++col) {
        derivative.dx_dp.col(col) =
            system
                .solve(SparseVector{H_xp.col(col)}, A_e, A_i, y_zero, s, z,
                       Scalar(0), DenseVector{dc_e_dp.col(col)},
                       DenseVector{dc_i_dp.col(col)})
                .p_x;
      }
    }

    return derivative;
  }

  // The tangent variables autodiff differentiates with respect to, in tangent
  // coordinate order. A Euclidean decision variable is its own tangent
  // variable. A non-Euclidean segment contributes its tangent variables p
  // instead of its decision variables.
  gch::small_vector<Real<Scalar>> m_tangent_variables;

  // The manifold the decision variables lie on
  ProductManifold<Scalar> m_product_manifold;

  // The cost function: f(x)
  std::optional<Real<Scalar>> m_f;

  // The list of equality constraints: cₑ(x) = 0
  gch::small_vector<Real<Scalar>> m_equality_constraints;

  // The list of inequality constraints: cᵢ(x) ≥ 0
  gch::small_vector<Real<Scalar>> m_inequality_constraints;

  // The scaled problem's duals and slacks at the last successful solve's
  // solution, and the problem scaling
  struct Solution {
    // The problem scaling
    ProblemScaling<Scalar> scaling;

    // The equality constraint duals
    DenseVector y;

    // The inequality constraint slacks
    DenseVector s;

    // The inequality constraint duals
    DenseVector z;
  };
  std::optional<Solution> m_solution;

  // The iteration callbacks
  gch::small_vector<
      std::function<ControlFlow(const IterationInfo<Scalar>& info)>>
      m_iteration_callbacks;
  gch::small_vector<
      std::function<ControlFlow(const IterationInfo<Scalar>& info)>>
      m_persistent_iteration_callbacks;

  ExitStatus solve_newton(const Options<Scalar>& options,
                          [[maybe_unused]] bool spy, DenseVector& x) {
    using SparseMatrix = Eigen::SparseMatrix<Scalar>;
    using SparseVector = Eigen::SparseVector<Scalar>;
    using namespace detail;
    using enum SetupTimeTracerID;

    RealVector<Scalar> x_ad{m_decision_variables};
    RealVector<Scalar> wrt{m_tangent_variables};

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
    std::optional<Spy<Scalar>> H_spy;

    if (spy) {
      H_spy.emplace("H.spy", "Hessian", "Decision variables",
                    "Decision variables");
      iteration_callbacks.push_back([&](const IterationInfo<Scalar>& info) {
        H_spy->add(info.H);
        return ControlFlow::CONTINUE;
      });
    }
#endif

    // Automatically scale the cost. The problem scaling procedure is
    // described in more detail in docs/algorithms.md#problem-scaling.
    x_ad.set_value(x);
    const ProblemScaling<Scalar> scaling{g.value()};

    NewtonMatrixCallbacks<Scalar> matrix_callbacks{
        m_product_manifold,
        [&](const DenseVector& x) -> Scalar {
          x_ad.set_value(x);
          return scaling.f * f.value();
        },
        [&](const DenseVector& x) -> SparseVector {
          x_ad.set_value(x);
          return scaling.f * g.value();
        },
        [&](const DenseVector& x) -> SparseMatrix {
          x_ad.set_value(x);
          return scaling.f * H.value();
        },
        scaling};

    // Invoke Newton solver
    const auto status =
        newton<Scalar>(matrix_callbacks, iteration_callbacks, options, x);
    if (status == ExitStatus::SUCCESS) {
      m_solution.emplace(scaling, DenseVector{}, DenseVector{}, DenseVector{});
    }

    return status;
  }

  ExitStatus solve_sqp(const Options<Scalar>& options,
                       [[maybe_unused]] bool spy, DenseVector& x) {
    using SparseMatrix = Eigen::SparseMatrix<Scalar>;
    using SparseVector = Eigen::SparseVector<Scalar>;
    using namespace detail;
    using enum SetupTimeTracerID;

    RealVector<Scalar> x_ad{m_decision_variables};
    RealVector<Scalar> wrt{m_tangent_variables};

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
    std::optional<Spy<Scalar>> H_spy;
    std::optional<Spy<Scalar>> A_e_spy;

    if (spy) {
      H_spy.emplace("H.spy", "Hessian", "Decision variables",
                    "Decision variables");
      A_e_spy.emplace("A_e.spy", "Equality constraint Jacobian", "Constraints",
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
    x_ad.set_value(x);
    const ProblemScaling<Scalar> scaling{g.value(), A_e.value()};

    SQPMatrixCallbacks<Scalar> matrix_callbacks{
        m_product_manifold,
        num_equality_constraints,
        [&](const DenseVector& x) -> Scalar {
          x_ad.set_value(x);
          return scaling.f * f.value();
        },
        [&](const DenseVector& x) -> SparseVector {
          x_ad.set_value(x);
          return scaling.f * g.value();
        },
        [&](const DenseVector& x, const DenseVector& y) -> SparseMatrix {
          x_ad.set_value(x);
          y_ad.set_value(scaling.c_e.cwiseProduct(y));
          return scaling.f * H_f.value() + H_c.value();
        },
        [&](const DenseVector& x, const DenseVector& y) -> SparseMatrix {
          x_ad.set_value(x);
          y_ad.set_value(scaling.c_e.cwiseProduct(y));
          return H_c.value();
        },
        [&](const DenseVector& x) -> DenseVector {
          x_ad.set_value(x);
          return scaling.c_e.cwiseProduct(c_e_ad.value());
        },
        [&](const DenseVector& x) -> SparseMatrix {
          x_ad.set_value(x);
          return scaling.c_e.asDiagonal() * A_e.value();
        },
        scaling};

    // Invoke SQP solver
    SQPIterates<Scalar> iterates{
        .x = std::move(x), .y = DenseVector::Zero(num_equality_constraints)};
    const auto status =
        sqp<Scalar>(matrix_callbacks, iteration_callbacks, options, iterates);
    x = std::move(iterates.x);

    if (status == ExitStatus::SUCCESS) {
      m_solution.emplace(scaling, std::move(iterates.y), DenseVector{},
                         DenseVector{});
    }

    return status;
  }

  ExitStatus solve_ipm(const Options<Scalar>& options,
                       [[maybe_unused]] bool spy, DenseVector& x) {
    using SparseMatrix = Eigen::SparseMatrix<Scalar>;
    using SparseVector = Eigen::SparseVector<Scalar>;
    using namespace detail;
    using enum SetupTimeTracerID;

    RealVector<Scalar> x_ad{m_decision_variables};
    RealVector<Scalar> wrt{m_tangent_variables};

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
    std::optional<Spy<Scalar>> H_spy;
    std::optional<Spy<Scalar>> A_e_spy;
    std::optional<Spy<Scalar>> A_i_spy;

    if (spy) {
      H_spy.emplace("H.spy", "Hessian", "Decision variables",
                    "Decision variables");
      A_e_spy.emplace("A_e.spy", "Equality constraint Jacobian", "Constraints",
                      "Decision variables");
      A_i_spy.emplace("A_i.spy", "Inequality constraint Jacobian",
                      "Constraints", "Decision variables");
      iteration_callbacks.push_back([&](const IterationInfo<Scalar>& info) {
        H_spy->add(info.H);
        A_e_spy->add(info.A_e);
        A_i_spy->add(info.A_i);
        return ControlFlow::CONTINUE;
      });
    }
#endif

    const auto [bound_constraint_mask, tangent_bounds,
                conflicting_bound_indices] =
        get_bounds<Scalar>(m_tangent_variables, m_inequality_constraints,
                           A_i.value());
    if (!conflicting_bound_indices.empty()) {
      if (options.diagnostics) {
        print_bound_constraint_global_infeasibility_error(
            conflicting_bound_indices);
      }
      return ExitStatus::GLOBALLY_INFEASIBLE;
    }

#ifdef SLEIPNIR_ENABLE_BOUND_PROJECTION
    // Only Euclidean decision variables, whose tangent coordinates are
    // themselves, can be bounded
    gch::small_vector<std::pair<Scalar, Scalar>> ambient_bounds(
        x.rows(), {-std::numeric_limits<Scalar>::infinity(),
                   std::numeric_limits<Scalar>::infinity()});
    for (const auto& run : m_product_manifold.euclidean_runs()) {
      std::copy_n(tangent_bounds.begin() + run.tangent_offset, run.size,
                  ambient_bounds.begin() + run.ambient_offset);
    }
    project_onto_bounds(x, ambient_bounds);
#endif

    // Automatically scale the cost and constraints. The problem scaling
    // procedure is described in more detail in
    // docs/algorithms.md#problem-scaling.
    x_ad.set_value(x);
    const ProblemScaling<Scalar> scaling{g.value(), A_e.value(), A_i.value()};

    IPMMatrixCallbacks<Scalar> matrix_callbacks{
        m_product_manifold,
        num_equality_constraints,
        num_inequality_constraints,
        [&](const DenseVector& x) -> Scalar {
          x_ad.set_value(x);
          return scaling.f * f.value();
        },
        [&](const DenseVector& x) -> SparseVector {
          x_ad.set_value(x);
          return scaling.f * g.value();
        },
        [&](const DenseVector& x, const DenseVector& y,
            const DenseVector& z) -> SparseMatrix {
          x_ad.set_value(x);
          y_ad.set_value(scaling.c_e.cwiseProduct(y));
          z_ad.set_value(scaling.c_i.cwiseProduct(z));
          return scaling.f * H_f.value() + H_c.value();
        },
        [&](const DenseVector& x, const DenseVector& y,
            const DenseVector& z) -> SparseMatrix {
          x_ad.set_value(x);
          y_ad.set_value(scaling.c_e.cwiseProduct(y));
          z_ad.set_value(scaling.c_i.cwiseProduct(z));
          return H_c.value();
        },
        [&](const DenseVector& x) -> DenseVector {
          x_ad.set_value(x);
          return scaling.c_e.cwiseProduct(c_e_ad.value());
        },
        [&](const DenseVector& x) -> SparseMatrix {
          x_ad.set_value(x);
          return scaling.c_e.asDiagonal() * A_e.value();
        },
        [&](const DenseVector& x) -> DenseVector {
          x_ad.set_value(x);
          return scaling.c_i.cwiseProduct(c_i_ad.value());
        },
        [&](const DenseVector& x) -> SparseMatrix {
          x_ad.set_value(x);
          return scaling.c_i.asDiagonal() * A_i.value();
        },
        scaling};

    // Invoke interior-point method solver
    // Use the same initial slacks, duals, and barrier parameter as the
    // x-only ipm() overload
    const DenseVector c_i = matrix_callbacks.c_i(x);
    IPMIterates<Scalar> iterates{
        .x = std::move(x),
        .s = (c_i.array() >= Scalar(1e-2)).select(c_i, Scalar(1)),
        .y = DenseVector::Zero(num_equality_constraints),
        .z = DenseVector::Ones(num_inequality_constraints)};
    Scalar μ = Scalar(0.1) * scaling.f;
    int iterations = 0;

    const auto status =
        ipm<Scalar>(matrix_callbacks, iteration_callbacks, options, false,
#ifdef SLEIPNIR_ENABLE_BOUND_PROJECTION
                    bound_constraint_mask,
#endif
                    iterates, μ, iterations);
    x = std::move(iterates.x);

    if (status == ExitStatus::SUCCESS) {
      m_solution.emplace(scaling, std::move(iterates.y), std::move(iterates.s),
                         std::move(iterates.z));
    }

    return status;
  }

  ExitStatus solve_al(const Options<Scalar>& options, [[maybe_unused]] bool spy,
                      DenseVector& x) {
    using SparseMatrix = Eigen::SparseMatrix<Scalar>;
    using SparseVector = Eigen::SparseVector<Scalar>;
    using namespace detail;
    using enum SetupTimeTracerID;

    RealVector<Scalar> x_ad{m_decision_variables};
    RealVector<Scalar> wrt{m_tangent_variables};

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

    // Set up constraint part of Lagrangian
    //
    //   L_c(xₖ, yₖ, zₖ) = −yₖᵀcₑ(xₖ) − zₖᵀdiag(a)cᵢ(xₖ)
    //     + 1/2ρcₑᵀcₑ + 1/2ρcᵢᵀdiag(a)cᵢ
    //
    // where aᵢ = if zᵢ − ρcᵢ > 0 { 1 } else { 0 } denotes the inequality
    // constraint active set. The terms are summed elementwise so each
    // constraint has its own penalty parameter, which includes the constraint's
    // scaling.
    RealVector<Scalar> ρ_e_ad(num_equality_constraints);
    RealVector<Scalar> ρ_i_ad(num_inequality_constraints);
    RealVector<Scalar> a_ad(num_inequality_constraints);
    RealVector<Scalar> y_ad(num_equality_constraints);
    RealVector<Scalar> z_ad(num_inequality_constraints);
    Real<Scalar> L_c(Scalar(0));
    for (int row = 0; row < num_equality_constraints; ++row) {
      L_c +=
          c_e_ad[row] * (Scalar(0.5) * ρ_e_ad[row] * c_e_ad[row] - y_ad[row]);
    }
    for (int row = 0; row < num_inequality_constraints; ++row) {
      L_c += a_ad[row] * c_i_ad[row] *
             (Scalar(0.5) * ρ_i_ad[row] * c_i_ad[row] - z_ad[row]);
    }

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
    Hessian<Scalar, Eigen::Lower> H_c{L_c, wrt};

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
    std::optional<Spy<Scalar>> H_spy;
    std::optional<Spy<Scalar>> A_e_spy;
    std::optional<Spy<Scalar>> A_i_spy;

    if (spy) {
      H_spy.emplace("H.spy", "Hessian", "Decision variables",
                    "Decision variables");
      A_e_spy.emplace("A_e.spy", "Equality constraint Jacobian", "Constraints",
                      "Decision variables");
      A_i_spy.emplace("A_i.spy", "Inequality constraint Jacobian",
                      "Constraints", "Decision variables");
      iteration_callbacks.push_back([&](const IterationInfo<Scalar>& info) {
        H_spy->add(info.H);
        A_e_spy->add(info.A_e);
        A_i_spy->add(info.A_i);
        return ControlFlow::CONTINUE;
      });
    }
#endif

    const auto [bound_constraint_mask, tangent_bounds,
                conflicting_bound_indices] =
        get_bounds<Scalar>(m_tangent_variables, m_inequality_constraints,
                           A_i.value());
    if (!conflicting_bound_indices.empty()) {
      if (options.diagnostics) {
        print_bound_constraint_global_infeasibility_error(
            conflicting_bound_indices);
      }
      return ExitStatus::GLOBALLY_INFEASIBLE;
    }

#ifdef SLEIPNIR_ENABLE_BOUND_PROJECTION
    // Only Euclidean decision variables, whose tangent coordinates are
    // themselves, can be bounded
    gch::small_vector<std::pair<Scalar, Scalar>> ambient_bounds(
        x.rows(), {-std::numeric_limits<Scalar>::infinity(),
                   std::numeric_limits<Scalar>::infinity()});
    for (const auto& run : m_product_manifold.euclidean_runs()) {
      std::copy_n(tangent_bounds.begin() + run.tangent_offset, run.size,
                  ambient_bounds.begin() + run.ambient_offset);
    }
    project_onto_bounds(x, ambient_bounds);
#endif

    // Automatically scale the cost and constraints. The problem scaling
    // procedure is described in more detail in
    // docs/algorithms.md#problem-scaling.
    x_ad.set_value(x);
    const ProblemScaling<Scalar> scaling{g.value(), A_e.value(), A_i.value()};

    ALMatrixCallbacks<Scalar> matrix_callbacks{
        m_product_manifold,
        num_equality_constraints,
        num_inequality_constraints,
        [&](const DenseVector& x) -> Scalar {
          x_ad.set_value(x);
          return scaling.f * f.value();
        },
        [&](const DenseVector& x) -> SparseVector {
          x_ad.set_value(x);
          return scaling.f * g.value();
        },
        [&](const DenseVector& x, const DenseVector& y, const DenseVector& z,
            Scalar ρ, const DenseVector& a) -> SparseMatrix {
          x_ad.set_value(x);
          y_ad.set_value(scaling.c_e.cwiseProduct(y));
          z_ad.set_value(scaling.c_i.cwiseProduct(z));
          ρ_e_ad.set_value(ρ * scaling.c_e.cwiseAbs2());
          ρ_i_ad.set_value(ρ * scaling.c_i.cwiseAbs2());
          a_ad.set_value(a);
          return scaling.f * H_f.value() + H_c.value();
        },
        [&](const DenseVector& x) -> DenseVector {
          x_ad.set_value(x);
          return scaling.c_e.cwiseProduct(c_e_ad.value());
        },
        [&](const DenseVector& x) -> SparseMatrix {
          x_ad.set_value(x);
          return scaling.c_e.asDiagonal() * A_e.value();
        },
        [&](const DenseVector& x) -> DenseVector {
          x_ad.set_value(x);
          return scaling.c_i.cwiseProduct(c_i_ad.value());
        },
        [&](const DenseVector& x) -> SparseMatrix {
          x_ad.set_value(x);
          return scaling.c_i.asDiagonal() * A_i.value();
        },
        scaling};

    // Invoke augmented Lagrangian solver
    ALIterates<Scalar> iterates{
        .x = std::move(x),
        .y = DenseVector::Zero(num_equality_constraints),
        .z = DenseVector::Zero(num_inequality_constraints)};
    const auto status =
        al<Scalar>(matrix_callbacks, iteration_callbacks, options, iterates);
    x = std::move(iterates.x);

    if (status == ExitStatus::SUCCESS) {
      // The solver has no slacks, so use the inequality constraint values. The
      // lower bound keeps S⁻¹Z finite for active constraints.
      DenseVector s =
          matrix_callbacks.c_i(x).cwiseMax(Scalar(options.tolerance));
      m_solution.emplace(scaling, std::move(iterates.y), std::move(s),
                         std::move(iterates.z));
    }

    return status;
  }

  void print_exit_conditions(const Options<Scalar>& options) {
    // Print possible exit conditions
    detail::println("User-configured exit conditions:");
    detail::println("  ↳ error below {}", options.tolerance);
    if (!m_iteration_callbacks.empty() ||
        !m_persistent_iteration_callbacks.empty()) {
      detail::println("  ↳ iteration callback requested stop");
    }
    if (std::isfinite(options.max_iterations)) {
      detail::println("  ↳ executed {} iterations", options.max_iterations);
    }
    if (std::isfinite(options.timeout.count())) {
      detail::println("  ↳ {} elapsed", options.timeout);
    }
  }

  void print_problem_analysis() {
    constexpr std::array types{"no",     "constant",  "parameter",
                               "linear", "quadratic", "nonlinear"};

    // Print problem structure
    detail::println("\nProblem structure:");
    detail::println("  ↳ {} cost function",
                    types[std::to_underlying(cost_function_type())]);
    detail::println("  ↳ {} equality constraints",
                    types[std::to_underlying(equality_constraint_type())]);
    detail::println("  ↳ {} inequality constraints",
                    types[std::to_underlying(inequality_constraint_type())]);

    if (m_decision_variables.size() == 1) {
      detail::print("\n1 decision variable\n");
    } else {
      detail::print("\n{} decision variables\n", m_decision_variables.size());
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
              detail::println("  ↳ {} {}", count, name);
            }
          }
        };

    // Print constraint types
    if (m_equality_constraints.size() == 1) {
      detail::println("1 equality constraint");
    } else {
      detail::println("{} equality constraints", m_equality_constraints.size());
    }
    print_constraint_types(m_equality_constraints);
    if (m_inequality_constraints.size() == 1) {
      detail::println("1 inequality constraint");
    } else {
      detail::println("{} inequality constraints",
                      m_inequality_constraints.size());
    }
    print_constraint_types(m_inequality_constraints);
  }
};

// @cond Suppress Doxygen
extern template class EXPORT_TEMPLATE_DECLARE(SLEIPNIR_DLLEXPORT)
Problem<double>;
// @endcond

}  // namespace slp
