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
#include "sleipnir/autodiff/expression.hpp"
#include "sleipnir/autodiff/expression_type.hpp"
#include "sleipnir/autodiff/gradient.hpp"
#include "sleipnir/autodiff/hessian.hpp"
#include "sleipnir/autodiff/jacobian.hpp"
#include "sleipnir/autodiff/line2.hpp"
#include "sleipnir/autodiff/line3.hpp"
#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/autodiff/pose2.hpp"
#include "sleipnir/autodiff/pose3.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/autodiff/rotation2.hpp"
#include "sleipnir/autodiff/rotation3.hpp"
#include "sleipnir/autodiff/similarity2.hpp"
#include "sleipnir/autodiff/similarity3.hpp"
#include "sleipnir/autodiff/unit_vector.hpp"
#include "sleipnir/optimization/manifold/direction_frame_manifold.hpp"
#include "sleipnir/optimization/manifold/manifold.hpp"
#include "sleipnir/optimization/manifold/manifold_point.hpp"
#include "sleipnir/optimization/manifold/so2_manifold.hpp"
#include "sleipnir/optimization/manifold/so3_manifold.hpp"
#include "sleipnir/optimization/manifold/sphere_manifold.hpp"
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
#include "sleipnir/optimization/solver/util/time_trace.hpp"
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
    return manifold_decision_variable(SphereManifold<Scalar>{}, rows);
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
    return manifold_parameter(SphereManifold<Scalar>{}, rows);
  }

  /// Creates a 2D rotation decision variable in the optimization problem.
  ///
  /// 2D rotation decision variables have an initial value of zero radians.
  ///
  /// @return A 2D rotation of decision variables in the optimization problem.
  [[nodiscard]]
  Rotation2<Scalar> rotation2_decision_variable() {
    return manifold_decision_variable(SO2Manifold<Scalar>{});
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
    return manifold_parameter(SO2Manifold<Scalar>{});
  }

  /// Creates a 3D rotation decision variable in the optimization problem.
  ///
  /// 3D rotation decision variables have an initial value of the identity.
  ///
  /// @return A 3D rotation of decision variables in the optimization problem.
  [[nodiscard]]
  Rotation3<Scalar> rotation3_decision_variable() {
    return manifold_decision_variable(SO3Manifold<Scalar>{});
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
    return manifold_parameter(SO3Manifold<Scalar>{});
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

  /// Creates a 2D line decision variable in the optimization problem.
  ///
  /// 2D line decision variables have an initial value of the x-axis.
  ///
  /// @return A 2D line of decision variables in the optimization problem.
  [[nodiscard]]
  Line2<Scalar> line2_decision_variable() {
    // Create components separately because MSVC has incorrect evaluation order:
    // https://developercommunity.visualstudio.com/t/Incorrect-evaluation-order-of-initialize/10993665
    auto rotation = rotation2_decision_variable();
    auto offset = real_decision_variable();
    return Line2{std::move(rotation), std::move(offset)};
  }

  /// Creates a 2D line parameter in the optimization problem.
  ///
  /// A parameter is a constant whose value can be changed between solves with
  /// set_value(). Unlike constants, parameters aren't folded into expressions.
  ///
  /// 2D line parameters have an initial value of the x-axis.
  ///
  /// @return A 2D line of parameters in the optimization problem.
  [[nodiscard]]
  Line2<Scalar> line2_parameter() {
    // Create components separately because MSVC has incorrect evaluation order:
    // https://developercommunity.visualstudio.com/t/Incorrect-evaluation-order-of-initialize/10993665
    auto rotation = rotation2_parameter();
    auto offset = real_parameter();
    return Line2{std::move(rotation), std::move(offset)};
  }

  /// Creates a 3D line decision variable in the optimization problem.
  ///
  /// 3D line decision variables have an initial value of the z-axis.
  ///
  /// @return A 3D line of decision variables in the optimization problem.
  [[nodiscard]]
  Line3<Scalar> line3_decision_variable() {
    Rotation3<Scalar> rotation =
        manifold_decision_variable(DirectionFrameManifold<Scalar>{});

    auto offset = real_decision_variable(2);
    return Line3{std::move(rotation), std::move(offset)};
  }

  /// Creates a 3D line parameter in the optimization problem.
  ///
  /// A parameter is a constant whose value can be changed between solves with
  /// set_value(). Unlike constants, parameters aren't folded into expressions.
  ///
  /// 3D line parameters have an initial value of the z-axis.
  ///
  /// @return A 3D line of parameters in the optimization problem.
  [[nodiscard]]
  Line3<Scalar> line3_parameter() {
    // Create components separately because MSVC has incorrect evaluation order:
    // https://developercommunity.visualstudio.com/t/Incorrect-evaluation-order-of-initialize/10993665
    auto rotation = rotation3_parameter();
    auto offset = real_parameter(2);
    return Line3{std::move(rotation), std::move(offset)};
  }

  /// Creates a decision variable on a manifold in the optimization problem.
  ///
  /// The solver keeps the point on the manifold by stepping along it instead of
  /// through the ambient space, so no equality constraint is needed.
  ///
  /// The point has the initial value its Point type's constructor sets.
  ///
  /// @tparam M The manifold's type.
  /// @param manifold The manifold. The problem stores a copy.
  /// @param dimensions The rows, then the columns, of the point's matrix,
  ///     omitting any the manifold fixes with ROWS or COLS.
  /// @pre manifold.tangent_size(rows, cols) ≥ 1 for the point's rows and
  ///     columns.
  /// @return The manifold's Point, made of decision variables.
  template <typename M, std::same_as<int>... Dimensions>
    requires ManifoldLike<std::remove_cvref_t<M>, Scalar> &&
             (sizeof...(Dimensions) ==
              detail::FREE_DIMENSIONS<std::remove_cvref_t<M>>)
  [[nodiscard]]
  typename std::remove_cvref_t<M>::Point manifold_decision_variable(
      M&& manifold, Dimensions... dimensions) {
    const auto [rows, cols] =
        detail::point_shape<std::remove_cvref_t<M>>(dimensions...);

    RealMatrix<Scalar> x(rows, cols);
    m_decision_variables.insert(m_decision_variables.end(), x.begin(), x.end());

    RealVector<Scalar> p(manifold.tangent_size(rows, cols));
    m_tangent_variables.insert(m_tangent_variables.end(), p.begin(), p.end());

    typename std::remove_cvref_t<M>::Point point{
        manifold, ManifoldPoint<Scalar>{x, manifold.retraction_taylor(x, p)}};

    m_product_manifold.append(std::forward<M>(manifold), dimensions...);

    return point;
  }

  /// Creates a parameter on a manifold in the optimization problem.
  ///
  /// A parameter is a constant whose value can be changed between solves with
  /// set_value(). Unlike constants, parameters aren't folded into expressions.
  ///
  /// The point has the initial value its Point type's constructor sets.
  ///
  /// @tparam M The manifold's type.
  /// @param manifold The manifold.
  /// @param dimensions The rows, then the columns, of the point's matrix,
  ///     omitting any the manifold fixes with ROWS or COLS.
  /// @return The manifold's Point, made of parameters.
  template <typename M, std::same_as<int>... Dimensions>
    requires ManifoldLike<std::remove_cvref_t<M>, Scalar> &&
             (sizeof...(Dimensions) ==
              detail::FREE_DIMENSIONS<std::remove_cvref_t<M>>)
  [[nodiscard]]
  typename std::remove_cvref_t<M>::Point manifold_parameter(
      M&& manifold, Dimensions... dimensions) {
    const auto [rows, cols] =
        detail::point_shape<std::remove_cvref_t<M>>(dimensions...);
    RealMatrix<Scalar> params = real_parameter(rows, cols);
    return typename std::remove_cvref_t<M>::Point{
        std::as_const(manifold), ManifoldPoint<Scalar>{params, params}};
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
    return newton<Scalar>(matrix_callbacks, iteration_callbacks, options, x);
  }

  ExitStatus solve_sqp(const Options<Scalar>& options,
                       [[maybe_unused]] bool spy, DenseVector& x) {
    using SparseMatrix = Eigen::SparseMatrix<Scalar>;
    using SparseVector = Eigen::SparseVector<Scalar>;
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
    return sqp<Scalar>(matrix_callbacks, iteration_callbacks, options, x);
  }

  ExitStatus solve_ipm(const Options<Scalar>& options,
                       [[maybe_unused]] bool spy, DenseVector& x) {
    using SparseMatrix = Eigen::SparseMatrix<Scalar>;
    using SparseVector = Eigen::SparseVector<Scalar>;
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

// @cond Suppress Doxygen
extern template class EXPORT_TEMPLATE_DECLARE(SLEIPNIR_DLLEXPORT)
Problem<double>;
// @endcond

}  // namespace slp
