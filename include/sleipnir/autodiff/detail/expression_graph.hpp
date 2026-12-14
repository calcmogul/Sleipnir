// Copyright (c) Sleipnir contributors

#pragma once

#include <span>

#include <gch/small_vector.hpp>

#include "sleipnir/autodiff/detail/expression.hpp"
#include "sleipnir/autodiff/detail/expression_eval.hpp"
#include "sleipnir/autodiff/expression_type.hpp"

namespace slp::detail {

/// Typedef for topologically sorted expression graph from parent to child.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
using ExpressionGraph = gch::small_vector<Expression<Scalar>*>;

/// Generates a topological sort of the union of several expression graphs from
/// parent to child.
///
/// Each node appears once, even if it's reachable from multiple roots. Null and
/// constant roots are skipped.
///
/// https://en.wikipedia.org/wiki/Topological_sorting
///
/// @tparam Scalar Scalar type.
/// @param roots The root nodes of the expressions.
template <typename Scalar>
ExpressionGraph<Scalar> topological_sort(
    std::span<Expression<Scalar>* const> roots) {
  ExpressionGraph<Scalar> list;

  auto is_root = [](const Expression<Scalar>* root) {
    return root != nullptr && root->type() != ExpressionType::CONSTANT;
  };

  // Stack of nodes to explore
  gch::small_vector<Expression<Scalar>*> stack;

  // Enumerate incoming edges for each node via depth-first search. The roots
  // are treated as children of a virtual root node, so a root that's also a
  // descendant of another root is only listed after all its parents.
  //
  // NOTE: scratch counts incoming edges, offset by -1 so -1 means no edges.
  for (auto root : roots) {
    if (is_root(root) && ++root->scratch == 0) {
      stack.emplace_back(root);
    }
  }
  while (!stack.empty()) {
    auto node = stack.back();
    stack.pop_back();

    node->visit_args([&stack](const auto& arg) {
      // If the node hasn't been explored yet, add it to the stack
      if (++arg->scratch == 0) {
        stack.push_back(arg);
      }
    });
  }

  // Generate topological sort of graph from parent to child, starting with the
  // virtual root node's edges.
  //
  // A node is only added to the stack after all its incoming edges have been
  // traversed. Expression::scratch is a decrementing counter for tracking this.
  for (auto root : roots) {
    if (is_root(root) && --root->scratch == -1) {
      stack.emplace_back(root);
    }
  }
  while (!stack.empty()) {
    auto node = stack.back();
    stack.pop_back();

    list.emplace_back(node);

    node->visit_args([&stack](const auto& arg) {
      // If we traversed all this node's incoming edges, add it to the stack
      if (--arg->scratch == -1) {
        stack.push_back(arg);
      }
    });
  }

  return list;
}

/// Generates a topological sort of an expression graph from parent to child.
///
/// The list is empty if the root is null or constant.
///
/// @tparam Scalar Scalar type.
/// @param root The root node of the expression.
template <typename Scalar>
ExpressionGraph<Scalar> topological_sort(const ExpressionPtr<Scalar>& root) {
  return topological_sort(std::span<Expression<Scalar>* const>{{root.get()}});
}

/// Returns true if the partial derivatives of an expression graph's operators
/// within a range of types depend on parameters.
///
/// @tparam Scalar Scalar type.
/// @param top_list Topological sort of graph from parent to child.
/// @param min_type The smallest operator type to check.
/// @param max_type The largest operator type to check.
/// @return True if the partial derivatives of an operator with a type between
///     min_type and max_type inclusive depend on parameters.
template <typename Scalar>
bool has_parameter_partials(const ExpressionGraph<Scalar>& top_list,
                            ExpressionType min_type, ExpressionType max_type) {
  for (const auto& node : top_list) {
    if (!node->is_leaf && node->type() >= min_type &&
        node->type() <= max_type && !constant_partials(*node)) {
      bool has_parameter_arg = false;
      node->visit_args([&](const auto& arg) {
        has_parameter_arg |= arg->type() == ExpressionType::PARAMETER;
      });

      // A parameter's value can change between solves
      if (has_parameter_arg) {
        return true;
      }
    }
  }

  return false;
}

/// Returns true if the gradient of an expression graph is constant.
///
/// @tparam Scalar Scalar type.
/// @param top_list Topological sort of graph from parent to child.
/// @param wrt_has_parameter Whether the gradient is with respect to any
///     parameters.
/// @return True if the gradient of the expression graph is constant.
template <typename Scalar>
bool has_constant_gradient(const ExpressionGraph<Scalar>& top_list,
                           bool wrt_has_parameter) {
  using enum ExpressionType;

  // Operators on only constants and parameters (e.g., p₁ * p₂ in x + p₁ * p₂)
  // only affect derivatives with respect to parameters
  const auto min_type = wrt_has_parameter ? PARAMETER : LINEAR;

  // The gradient of an expression that doesn't depend on wrt is zero
  if (top_list.empty() || top_list[0]->type() < min_type) {
    return true;
  }

  // The gradient of a quadratic or nonlinear expression is never constant
  if (top_list[0]->type() > LINEAR) {
    return false;
  }

  // The gradient of a linear expression is composed of the partial derivatives
  // of its linear and lower-order operators. A linear operator's partial
  // derivatives can't depend on decision variables, or the operator wouldn't be
  // linear, so they can only vary with parameters.
  return !has_parameter_partials(top_list, min_type, LINEAR);
}

/// Returns true if the Hessian of an expression graph is constant.
///
/// @tparam Scalar Scalar type.
/// @param top_list Topological sort of graph from parent to child.
/// @param wrt_has_parameter Whether the Hessian is with respect to any
///     parameters.
/// @return True if the Hessian of the expression graph is constant.
template <typename Scalar>
bool has_constant_hessian(const ExpressionGraph<Scalar>& top_list,
                          bool wrt_has_parameter) {
  using enum ExpressionType;

  // The Hessian of a constant expression is zero, as is the Hessian of a
  // parameter or linear expression with respect to decision variables
  if (top_list.empty() ||
      (top_list[0]->type() < QUADRATIC && !wrt_has_parameter)) {
    return true;
  }

  // The Hessian of a nonlinear expression is never constant
  if (top_list[0]->type() > QUADRATIC) {
    return false;
  }

  // The Hessian of a quadratic expression is composed of the partial
  // derivatives of its quadratic and lower-order operators (a quadratic
  // operator's partial derivatives that vary with decision variables are only
  // multiplied by its constant second partial derivatives), so only parameters
  // can change it. Operators on only constants and parameters only affect
  // derivatives with respect to parameters.
  return !has_parameter_partials(
      top_list, wrt_has_parameter ? PARAMETER : LINEAR, QUADRATIC);
}

}  // namespace slp::detail
