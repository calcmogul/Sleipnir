// Copyright (c) Sleipnir contributors

#pragma once

#include <stdint.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>

#include <gch/small_vector.hpp>

#include "sleipnir/autodiff/expression.hpp"
#include "sleipnir/autodiff/expression_eval.hpp"
#include "sleipnir/autodiff/expression_graph.hpp"
#include "sleipnir/autodiff/expression_op.hpp"

namespace slp::detail {

/// The union of several roots's expression graphs stored as flat arrays: each
/// non-leaf node's operator and argument indices, and each node's value.
///
/// update_values() evaluates each node's value from the leaves's values without
/// traversing the expression graph or making virtual calls. Nodes shared
/// between roots are evaluated once.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class ExpressionTape {
 public:
  /// Marks a root that isn't in the tape because it's null or constant.
  static constexpr uint32_t NOT_IN_TAPE = UINT32_MAX;

  /// Constructs an empty ExpressionTape.
  ExpressionTape() = default;

  /// Constructs an ExpressionTape.
  ///
  /// The graph's structure must not change while the ExpressionTape is in use.
  ///
  /// @param roots The roots whose expression graphs to record. Null and
  ///     constant roots are skipped.
  explicit ExpressionTape(std::span<Expression<Scalar>* const> roots)
      : m_roots{roots.begin(), roots.end()} {
    m_top_list = topological_sort(roots);

    // Sort dependent variables before independent ones while maintaining
    // relative order. Leaves have no children, so this is still a topological
    // sort.
    m_num_non_leaves =
        std::ranges::stable_partition(
            m_top_list, [](const auto& elem) { return !elem->is_leaf; })
            .begin() -
        m_top_list.begin();

    // Temporarily store each node's index in m_top_list in scratch
    for (size_t i = 0; i < m_top_list.size(); ++i) {
      m_top_list[i]->scratch = i;
    }

    // Record where each root's value is
    m_root_idxs.reserve(roots.size());
    for (auto root : roots) {
      m_root_idxs.emplace_back(root != nullptr && root->scratch != -1
                                   ? static_cast<uint32_t>(root->scratch)
                                   : NOT_IN_TAPE);
    }

    // Record each non-leaf node's operator and arguments.
    //
    // The arguments are visited through visit_op() instead of a virtual call.
    // The branch predictor learns its conditional branches from the recent
    // operator sequence, and that history also lets it predict the virtual
    // op() calls. Without it, they mispredict about three times per node.
    m_ops.reserve(m_num_non_leaves);
    m_first_args.reserve(m_num_non_leaves);
    m_args.reserve(2 * m_num_non_leaves);
    for (size_t i = 0; i < m_num_non_leaves; ++i) {
      auto op = m_top_list[i]->op();
      m_ops.emplace_back(op);
      m_first_args.emplace_back(static_cast<uint32_t>(m_args.size()));
      visit_op<Scalar>(op, [&, i]<typename T>() {
        for (const auto& arg : static_cast<const T&>(*m_top_list[i]).args) {
          m_args.emplace_back(arg->scratch);
        }
      });
    }

    for (auto& node : m_top_list) {
      node->scratch = -1;
    }

    m_values.resize(m_top_list.size());
  }

  /// Returns a root's value from the last update_values() call.
  ///
  /// @param root The root's index in the roots passed to the constructor.
  /// @return The root's value, or zero if the root is null.
  Scalar root_value(size_t root) const {
    if (uint32_t idx = m_root_idxs[root]; idx != NOT_IN_TAPE) {
      return m_values[idx];
    }

    // Constant roots aren't in the tape since their values never change
    const auto& expr = m_roots[root];
    return expr != nullptr ? expr->val : Scalar(0);
  }

  /// Evaluates each node's value from the leaves's current values.
  ///
  /// The values are stored in the tape instead of the expression graph's
  /// nodes, which are left unmodified.
  void update_values() {
    // Read the leaves's values
    for (size_t i = m_num_non_leaves; i < m_top_list.size(); ++i) {
      m_values[i] = m_top_list[i]->val;
    }

    // Evaluate non-leaf nodes from child to parent.
    //
    // The loop index is captured by value because GCC keeps a variable
    // captured by reference on the stack, which would chain every iteration
    // through a store and load of the index.
    for (size_t i = m_num_non_leaves; i-- > 0;) {
      visit_op<Scalar>(m_ops[i], [&, i]<typename T>() {
        const uint32_t first_arg = m_first_args[i];

        std::array<Scalar, T::NUM_ARGS> x;
        for (size_t k = 0; k < T::NUM_ARGS; ++k) {
          x[k] = m_values[m_args[first_arg + k]];
        }

        m_values[i] = op_value<T>(*m_top_list[i], x);
      });
    }
  }

 private:
  /// The topologically sorted union of the roots's expression graphs, with all
  /// non-leaf nodes before all leaf nodes.
  ExpressionGraph<Scalar> m_top_list;

  /// The number of non-leaf nodes at the front of m_top_list.
  size_t m_num_non_leaves = 0;

  /// The roots passed to the constructor.
  gch::small_vector<Expression<Scalar>*> m_roots;

  /// Each root's index in m_top_list, or NOT_IN_TAPE if it's null or constant.
  gch::small_vector<uint32_t> m_root_idxs;

  /// Each non-leaf node's operator, indexed by topological list index.
  gch::small_vector<uint8_t> m_ops;

  /// Each non-leaf node's arguments's topological list indices, in
  /// topological order of the nodes and visit_args() order of the arguments.
  gch::small_vector<uint32_t> m_args;

  /// Each non-leaf node's first argument's index in m_args, indexed by
  /// topological list index.
  gch::small_vector<uint32_t> m_first_args;

  /// Each node's value, indexed by topological list index.
  gch::small_vector<Scalar> m_values;
};

}  // namespace slp::detail
