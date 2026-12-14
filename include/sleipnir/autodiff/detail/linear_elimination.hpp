// Copyright (c) Sleipnir contributors

#pragma once

#include <stdint.h>

#include <array>
#include <cstddef>
#include <ranges>
#include <span>
#include <utility>

#include <gch/small_vector.hpp>

#include "sleipnir/autodiff/detail/adjoint_tape.hpp"
#include "sleipnir/autodiff/detail/expression.hpp"
#include "sleipnir/autodiff/detail/expression_eval.hpp"
#include "sleipnir/autodiff/detail/hess_structures.hpp"
#include "sleipnir/util/force_inline.hpp"

namespace slp::detail {

/// An edge from a node vᵢ to a child vₖ after eliminating linear nodes.
///
/// Its weight is scale ∂ϕᵢ/∂a, where a is the argument of vᵢ's expression the
/// edge goes through. If no node was eliminated between them, the child is
/// that argument and the scale is 1.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
struct Edge {
  /// The child's index in the topological list.
  uint32_t k;

  /// The index of the argument of the node's expression the edge goes through.
  uint32_t arg;

  /// The product of the eliminated nodes's partial derivatives between the
  /// argument and the child (1 if the child is the argument).
  Scalar scale;
};

/// The edges of an AdjointTape's expression graph after eliminating linear
/// nodes from it, which edge pushing runs on.
///
/// A linear node with constant partial derivatives only scales the Hessian
/// entries it pushes to its children, so its parents can push directly to its
/// children instead. For example, eliminating the linear nodes in
/// sin(3(x₀ + 2x₁)) leaves edges from sin() to x₀ and x₁ with scales 3 and 6.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class LinearElimination {
 public:
  /// Constructs a LinearElimination that eliminates nothing.
  LinearElimination() = default;

  /// Chooses which linear nodes to eliminate from a tape's expression graph.
  ///
  /// @param tape The tape.
  /// @param hess_structures Which second partial derivatives of each node
  ///     aren't structurally zero.
  LinearElimination(const AdjointTape<Scalar>& tape,
                    const HessStructures<Scalar>& hess_structures)
      : m_eliminated(tape.top_list().size()),
        m_edge_ranges(tape.top_list().size()) {
    const auto num_parents = count_parents(tape);
    const auto may_have_entries =
        find_nodes_with_entries(tape, hess_structures);

    // Visit children before parents so each child's out-edges are final
    for (const auto& node : tape.nodes() | std::views::reverse) {
      collect_out_edges(tape, node);

      const size_t num_in = num_parents[node.idx];
      const size_t num_out = out_edges(node.idx).size();
      const bool saves_edges = num_in * num_out < num_in + num_out;
      const bool is_result = tape.col(node.idx) != -1;

      if (may_have_entries[node.idx] && saves_edges && !is_result) {
        if (const auto partials = constant_partials(*node.expr)) {
          eliminate(node, *partials);
        }
      }
    }
  }

  /// Returns whether the node at the given topological list index is
  /// eliminated.
  ///
  /// @param idx The node's index in the topological list.
  /// @return Whether the node is eliminated.
  bool eliminated(size_t idx) const { return m_eliminated[idx]; }

  /// Returns a node's out-edges after elimination, in argument order.
  ///
  /// If the node is eliminated, its constant partial derivatives are included
  /// in the scales, so an edge's weight is its scale.
  ///
  /// @param idx The node's index in the topological list.
  /// @return The node's out-edges.
  std::span<const Edge<Scalar>> out_edges(size_t idx) const {
    const auto [begin, end] = m_edge_ranges[idx];
    return {m_edges.data() + begin, m_edges.data() + end};
  }

 private:
  using Node = typename AdjointTape<Scalar>::Node;

  static constexpr auto SKIPPED_CHILD = AdjointTape<Scalar>::SKIPPED_CHILD;

  /// Whether each node is eliminated, indexed by topological list index.
  gch::small_vector<uint8_t> m_eliminated;

  /// The out-edges of each node. A node's edges are contiguous.
  gch::small_vector<Edge<Scalar>> m_edges;

  /// The beginning and end of each node's out-edges in m_edges, indexed by
  /// topological list index.
  gch::small_vector<std::pair<uint32_t, uint32_t>> m_edge_ranges;

  /// Returns each node's number of parent edges before elimination, indexed by
  /// topological list index.
  ///
  /// @param tape The tape.
  static gch::small_vector<uint32_t> count_parents(
      const AdjointTape<Scalar>& tape) {
    gch::small_vector<uint32_t> num_parents(tape.top_list().size());
    for (const auto& node : tape.nodes()) {
      for (auto k : tape.children(node)) {
        if (k != SKIPPED_CHILD) {
          ++num_parents[k];
        }
      }
    }
    return num_parents;
  }

  /// Returns whether a node creates Hessian entries between its children.
  ///
  /// @param children The node's children.
  /// @param nonzero Which of the node's second partial derivatives aren't
  ///     structurally zero (see HessStructures).
  SLEIPNIR_FORCE_INLINE static bool creates_entries(
      std::span<const uint32_t> children, std::span<const uint8_t> nonzero) {
    if (nonzero.empty()) {
      return false;
    }

    const uint8_t* h = nonzero.data();
    for (size_t arg1 = 0; arg1 < children.size(); ++arg1) {
      for (size_t arg2 = 0; arg2 <= arg1; ++arg2) {
        if (*h++ && children[arg1] != SKIPPED_CHILD &&
            children[arg2] != SKIPPED_CHILD) {
          return true;
        }
      }
    }
    return false;
  }

  /// Returns whether each node can have Hessian entries, indexed by topological
  /// list index. Those are the descendants of the nodes that create entries.
  ///
  /// @param tape The tape.
  /// @param hess_structures Which second partial derivatives of each node
  ///     aren't structurally zero.
  static gch::small_vector<uint8_t> find_nodes_with_entries(
      const AdjointTape<Scalar>& tape,
      const HessStructures<Scalar>& hess_structures) {
    gch::small_vector<uint8_t> may_have_entries(tape.top_list().size());

    // Parents come first in topological order
    const auto nodes = tape.nodes();
    for (size_t pos = 0; pos < nodes.size(); ++pos) {
      const auto children = tape.children(nodes[pos]);
      if (may_have_entries[nodes[pos].idx] ||
          creates_entries(children, hess_structures[pos])) {
        for (auto k : children) {
          if (k != SKIPPED_CHILD) {
            may_have_entries[k] = true;
          }
        }
      }
    }
    return may_have_entries;
  }

  /// Stores a node's out-edges, replacing each edge to an eliminated child with
  /// edges to the child's children.
  ///
  /// @param tape The tape.
  /// @param node The node, whose children's out-edges are final.
  SLEIPNIR_FORCE_INLINE void collect_out_edges(const AdjointTape<Scalar>& tape,
                                               const Node& node) {
    const auto children = tape.children(node);

    const uint32_t begin = m_edges.size();
    for (uint32_t arg = 0; arg < children.size(); ++arg) {
      const uint32_t child = children[arg];
      if (child == SKIPPED_CHILD) {
        continue;
      }

      if (eliminated(child)) {
        const auto [child_begin, child_end] = m_edge_ranges[child];
        for (uint32_t e = child_begin; e < child_end; ++e) {
          const auto [k, _, scale] = m_edges[e];
          m_edges.push_back({k, arg, scale});
        }
      } else {
        m_edges.push_back({child, arg, Scalar(1)});
      }
    }
    m_edge_ranges[node.idx] = {begin, static_cast<uint32_t>(m_edges.size())};
  }

  /// Eliminates a node, folding its partial derivatives into its out-edges.
  ///
  /// @param node The node.
  /// @param partials The node's constant partial derivatives.
  SLEIPNIR_FORCE_INLINE void eliminate(
      const Node& node, const std::array<Scalar, MAX_ARGS<Scalar>>& partials) {
    const auto [begin, end] = m_edge_ranges[node.idx];
    for (uint32_t e = begin; e < end; ++e) {
      m_edges[e].scale *= partials[m_edges[e].arg];
    }
    m_eliminated[node.idx] = true;
  }
};

}  // namespace slp::detail
