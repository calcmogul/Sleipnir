// Copyright (c) Sleipnir contributors

#pragma once

#include <algorithm>
#include <cstddef>
#include <utility>

#include <Eigen/SparseCore>
#include <gch/small_vector.hpp>

#include "sleipnir/autodiff/detail/adjoint_tape.hpp"
#include "sleipnir/autodiff/detail/expression.hpp"
#include "sleipnir/autodiff/detail/expression_graph.hpp"
#include "sleipnir/autodiff/detail/slot_map.hpp"
#include "sleipnir/autodiff/expression_type.hpp"
#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/util/concepts.hpp"
#include "sleipnir/util/detail/empty.hpp"
#include "sleipnir/util/symbol_exports.hpp"

namespace slp {

/// This class calculates the Jacobian of a vector of expressions with respect
/// to a vector of variables.
///
/// The Jacobian is only recomputed if the expression is quadratic or higher
/// order, or if it's linear with coefficients that depend on parameters.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class Jacobian {
 public:
  /// Constructs a Jacobian object.
  ///
  /// @param expression Expression of which to compute the Jacobian.
  /// @param wrt Variable with respect to which to compute the Jacobian.
  Jacobian(Real<Scalar> expression, Real<Scalar> wrt)
      : Jacobian{RealVector<Scalar>{std::move(expression)},
                 RealVector<Scalar>{std::move(wrt)}} {}

  /// Constructs a Jacobian object.
  ///
  /// @param expression Expression of which to compute the Jacobian.
  /// @param wrt Vector of variables with respect to which to compute the
  ///     Jacobian.
  Jacobian(Real<Scalar> expression, SleipnirRealVectorLike<Scalar> auto wrt)
      : Jacobian{RealVector<Scalar>{std::move(expression)}, std::move(wrt)} {}

  /// Constructs a Jacobian object.
  ///
  /// @param expressions Vector of expressions of which to compute the Jacobian.
  /// @param wrt Vector of variables with respect to which to compute the
  ///     Jacobian.
  Jacobian(SleipnirRealVectorLike<Scalar> auto expressions,
           SleipnirRealVectorLike<Scalar> auto wrt)
      : m_expressions{std::move(expressions)}, m_wrt{std::move(wrt)} {
    gch::small_vector<detail::Expression<Scalar>*> wrt_exprs;
    for (auto& elem : m_wrt) {
      wrt_exprs.emplace_back(elem.expr.get());
    }

    const bool wrt_has_parameter =
        std::ranges::any_of(m_wrt, [](const auto& elem) {
          return elem.type() == ExpressionType::PARAMETER;
        });

    // Split rows into rows with constant gradients and rows whose gradients
    // are recomputed in value(). Constant rows are ignored because their
    // gradients have no nonzero entries.
    //
    // Both tapes have a root for every row, so the rows of their entries are
    // rows of the Jacobian. A row's root is null in tapes that don't compute
    // its gradient.
    gch::small_vector<detail::Expression<Scalar>*> linear_roots(
        m_expressions.rows(), nullptr);
    gch::small_vector<detail::Expression<Scalar>*> nonlinear_roots(
        m_expressions.rows(), nullptr);
    for (int row = 0; row < m_expressions.rows(); ++row) {
      if (m_expressions[row].expr == nullptr ||
          m_expressions[row].type() == ExpressionType::CONSTANT) {
        continue;
      }

      if (m_expressions[row].type() <= ExpressionType::LINEAR &&
          detail::has_constant_gradient(
              detail::topological_sort(m_expressions[row].expr),
              wrt_has_parameter)) {
        linear_roots[row] = m_expressions[row].expr.get();
      } else {
        // Quadratic and nonlinear rows, and lower-order rows with gradients
        // that depend on parameters
        nonlinear_roots[row] = m_expressions[row].expr.get();
      }
    }

    m_linear_tape = detail::AdjointTape<Scalar>{linear_roots, wrt_exprs};
    m_nonlinear_tape = detail::AdjointTape<Scalar>{nonlinear_roots, wrt_exprs};

    // Map the tapes's adjoints of wrt to m_J's nonzeros.
    //
    // Both tapes's entries go through one make_slot_map() call because
    // setFromTriplets() replaces m_J's entire sparsity pattern.
    gch::small_vector<detail::TapeEntry> entries;
    for (const auto* tape : {&m_linear_tape, &m_nonlinear_tape}) {
      entries.append(tape->entries().begin(), tape->entries().end());
    }
    auto slot_map = detail::make_slot_map(m_J, entries);

    // Split slot map into linear and nonlinear slots
    size_t num_linear = m_linear_tape.entries().size();
    m_linear_slot_map.assign(slot_map.begin(), slot_map.begin() + num_linear);
    m_nonlinear_slot_map.assign(slot_map.begin() + num_linear, slot_map.end());

    // These linear rows have constant gradients, so compute them once here
    m_linear_tape.update_values();
    m_linear_tape.replay();
    detail::copy_slots(m_J, m_linear_slot_map, m_linear_tape.adjoints());
  }

  /// Returns the Jacobian as an autodiff expression.
  ///
  /// Use it to build costs and constraints that contain derivatives. To get
  /// numbers, use value() instead.
  ///
  /// @return The Jacobian.
  RealMatrix<Scalar> expression() const {
    RealMatrix<Scalar> result{detail::empty, m_expressions.rows(),
                              m_wrt.rows()};

    for (const auto* tape : {&m_linear_tape, &m_nonlinear_tape}) {
      auto adjoints = tape->symbolic_replay(tape->symbolic_partials());
      for (const auto& entry : tape->entries()) {
        result[entry.row, entry.col] = Real{std::move(adjoints[entry.slot])};
      }
    }

    // The tapes only have entries for nonzero adjoints
    for (int row = 0; row < m_expressions.rows(); ++row) {
      for (int col = 0; col < m_wrt.rows(); ++col) {
        if (result[row, col].expr == nullptr) {
          result[row, col] = Real{Scalar(0)};
        }
      }
    }

    return result;
  }

  /// Evaluates the Jacobian at wrt's value.
  ///
  /// @return The Jacobian at wrt's value.
  const Eigen::SparseMatrix<Scalar>& value() {
    if (m_nonlinear_tape.entries().empty()) {
      return m_J;
    }

    m_nonlinear_tape.update_values();
    m_nonlinear_tape.replay();
    detail::copy_slots(m_J, m_nonlinear_slot_map, m_nonlinear_tape.adjoints());

    return m_J;
  }

 private:
  RealVector<Scalar> m_expressions;
  RealVector<Scalar> m_wrt;

  /// Tape for linear and parameter rows with constant gradients, which are
  /// computed once on construction
  detail::AdjointTape<Scalar> m_linear_tape;

  /// Tape for quadratic or nonlinear rows and lower-order rows with gradients
  /// that depend on parameters, which are computed in value()
  detail::AdjointTape<Scalar> m_nonlinear_tape;

  gch::small_vector<detail::SlotMapEntry> m_linear_slot_map;
  gch::small_vector<detail::SlotMapEntry> m_nonlinear_slot_map;

  Eigen::SparseMatrix<Scalar> m_J{m_expressions.rows(), m_wrt.rows()};
};

// @cond Suppress Doxygen
template <SleipnirType Expressions, SleipnirType Wrt>
Jacobian(Expressions, Wrt) -> Jacobian<typename Expressions::Scalar>;

extern template class EXPORT_TEMPLATE_DECLARE(SLEIPNIR_DLLEXPORT)
Jacobian<double>;
// @endcond

}  // namespace slp
