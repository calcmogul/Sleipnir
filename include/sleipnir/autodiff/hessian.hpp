// Copyright (c) Sleipnir contributors

#pragma once

#include <algorithm>
#include <utility>

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <gch/small_vector.hpp>

#include "sleipnir/autodiff/detail/adjoint_tape.hpp"
#include "sleipnir/autodiff/detail/edge_pushing_program.hpp"
#include "sleipnir/autodiff/detail/expression.hpp"
#include "sleipnir/autodiff/detail/expression_graph.hpp"
#include "sleipnir/autodiff/expression_type.hpp"
#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/util/assert.hpp"
#include "sleipnir/util/concepts.hpp"
#include "sleipnir/util/detail/empty.hpp"
#include "sleipnir/util/symbol_exports.hpp"

namespace slp {

/// This class calculates the Hessian of an expression with respect to a vector
/// of variables.
///
/// The Hessian is computed with edge pushing. The pushes are recorded once on
/// construction, then replayed with new values on each call to value() (see
/// detail::EdgePushingProgram) if the expression is nonlinear or its
/// quadratic coefficients depend on parameters.
///
/// @tparam Scalar Scalar type.
/// @tparam UpLo Which part of the Hessian to compute (Lower or Lower | Upper).
///     Default is Lower | Upper.
template <typename Scalar, int UpLo>
  requires(UpLo == Eigen::Lower) || (UpLo == (Eigen::Lower | Eigen::Upper))
class Hessian {
 public:
  /// Constructs a Hessian object.
  ///
  /// @param expression Expression of which to compute the Hessian.
  /// @param wrt Variable with respect to which to compute the Hessian.
  Hessian(Real<Scalar> expression, Real<Scalar> wrt)
      : Hessian{std::move(expression), RealVector<Scalar>{std::move(wrt)}} {}

  /// Constructs a Hessian object.
  ///
  /// @param expression Expression of which to compute the Hessian.
  /// @param wrt Vector of variables with respect to which to compute the
  ///     Hessian.
  Hessian(Real<Scalar> expression, SleipnirRealVectorLike<Scalar> auto wrt)
      : m_expression{std::move(expression)}, m_wrt{std::move(wrt)} {
    gch::small_vector<detail::Expression<Scalar>*> roots{
        m_expression.expr.get()};
    gch::small_vector<detail::Expression<Scalar>*> wrt_exprs;
    for (auto& elem : m_wrt) {
      wrt_exprs.emplace_back(elem.expr.get());
    }
    m_tape = detail::AdjointTape<Scalar>{roots, wrt_exprs, 2};

    slp_assert(m_tape.nodes().empty() ||
               m_tape.top_list()[m_tape.nodes()[0].idx] ==
                   m_expression.expr.get());
    m_program = detail::EdgePushingProgram<Scalar, UpLo>{m_tape, m_wrt.rows()};

    const bool wrt_has_parameter =
        std::ranges::any_of(m_wrt, [](const auto& elem) {
          return elem.type() == ExpressionType::PARAMETER;
        });
    m_is_constant = detail::has_constant_hessian(
        detail::topological_sort(m_expression.expr), wrt_has_parameter);
    if (m_is_constant) {
      m_tape.template update_values<2>();
      m_program.compute(m_tape);
    }
  }

  /// Returns the Hessian as an autodiff expression.
  ///
  /// Use it to build costs and constraints that contain derivatives. To get
  /// numbers, use value() instead.
  ///
  /// @return The Hessian.
  RealMatrix<Scalar> expression() const {
    RealMatrix<Scalar> result{detail::empty, m_wrt.rows(), m_wrt.rows()};

    // The program's nonzeros are laid out like value()'s
    auto values = m_program.symbolic_values(m_tape);
    const auto& pattern = m_program.value();
    slp_assert(pattern.isCompressed());
    for (int col = 0; col < pattern.outerSize(); ++col) {
      for (int idx = pattern.outerIndexPtr()[col];
           idx < pattern.outerIndexPtr()[col + 1]; ++idx) {
        result[pattern.innerIndexPtr()[idx], col] =
            Real{std::move(values[idx])};
      }
    }

    // The program only has entries that aren't structurally zero
    for (int row = 0; row < m_wrt.rows(); ++row) {
      const int num_cols = UpLo == Eigen::Lower ? row + 1 : m_wrt.rows();
      for (int col = 0; col < num_cols; ++col) {
        if (result[row, col].expr == nullptr) {
          result[row, col] = Real{Scalar(0)};
        }
      }
    }

    return result;
  }

  /// Evaluates the Hessian at wrt's value.
  ///
  /// @return The Hessian at wrt's value.
  const Eigen::SparseMatrix<Scalar>& value() {
    if (!m_is_constant) {
      m_tape.template update_values<2>();
      m_program.compute(m_tape);
    }

    return m_program.value();
  }

 private:
  Real<Scalar> m_expression;
  RealVector<Scalar> m_wrt;

  detail::AdjointTape<Scalar> m_tape;
  detail::EdgePushingProgram<Scalar, UpLo> m_program;

  /// Whether the Hessian is the same at every value of wrt and the parameters
  bool m_is_constant;
};

// @cond Suppress Doxygen
extern template class EXPORT_TEMPLATE_DECLARE(SLEIPNIR_DLLEXPORT)
Hessian<double, Eigen::Lower | Eigen::Upper>;
// @endcond

}  // namespace slp
