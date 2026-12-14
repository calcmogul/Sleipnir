// Copyright (c) Sleipnir contributors

#pragma once

#include <algorithm>
#include <concepts>
#include <iterator>
#include <ranges>

#include <Eigen/Core>
#include <gch/small_vector.hpp>

#include "sleipnir/autodiff/detail/expression.hpp"
#include "sleipnir/autodiff/detail/expression_tape.hpp"
#include "sleipnir/autodiff/real.hpp"

namespace slp::detail {

/// Evaluates the values of several variables.
///
/// This is faster than calling Real::value() on each variable when the values
/// are needed repeatedly.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class ValueTape {
 public:
  /// Constructs a ValueTape.
  ///
  /// The variables's expression graphs must outlive the ValueTape, and their
  /// structure must not change while it's in use.
  ///
  /// @param variables The variables whose values to evaluate.
  explicit ValueTape(const std::ranges::input_range auto& variables) {
    gch::small_vector<Expression<Scalar>*> roots;
    for (const auto& variable : variables) {
      roots.emplace_back(variable.expr.get());
    }
    m_tape = ExpressionTape<Scalar>{roots, 0};
    m_values.resize(roots.size());
  }

  /// Evaluates the variables's values from the current values of the leaves
  /// they depend on.
  ///
  /// @return The variables's values.
  const Eigen::Vector<Scalar, Eigen::Dynamic>& value() {
    m_tape.template update_values<0>();

    for (int i = 0; i < m_values.rows(); ++i) {
      m_values[i] = m_tape.root_value(i);
    }
    return m_values;
  }

  /// Evaluates several variables's values once.
  ///
  /// @param variables The variables whose values to evaluate.
  /// @return The variables's values.
  static Eigen::Vector<Scalar, Eigen::Dynamic> evaluate(
      const std::ranges::forward_range auto& variables) {
    // Leaves's values are already up to date, so they don't need a tape
    if (std::ranges::all_of(variables, [](const auto& variable) {
          return variable.expr->is_leaf;
        })) {
      Eigen::Vector<Scalar, Eigen::Dynamic> values{
          std::ranges::distance(variables)};
      std::ranges::transform(
          variables, values.begin(),
          [](const auto& variable) { return variable.expr->val; });
      return values;
    }

    return ValueTape{variables}.value();
  }

 private:
  ExpressionTape<Scalar> m_tape;
  Eigen::Vector<Scalar, Eigen::Dynamic> m_values;
};

/// Evaluates a matrix's elements with one tape, so nodes shared between
/// elements are evaluated once.
///
/// @tparam Matrix Matrix type.
/// @param matrix A matrix of Real or Complex elements.
/// @return The elements's values.
template <typename Matrix>
auto matrix_value(const Matrix& matrix) {
  using Scalar = typename Matrix::Scalar;
  using ElementValue = typename Matrix::ElementValue;

  Eigen::MatrixX<ElementValue> result{matrix.rows(), matrix.cols()};

  if constexpr (std::same_as<ElementValue, Scalar>) {
    const auto values = ValueTape<Scalar>::evaluate(matrix);
    for (int row = 0, i = 0; row < matrix.rows(); ++row) {
      for (int col = 0; col < matrix.cols(); ++col, ++i) {
        result[row, col] = values[i];
      }
    }
  } else {
    gch::small_vector<Real<Scalar>> parts;
    parts.reserve(2 * matrix.rows() * matrix.cols());
    for (const auto& element : matrix) {
      parts.emplace_back(element.real());
      parts.emplace_back(element.imag());
    }

    const auto values = ValueTape<Scalar>::evaluate(parts);
    for (int row = 0, i = 0; row < matrix.rows(); ++row) {
      for (int col = 0; col < matrix.cols(); ++col, i += 2) {
        result[row, col] = ElementValue{values[i], values[i + 1]};
      }
    }
  }

  return result;
}

}  // namespace slp::detail
