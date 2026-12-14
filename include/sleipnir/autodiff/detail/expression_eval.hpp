// Copyright (c) Sleipnir contributors

#pragma once

#include <array>
#include <cstddef>
#include <utility>

#include "sleipnir/autodiff/detail/expression.hpp"

// Evaluates a non-leaf expression's value through its derived expression
// type's eval().

namespace slp::detail {

/// Returns a derived expression type's value at the given argument values.
///
/// Most derived expression types compute their value with a static function.
/// The expression is only used by ones whose value depends on its state.
///
/// @tparam T Derived expression type.
/// @tparam Scalar Scalar type.
/// @param expr The expression.
/// @param x The argument values in visit_args() order.
/// @return The expression's value.
template <typename T, typename Scalar>
Scalar op_value([[maybe_unused]] const Expression<Scalar>& expr,
                const std::array<Scalar, T::NUM_ARGS>& x) {
  return [&]<size_t... Is>(std::index_sequence<Is...>) {
    if constexpr (requires { T::eval(x[Is]...); }) {
      return T::eval(x[Is]...);
    } else {
      return static_cast<const T&>(expr).eval(x[Is]...);
    }
  }(std::make_index_sequence<T::NUM_ARGS>{});
}

}  // namespace slp::detail
