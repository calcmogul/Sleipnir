// Copyright (c) Sleipnir contributors

#include <array>

#include <Eigen/Core>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <sleipnir/autodiff/detail/value_tape.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/util/detail/pool.hpp>
#include <sleipnir/util/detail/scope_exit.hpp>

#include "catch_string_converters.hpp"
#include "scalar_types.hpp"

TEMPLATE_TEST_CASE("ValueTape - Shared nodes and mixed roots", "[ValueTape]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::detail::scope_exit exit{
      [] { CHECK(slp::detail::global_pool_resource().blocks_in_use() == 0u); }};

  slp::Real<T> x;
  slp::Real<T> y;
  x.set_value(T(2));
  y.set_value(T(3));

  // a is shared by b and c, and a and b are also roots that c depends on
  slp::Real a = x * y;
  slp::Real b = a + x * x;
  slp::Real c = a * b - y;
  slp::Real<T> k{T(5)};

  // Roots include a duplicate, a leaf, and a constant
  std::array roots{c, a, b, c, x, k};
  slp::detail::ValueTape<T> tape{roots};

  // a = xy = 2(3) = 6
  // b = a + x² = 6 + 2² = 10
  // c = ab − y = 6(10) − 3 = 57
  //
  // roots = {c, a, b, c, x, k}
  //       = {57, 6, 10, 57, 2, 5}
  CHECK(tape.value() ==
        Eigen::Vector<T, 6>{{T(57), T(6), T(10), T(57), T(2), T(5)}});

  x.set_value(T(-1));
  y.set_value(T(4));

  // a = xy = −1(4) = −4
  // b = a + x² = −4 + (−1)² = −3
  // c = ab − y = −4(−3) − 4 = 8
  //
  // roots = {c, a, b, c, x, k}
  //       = {8, −4, −3, 8, −1, 5}
  CHECK(tape.value() ==
        Eigen::Vector<T, 6>{{T(8), T(-4), T(-3), T(8), T(-1), T(5)}});
}

TEMPLATE_TEST_CASE("ValueTape - evaluate()", "[ValueTape]", SCALAR_TYPES) {
  using T = TestType;

  slp::detail::scope_exit exit{
      [] { CHECK(slp::detail::global_pool_resource().blocks_in_use() == 0u); }};

  slp::Real<T> x;
  slp::Real<T> y;
  x.set_value(T(2));
  y.set_value(T(3));

  // Only leaves
  std::array leaves{x, y, slp::Real<T>{T(5)}};
  CHECK(slp::detail::ValueTape<T>::evaluate(leaves) ==
        Eigen::Vector<T, 3>{{T(2), T(3), T(5)}});

  // Leaves and an expression
  std::array mixed{x, slp::Real{x * y}, y};
  CHECK(slp::detail::ValueTape<T>::evaluate(mixed) ==
        Eigen::Vector<T, 3>{{T(2), T(6), T(3)}});
}
