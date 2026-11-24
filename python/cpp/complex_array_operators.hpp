// Copyright (c) Sleipnir contributors

#pragma once

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>

#include <functional>

#include <Eigen/Core>
#include <sleipnir/autodiff/matrix.hpp>

#include "docstrings.hpp"

namespace nb = nanobind;

namespace slp {

/// Bind arithmetic and equality operators between a real autodiff matrix type
/// and complex NumPy arrays, which return a ComplexMatrix and equality
/// constraints respectively.
///
/// @tparam T The real autodiff matrix type.
/// @tparam Options nanobind class options.
/// @param cls The class.
template <typename T, typename... Options>
void def_complex_array_operators(nb::class_<T, Options...>& cls) {
  using namespace nb::literals;

  using Z = Eigen::MatrixXcd;

  cls.def(
      "__add__", [](const T& lhs, Z rhs) { return lhs + rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, add, 5));
  cls.def(
      "__radd__", [](const T& rhs, Z lhs) { return lhs + rhs; },
      nb::is_operator(), "lhs"_a, DOC(slp, operator, add, 5));
  cls.def(
      "__sub__", [](const T& lhs, Z rhs) { return lhs - rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, sub, 5));
  cls.def(
      "__rsub__", [](const T& rhs, Z lhs) { return lhs - rhs; },
      nb::is_operator(), "lhs"_a, DOC(slp, operator, sub, 5));
  cls.def(
      "__mul__",
      [](const T& lhs, Z rhs) {
        return cwise_transform(lhs, rhs, std::multiplies{});
      },
      nb::is_operator(), "rhs"_a);
  cls.def(
      "__matmul__", [](const T& lhs, Z rhs) { return lhs * rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 4));
  cls.def(
      "__rmul__",
      [](const T& rhs, Z lhs) {
        return cwise_transform(lhs, rhs, std::multiplies{});
      },
      nb::is_operator(), "lhs"_a);
  cls.def(
      "__rmatmul__", [](const T& rhs, Z lhs) { return lhs * rhs; },
      nb::is_operator(), "lhs"_a, DOC(slp, operator, mul, 4));
  cls.def(
      "__eq__", [](const T& lhs, Z rhs) { return lhs == rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, eq, 8));
}

}  // namespace slp
