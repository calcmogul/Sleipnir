// Copyright (c) Sleipnir contributors

#pragma once

#include <nanobind/nanobind.h>

#include "docstrings.hpp"
#include "real_scalar.hpp"

namespace nb = nanobind;

namespace slp {

/// Bind comparison operators between a real autodiff type and Python real
/// numbers.
///
/// RealScalar rejects complex NumPy scalars, so comparing with one behaves like
/// comparing with a Python complex instead of comparing with its real part.
/// Python calls the reflected operator when a real number is on the left (e.g.,
/// 2.0 < x calls x > 2.0), so only the operators with the real number on the
/// right are bound.
///
/// @tparam T The real autodiff type.
/// @tparam Options nanobind class options.
/// @param cls The class.
template <typename T, typename... Options>
void def_real_scalar_comparisons(nb::class_<T, Options...>& cls) {
  using namespace nb::literals;

  cls.def(
      "__eq__", [](const T& lhs, RealScalar rhs) { return lhs == rhs.value; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, eq, 13));
  cls.def(
      "__lt__", [](const T& lhs, RealScalar rhs) { return lhs < rhs.value; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, lt));
  cls.def(
      "__le__", [](const T& lhs, RealScalar rhs) { return lhs <= rhs.value; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, le));
  cls.def(
      "__gt__", [](const T& lhs, RealScalar rhs) { return lhs > rhs.value; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, gt));
  cls.def(
      "__ge__", [](const T& lhs, RealScalar rhs) { return lhs >= rhs.value; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, ge));
}

}  // namespace slp
