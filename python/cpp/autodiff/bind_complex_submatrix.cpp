// Copyright (c) Sleipnir contributors

#include <nanobind/eigen/dense.h>
#include <nanobind/eigen/sparse.h>
#include <nanobind/make_iterator.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/tuple.h>

#include <complex>
#include <concepts>
#include <format>
#include <functional>
#include <tuple>

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <sleipnir/autodiff/complex.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/slice.hpp>
#include <sleipnir/autodiff/submatrix.hpp>

#include "array_ufunc.hpp"
#include "complex_cwise_map.hpp"
#include "complex_scalar.hpp"
#include "docstrings.hpp"
#include "element_index.hpp"
#include "for_each_type.hpp"
#include "real_scalar.hpp"
#include "slice_tuple.hpp"
#include "submatrix_assign.hpp"

namespace nb = nanobind;

namespace slp {

void bind_complex_submatrix(nb::module_& autodiff,
                            nb::class_<Submatrix<ComplexMatrix<double>>>& cls) {
  using namespace nb::literals;

  using C = Complex<double>;
  using M = ComplexMatrix<double>;
  using S = Submatrix<M>;
  using V = Real<double>;
  using RM = RealMatrix<double>;
  using RS = Submatrix<RM>;

  // Eigen matrix operands. Real NumPy arrays of any dtype convert to DenseReal,
  // and complex arrays convert to DenseComplex.
  using DenseReal = Eigen::MatrixXd;
  using DenseComplex = Eigen::MatrixXcd;
  using SparseReal = const Eigen::SparseMatrix<double>&;
  using SparseComplex = const Eigen::SparseMatrix<std::complex<double>>&;

  cls.def(
      "set_value",
      [](S& self, const std::complex<double>& value) { self.set_value(value); },
      "value"_a, DOC(slp, Submatrix, set_value));
  cls.def(
      "set_value", [](S& self, DenseReal values) { self.set_value(values); },
      "values"_a, DOC(slp, Submatrix, set_value, 2));
  cls.def(
      "set_value", [](S& self, DenseComplex values) { self.set_value(values); },
      "values"_a, DOC(slp, Submatrix, set_value, 2));
  cls.def(
      "__setitem__",
      [](S& self, int row, const C& value) {
        row = element_index(self, row);
        return self[row] = value;
      },
      "row"_a, "value"_a);
  cls.def(
      "__setitem__",
      [](S& self, SliceTuple slices, nb::object value) {
        if (slices.size() != 2) {
          throw nb::index_error(
              std::format("Expected 2 slices, got {}.", slices.size()).c_str());
        }

        auto row_slice = to_slice(slices[0], self.rows());
        auto col_slice = to_slice(slices[1], self.cols());

        assign(self[row_slice, col_slice], value, "ComplexSubmatrix");
      },
      "slices"_a, "value"_a);
  cls.def(
      "__getitem__",
      [](S& self, int row) -> C& {
        row = element_index(self, row);
        return self[row];
      },
      nb::keep_alive<0, 1>(), "row"_a, DOC(slp, Submatrix, operator, array, 3));
  cls.def(
      "__getitem__",
      [](S& self, std::tuple<int, int> slices) -> C& {
        auto [row, col] = element_index(self, slices);
        return self[row, col];
      },
      nb::rv_policy::reference_internal, "slices"_a,
      DOC(slp, Submatrix, operator, array));
  cls.def(
      "__getitem__",
      [](S& self, SliceTuple slices) -> S {
        if (slices.size() != 2) {
          throw nb::index_error(
              std::format("Expected 2 slices, got {}.", slices.size()).c_str());
        }

        auto row_slice = to_slice(slices[0], self.rows());
        auto col_slice = to_slice(slices[1], self.cols());

        return self[row_slice, col_slice];
      },
      nb::keep_alive<0, 1>(), "slices"_a,
      DOC(slp, Submatrix, operator, array, 7));
  // Python has no row and column vector types, so these return dynamic blocks
  cls.def(
      "row",
      [](S& self, int row) { return self.block(row, 0, 1, self.cols()); },
      "row"_a, nb::keep_alive<0, 1>(), DOC(slp, Submatrix, row));
  cls.def(
      "col",
      [](S& self, int col) { return self.block(0, col, self.rows(), 1); },
      "col"_a, nb::keep_alive<0, 1>(), DOC(slp, Submatrix, col));

  // ComplexSubmatrix-matrix products. Products with a ComplexMatrix on the left
  // are bound on ComplexMatrix.
  for_each_type<const S&, const RM&, const RS&>([&]<typename T> {
    cls.def(
        "__mul__",
        [](const S& lhs, T rhs) {
          return cwise_transform(lhs, rhs, std::multiplies{});
        },
        nb::is_operator(), "rhs"_a);
    cls.def(
        "__matmul__", [](const S& lhs, T rhs) { return lhs * rhs; },
        nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 6));
  });
  for_each_type<const RM&, const RS&>([&]<typename T> {
    cls.def(
        "__rmul__",
        [](const S& rhs, T lhs) {
          return cwise_transform(lhs, rhs, std::multiplies{});
        },
        nb::is_operator(), "lhs"_a);
    cls.def(
        "__rmatmul__", [](const S& rhs, T lhs) { return lhs * rhs; },
        nb::is_operator(), "lhs"_a, DOC(slp, operator, mul, 6));
  });

  // ComplexSubmatrix products with NumPy arrays. These are also handled by
  // __array_ufunc__ below, but type checkers only see these overloads.
  for_each_type<DenseReal, DenseComplex>([&]<typename T> {
    cls.def(
        "__mul__",
        [](const S& lhs, T rhs) {
          return cwise_transform(lhs, rhs, std::multiplies{});
        },
        nb::is_operator(), "rhs"_a);
    cls.def(
        "__matmul__", [](const S& lhs, T rhs) { return lhs * rhs; },
        nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 6));
    cls.def(
        "__rmul__",
        [](const S& rhs, T lhs) {
          return cwise_transform(lhs, rhs, std::multiplies{});
        },
        nb::is_operator(), "lhs"_a);
    cls.def(
        "__rmatmul__", [](const S& rhs, T lhs) { return lhs * rhs; },
        nb::is_operator(), "lhs"_a, DOC(slp, operator, mul, 6));
  });

  // NumPy ufuncs with a ComplexSubmatrix operand call its operators and
  // autodiff functions
  def_array_ufunc(cls, autodiff);

  // Elementwise addition and subtraction with matrices
  for_each_type<const S&, const M&, const RM&, const RS&, DenseReal,
                DenseComplex>([&]<typename T> {
    cls.def(
        "__add__", [](const S& lhs, T rhs) { return lhs + rhs; },
        nb::is_operator(), "rhs"_a, DOC(slp, operator, add, 5));
    cls.def(
        "__sub__", [](const S& lhs, T rhs) { return lhs - rhs; },
        nb::is_operator(), "rhs"_a, DOC(slp, operator, sub, 5));
    if constexpr (!std::same_as<T, const S&>) {
      cls.def(
          "__radd__", [](const S& rhs, T lhs) { return lhs + rhs; },
          nb::is_operator(), "lhs"_a, DOC(slp, operator, add, 5));
      cls.def(
          "__rsub__", [](const S& rhs, T lhs) { return lhs - rhs; },
          nb::is_operator(), "lhs"_a, DOC(slp, operator, sub, 5));
    }
  });
  cls.def(
      "__pos__", [](const S& self) { return +self; },
      DOC(slp, operator, add, 3));
  cls.def(
      "__neg__", [](const S& self) { return -self; },
      DOC(slp, operator, sub, 3));

  // ComplexSubmatrix-scalar/scalar-matrix operations. ComplexScalar comes first
  // so that nanobind's second overload pass converts complex NumPy scalars
  // directly instead of implicitly converting them to Complex.
  for_each_type<ComplexScalar, RealScalar, const V&, const C&>([&]<typename T> {
    cls.def(
        "__mul__", [](const S& lhs, T rhs) { return lhs * unwrap_scalar(rhs); },
        nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 9));
    cls.def(
        "__rmul__",
        [](const S& rhs, T lhs) { return unwrap_scalar(lhs) * rhs; },
        nb::is_operator(), "lhs"_a, DOC(slp, operator, mul, 10));
    cls.def(
        "__truediv__",
        [](const S& lhs, T rhs) { return lhs / unwrap_scalar(rhs); },
        nb::is_operator(), "rhs"_a, DOC(slp, operator, div, 5));
    cls.def(
        "__itruediv__",
        [](S& lhs, T rhs) -> S& { return lhs /= unwrap_scalar(rhs); },
        nb::is_operator(), nb::rv_policy::move, "rhs"_a,
        DOC(slp, Submatrix, operator, idiv));

    // Matrix-scalar addition and subtraction require a 1x1 matrix
    cls.def(
        "__add__",
        [](const S& lhs, T rhs) { return C{lhs} + unwrap_scalar(rhs); },
        nb::is_operator(), "rhs"_a);
    cls.def(
        "__radd__",
        [](const S& rhs, T lhs) { return unwrap_scalar(lhs) + C{rhs}; },
        nb::is_operator(), "lhs"_a);
    cls.def(
        "__sub__",
        [](const S& lhs, T rhs) { return C{lhs} - unwrap_scalar(rhs); },
        nb::is_operator(), "rhs"_a);
    cls.def(
        "__rsub__",
        [](const S& rhs, T lhs) { return unwrap_scalar(lhs) - C{rhs}; },
        nb::is_operator(), "lhs"_a);
  });

  cls.def(
      "__pow__",
      [](const S& self, int power) {
        return self.cwise_transform(
            [=](const auto& elem) { return pow(elem, power); });
      },
      nb::is_operator(), "power"_a);

  cls.def_prop_ro("T", &S::T, DOC(slp, Submatrix, T));
  cls.def_prop_ro("H", &S::H, DOC(slp, Submatrix, H));
  cls.def("conj", &S::conj, DOC(slp, Submatrix, conj));
  cls.def("real", &S::real, DOC(slp, Submatrix, real));
  cls.def("imag", &S::imag, DOC(slp, Submatrix, imag));
  cls.def("trace", &S::trace, DOC(slp, Submatrix, trace));
  cls.def("squared_norm", &S::squared_norm, DOC(slp, Submatrix, squared_norm));
  cls.def("norm", &S::norm, DOC(slp, Submatrix, norm));
  cls.def(
      "dot",
      [](const S& self, const ComplexMatrix<double>& other) {
        return ComplexVector<double>{self}.dot(other);
      },
      "other"_a, DOC(slp, Submatrix, dot));
  cls.def(
      "dot",
      [](const S& self, const Eigen::MatrixXcd& other) {
        return ComplexVector<double>{self}.dot(ComplexMatrix<double>{other});
      },
      "other"_a, DOC(slp, Submatrix, dot));
  cls.def("rows", &S::rows, DOC(slp, Submatrix, rows));
  cls.def("cols", &S::cols, DOC(slp, Submatrix, cols));
  cls.def_prop_ro("shape", [](const S& self) {
    return nb::make_tuple(self.rows(), self.cols());
  });
  cls.def("value", nb::overload_cast<int, int>(&S::value), "row"_a, "col"_a,
          DOC(slp, Submatrix, value));
  cls.def("value", nb::overload_cast<int>(&S::value), "index"_a,
          DOC(slp, Submatrix, value, 2));
  cls.def("value", nb::overload_cast<>(&S::value),
          DOC(slp, Submatrix, value, 3));
  def_complex_cwise_map(cls, DOC(slp, Submatrix, cwise_transform));
  cls.def("exp", &S::exp, DOC(slp, Submatrix, exp));

  // Comparison operators
  for_each_type<ComplexScalar, RealScalar, const V&, const C&>([&]<typename T> {
    cls.def(
        "__eq__", [](const S& lhs, T rhs) { return lhs == unwrap_scalar(rhs); },
        nb::is_operator(), "rhs"_a, DOC(slp, operator, eq, 9));
  });
  for_each_type<const M&, const S&, const RM&, const RS&, DenseReal,
                DenseComplex>([&]<typename T> {
    cls.def(
        "__eq__", [](const S& lhs, T rhs) { return lhs == rhs; },
        nb::is_operator(), "rhs"_a, DOC(slp, operator, eq, 8));
  });

  cls.def("__len__", &S::rows, DOC(slp, Submatrix, rows));

  cls.def(
      "__iter__",
      [](S& self) {
        return nb::make_iterator(nb::type<S>(), "value_iterator", self.begin(),
                                 self.end());
      },
      nb::keep_alive<0, 1>());

  // ComplexSubmatrix multiplication with SciPy sparse matrices on the right.
  // These come after every other overload because the sparse caster converts
  // scalars to 1x1 matrices. SciPy sparse matrices on the left don't defer to
  // reflected operators.
  for_each_type<SparseReal, SparseComplex>([&]<typename T> {
    cls.def(
        "__matmul__", [](const S& lhs, T rhs) { return lhs * rhs; },
        nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 6));
  });
}

}  // namespace slp
