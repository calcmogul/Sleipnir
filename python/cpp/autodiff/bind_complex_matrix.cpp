// Copyright (c) Sleipnir contributors

#include <nanobind/eigen/dense.h>
#include <nanobind/make_iterator.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/tuple.h>

#include <complex>
#include <concepts>
#include <format>
#include <functional>
#include <tuple>

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <gch/small_vector.hpp>
#include <sleipnir/autodiff/complex.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/slice.hpp>
#include <sleipnir/autodiff/submatrix.hpp>
#include <sleipnir/util/concepts.hpp>

#include "array_ufunc.hpp"
#include "complex_cwise_map.hpp"
#include "complex_scalar.hpp"
#include "docstrings.hpp"
#include "element_index.hpp"
#include "for_each_type.hpp"
#include "real_scalar.hpp"
#include "scipy_sparse_matrix.hpp"
#include "slice_tuple.hpp"
#include "small_vector_caster.hpp"
#include "submatrix_assign.hpp"
#include "try_cast.hpp"

namespace nb = nanobind;

namespace slp {

void bind_complex_matrix(nb::module_& autodiff,
                         nb::class_<ComplexMatrix<double>>& cls) {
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
  using SparseReal = const SciPySparseMatrix<double>&;
  using SparseComplex = const SciPySparseMatrix<std::complex<double>>&;

  cls.def(nb::init<>(), DOC(slp, Matrix, Matrix));
  cls.def(
      "__init__", [](M* self, int rows) { new (self) M{rows, 1}; }, "rows"_a,
      DOC(slp, Matrix, Matrix, 2));
  cls.def(nb::init<int, int>(), "rows"_a, "cols"_a,
          DOC(slp, Matrix, Matrix, 4));
  cls.def(nb::init<const gch::small_vector<gch::small_vector<C>>&>(), "list"_a,
          DOC(slp, Matrix, Matrix, 8));
  cls.def(
      nb::init<
          const gch::small_vector<gch::small_vector<std::complex<double>>>&>(),
      "list"_a, DOC(slp, Matrix, Matrix, 7));
  cls.def(nb::init<DenseReal>(), "values"_a, DOC(slp, Matrix, Matrix, 13));
  cls.def(nb::init<DenseComplex>(), "values"_a, DOC(slp, Matrix, Matrix, 12));
  cls.def(nb::init<const C&>(), "variable"_a, DOC(slp, Matrix, Matrix, 14));
  cls.def(nb::init<const S&>(), "values"_a, DOC(slp, Matrix, Matrix, 16));
  cls.def(nb::init<const RM&>(), "values"_a, DOC(slp, Matrix, Matrix, 13));
  cls.def(nb::init<const RM&, const RM&>(), "real"_a, "imag"_a,
          DOC(slp, Matrix, Matrix, 11));
  cls.def(
      "set_value", [](M& self, DenseReal values) { self.set_value(values); },
      "values"_a, DOC(slp, Matrix, set_value));
  cls.def(
      "set_value", [](M& self, DenseComplex values) { self.set_value(values); },
      "values"_a, DOC(slp, Matrix, set_value));
  cls.def(
      "__setitem__",
      [](M& self, int row, const C& value) {
        row = element_index(self, row);
        return self[row] = value;
      },
      "row"_a, "value"_a);
  cls.def(
      "__setitem__",
      [](M& self, SliceTuple slices, nb::object value) {
        if (slices.size() != 2) {
          throw nb::index_error(
              std::format("Expected 2 slices, got {}.", slices.size()).c_str());
        }

        auto row_slice = to_slice(slices[0], self.rows());
        auto col_slice = to_slice(slices[1], self.cols());

        assign(self[row_slice, col_slice], value, "ComplexMatrix");
      },
      "slices"_a, "value"_a);
  cls.def(
      "__getitem__",
      [](M& self, int row) -> C& {
        row = element_index(self, row);
        return self[row];
      },
      nb::keep_alive<0, 1>(), "row"_a, DOC(slp, Matrix, operator, array, 3));
  cls.def(
      "__getitem__",
      [](M& self, std::tuple<int, int> slices) -> C& {
        auto [row, col] = element_index(self, slices);
        return self[row, col];
      },
      nb::rv_policy::reference_internal, "slices"_a,
      DOC(slp, Matrix, operator, array));
  cls.def(
      "__getitem__",
      [](M& self, SliceTuple slices) -> S {
        if (slices.size() != 2) {
          throw nb::index_error(
              std::format("Expected 2 slices, got {}.", slices.size()).c_str());
        }

        auto row_slice = to_slice(slices[0], self.rows());
        auto col_slice = to_slice(slices[1], self.cols());

        return self[row_slice, col_slice];
      },
      nb::keep_alive<0, 1>(), "slices"_a, DOC(slp, Matrix, operator, array, 7));
  // Python has no row and column vector types, so these return dynamic blocks
  cls.def(
      "row",
      [](M& self, int row) { return self.block(row, 0, 1, self.cols()); },
      "row"_a, nb::keep_alive<0, 1>(), DOC(slp, Matrix, row));
  cls.def(
      "col",
      [](M& self, int col) { return self.block(0, col, self.rows(), 1); },
      "col"_a, nb::keep_alive<0, 1>(), DOC(slp, Matrix, col));

  // ComplexMatrix-matrix products. Products with a ComplexSubmatrix on the left
  // are bound on ComplexSubmatrix.
  for_each_type<const M&, const S&, const RM&, const RS&>([&]<typename T> {
    cls.def(
        "__mul__",
        [](const M& lhs, T rhs) {
          return cwise_transform(lhs, rhs, std::multiplies{});
        },
        nb::is_operator(), "rhs"_a);
    cls.def(
        "__matmul__", [](const M& lhs, T rhs) { return lhs * rhs; },
        nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 4));
  });
  for_each_type<const S&, const RM&, const RS&>([&]<typename T> {
    cls.def(
        "__rmul__",
        [](const M& rhs, T lhs) {
          return cwise_transform(lhs, rhs, std::multiplies{});
        },
        nb::is_operator(), "lhs"_a);
    cls.def(
        "__rmatmul__", [](const M& rhs, T lhs) { return lhs * rhs; },
        nb::is_operator(), "lhs"_a, DOC(slp, operator, mul, 4));
  });

  // ComplexMatrix products with NumPy arrays. These are also handled by
  // __array_ufunc__ below, but type checkers only see these overloads.
  for_each_type<DenseReal, DenseComplex>([&]<typename T> {
    cls.def(
        "__mul__",
        [](const M& lhs, T rhs) {
          return cwise_transform(lhs, rhs, std::multiplies{});
        },
        nb::is_operator(), "rhs"_a);
    cls.def(
        "__matmul__", [](const M& lhs, T rhs) { return lhs * rhs; },
        nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 4));
    cls.def(
        "__rmul__",
        [](const M& rhs, T lhs) {
          return cwise_transform(lhs, rhs, std::multiplies{});
        },
        nb::is_operator(), "lhs"_a);
    cls.def(
        "__rmatmul__", [](const M& rhs, T lhs) { return lhs * rhs; },
        nb::is_operator(), "lhs"_a, DOC(slp, operator, mul, 4));
  });

  // NumPy ufuncs with a ComplexMatrix operand call its operators and autodiff
  // functions
  def_array_ufunc(cls, autodiff);

  // Elementwise addition and subtraction with matrices
  for_each_type<const M&, const S&, const RM&, const RS&, DenseReal,
                DenseComplex>([&]<typename T> {
    cls.def(
        "__add__", [](const M& lhs, T rhs) { return lhs + rhs; },
        nb::is_operator(), "rhs"_a, DOC(slp, operator, add, 5));
    cls.def(
        "__sub__", [](const M& lhs, T rhs) { return lhs - rhs; },
        nb::is_operator(), "rhs"_a, DOC(slp, operator, sub, 5));
    if constexpr (!std::same_as<T, const M&>) {
      cls.def(
          "__radd__", [](const M& rhs, T lhs) { return lhs + rhs; },
          nb::is_operator(), "lhs"_a, DOC(slp, operator, add, 5));
      cls.def(
          "__rsub__", [](const M& rhs, T lhs) { return lhs - rhs; },
          nb::is_operator(), "lhs"_a, DOC(slp, operator, sub, 5));
    }
  });
  cls.def(
      "__pos__", [](const M& self) { return +self; },
      DOC(slp, operator, add, 3));
  cls.def(
      "__neg__", [](const M& self) { return -self; },
      DOC(slp, operator, sub, 3));

  // ComplexMatrix-scalar/scalar-matrix operations. ComplexScalar comes first
  // so that nanobind's second overload pass converts complex NumPy scalars
  // directly instead of implicitly converting them to Complex.
  for_each_type<ComplexScalar, RealScalar, const V&, const C&>([&]<typename T> {
    cls.def(
        "__mul__", [](const M& lhs, T rhs) { return lhs * unwrap_scalar(rhs); },
        nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 8));
    cls.def(
        "__rmul__",
        [](const M& rhs, T lhs) { return unwrap_scalar(lhs) * rhs; },
        nb::is_operator(), "lhs"_a, DOC(slp, operator, mul, 9));
    cls.def(
        "__truediv__",
        [](const M& lhs, T rhs) { return lhs / unwrap_scalar(rhs); },
        nb::is_operator(), "rhs"_a, DOC(slp, operator, div, 5));
    cls.def(
        "__itruediv__",
        [](M& lhs, T rhs) -> M& { return lhs /= unwrap_scalar(rhs); },
        nb::is_operator(), nb::rv_policy::move, "rhs"_a,
        DOC(slp, Matrix, operator, idiv));

    // Matrix-scalar addition and subtraction require a 1x1 matrix
    cls.def(
        "__add__",
        [](const M& lhs, T rhs) { return C{lhs} + unwrap_scalar(rhs); },
        nb::is_operator(), "rhs"_a);
    cls.def(
        "__radd__",
        [](const M& rhs, T lhs) { return unwrap_scalar(lhs) + C{rhs}; },
        nb::is_operator(), "lhs"_a);
    cls.def(
        "__sub__",
        [](const M& lhs, T rhs) { return C{lhs} - unwrap_scalar(rhs); },
        nb::is_operator(), "rhs"_a);
    cls.def(
        "__rsub__",
        [](const M& rhs, T lhs) { return unwrap_scalar(lhs) - C{rhs}; },
        nb::is_operator(), "lhs"_a);
  });

  cls.def(
      "__pow__",
      [](const M& self, int power) {
        return self.cwise_transform(
            [=](const auto& elem) { return pow(elem, power); });
      },
      nb::is_operator(), "power"_a);

  cls.def_prop_ro("T", &M::T, DOC(slp, Matrix, T));
  cls.def_prop_ro("H", &M::H, DOC(slp, Matrix, H));
  cls.def("conj", &M::conj, DOC(slp, Matrix, conj));
  cls.def("real", &M::real, DOC(slp, Matrix, real));
  cls.def("imag", &M::imag, DOC(slp, Matrix, imag));
  cls.def("trace", &M::trace, DOC(slp, Matrix, trace));
  cls.def("squared_norm", &M::squared_norm, DOC(slp, Matrix, squared_norm));
  cls.def("norm", &M::norm, DOC(slp, Matrix, norm));
  cls.def(
      "dot",
      [](const M& self, const M& other) {
        return ComplexVector<double>{self}.dot(other);
      },
      "other"_a, DOC(slp, Matrix, dot));
  cls.def(
      "dot",
      [](const M& self, const Eigen::MatrixXcd& other) {
        return ComplexVector<double>{self}.dot(M{other});
      },
      "other"_a, DOC(slp, Matrix, dot));
  cls.def("rows", &M::rows, DOC(slp, Matrix, rows));
  cls.def("cols", &M::cols, DOC(slp, Matrix, cols));
  cls.def_prop_ro("shape", [](const M& self) {
    return nb::make_tuple(self.rows(), self.cols());
  });
  cls.def("value", nb::overload_cast<int, int>(&M::value, nb::const_), "row"_a,
          "col"_a, DOC(slp, Matrix, value));
  cls.def("value", nb::overload_cast<int>(&M::value, nb::const_), "index"_a,
          DOC(slp, Matrix, value, 2));
  cls.def("value", nb::overload_cast<>(&M::value, nb::const_),
          DOC(slp, Matrix, value, 3));
  def_complex_cwise_map(cls, DOC(slp, Matrix, cwise_transform));
  cls.def("exp", &M::exp, DOC(slp, Matrix, exp));
  cls.def_static("identity", &M::identity, "rows"_a,
                 DOC(slp, Matrix, identity));
  cls.def_static("zero", &M::zero, "rows"_a, "cols"_a, DOC(slp, Matrix, zero));
  cls.def_static("one", &M::one, "rows"_a, "cols"_a, DOC(slp, Matrix, one));
  cls.def_static("constant", &M::constant, "rows"_a, "cols"_a, "constant"_a,
                 DOC(slp, Matrix, constant));

  // Comparison operators
  for_each_type<ComplexScalar, RealScalar, const V&, const C&>([&]<typename T> {
    cls.def(
        "__eq__", [](const M& lhs, T rhs) { return lhs == unwrap_scalar(rhs); },
        nb::is_operator(), "rhs"_a, DOC(slp, operator, eq, 7));
  });
  for_each_type<const M&, const S&, const RM&, const RS&, DenseReal,
                DenseComplex>([&]<typename T> {
    cls.def(
        "__eq__", [](const M& lhs, T rhs) { return lhs == rhs; },
        nb::is_operator(), "rhs"_a, DOC(slp, operator, eq, 6));
  });

  cls.def("__len__", &M::rows, DOC(slp, Matrix, rows));

  cls.def(
      "__iter__",
      [](const M& self) {
        return nb::make_iterator(nb::type<M>(), "value_iterator", self.begin(),
                                 self.end());
      },
      nb::keep_alive<0, 1>());

  // Binary cwise_map() for every pair of matrix operands with at least one
  // complex operand and at least one autodiff matrix. Pairs of real operands
  // are bound with RealMatrix.
  auto def_cwise_map = [&]<typename LHS, typename RHS> {
    autodiff.def(
        "cwise_map",
        [](LHS lhs, RHS rhs,
           const std::function<C(const C& x, const C& y)>& binary_op) {
          return cwise_transform(lhs, rhs, binary_op);
        },
        "lhs"_a, "rhs"_a, "binary_op"_a, DOC(slp, cwise_transform));
  };
  using ComplexMatrices = type_list<const M&, const S&>;
  using OtherMatrices =
      type_list<const RM&, const RS&, DenseReal, DenseComplex>;
  for_each_type_product<ComplexMatrices, ComplexMatrices>(def_cwise_map);
  for_each_type_product<OtherMatrices, ComplexMatrices>(def_cwise_map);
  for_each_type_product<ComplexMatrices, OtherMatrices>(def_cwise_map);
  for_each_type<const RM&, const RS&>([&]<typename T> {
    autodiff.def(
        "cwise_map",
        [](T lhs, DenseComplex rhs,
           const std::function<C(const C& x, const C& y)>& binary_op) {
          return cwise_transform(lhs, rhs, binary_op);
        },
        "lhs"_a, "rhs"_a, "binary_op"_a, DOC(slp, cwise_transform));
    autodiff.def(
        "cwise_map",
        [](DenseComplex lhs, T rhs,
           const std::function<C(const C& x, const C& y)>& binary_op) {
          return cwise_transform(lhs, rhs, binary_op);
        },
        "lhs"_a, "rhs"_a, "binary_op"_a, DOC(slp, cwise_transform));
  });

  autodiff.def(
      "block",
      nb::overload_cast<const gch::small_vector<gch::small_vector<M>>&>(
          &block<double>),
      "list"_a, DOC(slp, block, 5));

  autodiff.def(
      "block_diag",
      [](nb::args blocks) {
        M result(0, 0);
        for (nb::handle item : blocks) {
          M block;
          if (PyComplex_Check(item.ptr())) {
            result =
                block_diag(result, C{nb::cast<std::complex<double>>(item)});
          } else if (nb::isinstance<C>(item)) {
            result = block_diag(result, nb::cast<C>(item));
          } else if (auto values = try_cast_to_eigen<std::complex<double>>(
                         nb::borrow(item))) {
            result = block_diag(result, *values);
          } else if (nb::try_cast(item, block)) {
            result = block_diag(result, block);
          } else {
            throw nb::next_overload();
          }
        }
        return result;
      },
      nb::sig("def block_diag(*blocks: complex | Complex | ComplexMatrix | "
              "numpy.typing.NDArray[numpy.complex128]) -> ComplexMatrix"),
      DOC(slp, block_diag));

  autodiff.def("solve",
               nb::overload_cast<const M&, const M&>(&solve<double, M>), "A"_a,
               "B"_a, DOC(slp, solve, 2));
  autodiff.def(
      "solve", [](const M& A, DenseComplex B) { return solve(A, M{B}); }, "A"_a,
      "B"_a, DOC(slp, solve, 2));
  autodiff.def(
      "solve", [](DenseComplex A, const M& B) { return solve(M{A}, B); }, "A"_a,
      "B"_a, DOC(slp, solve, 2));

  // ComplexMatrix multiplication with SciPy sparse matrices on the right. SciPy
  // sparse matrices on the left don't defer to reflected operators.
  for_each_type<SparseReal, SparseComplex>([&]<typename T> {
    cls.def(
        "__matmul__", [](const M& lhs, T rhs) { return lhs * rhs.value; },
        nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 4));
  });
}

}  // namespace slp
