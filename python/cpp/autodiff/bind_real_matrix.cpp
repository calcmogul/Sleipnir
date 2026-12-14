// Copyright (c) Sleipnir contributors

#include <nanobind/eigen/dense.h>
#include <nanobind/make_iterator.h>
#include <nanobind/nanobind.h>
#include <nanobind/operators.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

#include <stdint.h>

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
#include "complex_array_operators.hpp"
#include "complex_scalar.hpp"
#include "docstrings.hpp"
#include "element_index.hpp"
#include "for_each_type.hpp"
#include "real_scalar.hpp"
#include "real_scalar_comparisons.hpp"
#include "real_vector_caster.hpp"
#include "scipy_sparse_matrix.hpp"
#include "slice_tuple.hpp"
#include "small_vector_caster.hpp"
#include "submatrix_assign.hpp"
#include "try_cast.hpp"

namespace nb = nanobind;

namespace slp {

void bind_real_matrix(nb::module_& autodiff,
                      nb::class_<RealMatrix<double>>& cls) {
  using namespace nb::literals;

  cls.def(nb::init<>(), DOC(slp, Matrix, Matrix));
  cls.def(
      "__init__",
      [](RealMatrix<double>* self, int rows) {
        new (self) RealMatrix<double>{rows, 1};
      },
      "rows"_a, DOC(slp, Matrix, Matrix, 2));
  cls.def(nb::init<int, int>(), "rows"_a, "cols"_a,
          DOC(slp, Matrix, Matrix, 4));
  cls.def(nb::init<const gch::small_vector<gch::small_vector<Real<double>>>&>(),
          "list"_a, DOC(slp, Matrix, Matrix, 8));
  // RealScalar rejects complex NumPy scalars, which double's caster converts by
  // dropping the imaginary part
  cls.def(
      "__init__",
      [](RealMatrix<double>* self,
         const gch::small_vector<gch::small_vector<RealScalar>>& list) {
        gch::small_vector<gch::small_vector<double>> values;
        values.reserve(list.size());
        for (const auto& row : list) {
          auto& values_row = values.emplace_back();
          values_row.reserve(row.size());
          for (const auto& elem : row) {
            values_row.emplace_back(elem.value);
          }
        }
        new (self) RealMatrix<double>(values);
      },
      "list"_a, DOC(slp, Matrix, Matrix, 7));
  cls.def(nb::init<nb::DRef<Eigen::MatrixXd>>(), "values"_a,
          DOC(slp, Matrix, Matrix, 9));
  cls.def(
      "__init__",
      [](RealMatrix<double>* self, nb::DRef<Eigen::MatrixXf> values) {
        new (self) RealMatrix<double>(values.cast<double>());
      },
      "values"_a, DOC(slp, Matrix, Matrix, 9));
  cls.def(nb::init<const Real<double>&>(), "variable"_a,
          DOC(slp, Matrix, Matrix, 14));
  cls.def(nb::init<const Submatrix<RealMatrix<double>>&>(), "values"_a,
          DOC(slp, Matrix, Matrix, 16));
  cls.def(
      "set_value",
      [](RealMatrix<double>& self, nb::DRef<Eigen::MatrixXd> values) {
        self.set_value(values);
      },
      "values"_a, DOC(slp, Matrix, set_value));
  cls.def(
      "set_value",
      [](RealMatrix<double>& self, nb::DRef<Eigen::MatrixXf> values) {
        self.set_value(values.cast<double>());
      },
      "values"_a, DOC(slp, Matrix, set_value));
  cls.def(
      "set_value",
      [](RealMatrix<double>& self, nb::DRef<Eigen::MatrixX<int64_t>> values) {
        self.set_value(values.cast<double>());
      },
      "values"_a, DOC(slp, Matrix, set_value));
  cls.def(
      "set_value",
      [](RealMatrix<double>& self, nb::DRef<Eigen::MatrixX<int32_t>> values) {
        self.set_value(values.cast<double>());
      },
      "values"_a, DOC(slp, Matrix, set_value));
  cls.def(
      "__setitem__",
      [](RealMatrix<double>& self, int row, const Real<double>& value) {
        row = element_index(self, row);
        return self[row] = value;
      },
      "row"_a, "value"_a);
  cls.def(
      "__setitem__",
      [](RealMatrix<double>& self, SliceTuple slices, nb::object value) {
        if (slices.size() != 2) {
          throw nb::index_error(
              std::format("Expected 2 slices, got {}.", slices.size()).c_str());
        }

        auto row_slice = to_slice(slices[0], self.rows());
        auto col_slice = to_slice(slices[1], self.cols());

        assign(self[row_slice, col_slice], value, "RealMatrix");
      },
      "slices"_a, "value"_a);
  cls.def(
      "__getitem__",
      [](RealMatrix<double>& self, int row) -> Real<double>& {
        row = element_index(self, row);
        return self[row];
      },
      nb::keep_alive<0, 1>(), "row"_a, DOC(slp, Matrix, operator, array, 3));
  cls.def(
      "__getitem__",
      [](RealMatrix<double>& self,
         std::tuple<int, int> slices) -> Real<double>& {
        auto [row, col] = element_index(self, slices);
        return self[row, col];
      },
      nb::rv_policy::reference_internal, "slices"_a,
      DOC(slp, Matrix, operator, array));
  cls.def(
      "__getitem__",
      [](RealMatrix<double>& self,
         SliceTuple slices) -> Submatrix<RealMatrix<double>> {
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
      [](RealMatrix<double>& self, int row) {
        return self.block(row, 0, 1, self.cols());
      },
      "row"_a, nb::keep_alive<0, 1>(), DOC(slp, Matrix, row));
  cls.def(
      "col",
      [](RealMatrix<double>& self, int col) {
        return self.block(0, col, self.rows(), 1);
      },
      "col"_a, nb::keep_alive<0, 1>(), DOC(slp, Matrix, col));

  // RealMatrix-matrix products. Products with a RealSubmatrix on the left are
  // bound on RealSubmatrix.
  cls.def(
      "__mul__",
      [](const RealMatrix<double>& lhs, const RealMatrix<double>& rhs) {
        return cwise_transform(lhs, rhs, std::multiplies{});
      },
      nb::is_operator(), "rhs"_a);
  cls.def(
      "__matmul__",
      [](const RealMatrix<double>& lhs, const RealMatrix<double>& rhs) {
        return lhs * rhs;
      },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 4));
  cls.def(
      "__mul__",
      [](const RealMatrix<double>& lhs,
         const Submatrix<RealMatrix<double>>& rhs) {
        return cwise_transform(lhs, rhs, std::multiplies{});
      },
      nb::is_operator(), "rhs"_a);
  cls.def(
      "__matmul__",
      [](const RealMatrix<double>& lhs,
         const Submatrix<RealMatrix<double>>& rhs) { return lhs * rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 4));
  cls.def(
      "__rmul__",
      [](const RealMatrix<double>& rhs,
         const Submatrix<RealMatrix<double>>& lhs) {
        return cwise_transform(lhs, rhs, std::multiplies{});
      },
      nb::is_operator(), "lhs"_a);
  cls.def(
      "__rmatmul__",
      [](const RealMatrix<double>& rhs,
         const Submatrix<RealMatrix<double>>& lhs) { return lhs * rhs; },
      nb::is_operator(), "lhs"_a, DOC(slp, operator, mul, 4));

  // RealMatrix products with NumPy arrays. These are also handled by
  // __array_ufunc__ below, but type checkers only see these overloads.
  cls.def(
      "__mul__",
      [](const RealMatrix<double>& lhs, Eigen::MatrixXd rhs) {
        return cwise_transform(lhs, rhs, std::multiplies{});
      },
      nb::is_operator(), "rhs"_a);
  cls.def(
      "__matmul__",
      [](const RealMatrix<double>& lhs, Eigen::MatrixXd rhs) {
        return lhs * rhs;
      },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 4));
  cls.def(
      "__rmul__",
      [](const RealMatrix<double>& rhs, Eigen::MatrixXd lhs) {
        return cwise_transform(lhs, rhs, std::multiplies{});
      },
      nb::is_operator(), "lhs"_a);
  cls.def(
      "__rmatmul__",
      [](const RealMatrix<double>& rhs, Eigen::MatrixXd lhs) {
        return lhs * rhs;
      },
      nb::is_operator(), "lhs"_a, DOC(slp, operator, mul, 4));

  // NumPy ufuncs with a RealMatrix operand call its operators and autodiff
  // functions
  def_array_ufunc(cls, autodiff);

  cls.def(nb::self + nb::self, "rhs"_a);
  cls.def(nb::self - nb::self, "rhs"_a);
  cls.def(+nb::self, DOC(slp, operator, add, 3));
  cls.def(-nb::self, DOC(slp, operator, sub, 3));

  // RealMatrix-scalar/scalar-matrix operations
  cls.def(nb::self * Real<double>(), "rhs"_a);
  cls.def(Real<double>() * nb::self, "lhs"_a);
  cls.def(nb::self / Real<double>(), "rhs"_a);
  cls.def(nb::self /= Real<double>(), "rhs"_a,
          DOC(slp, Matrix, operator, idiv));
  for_each_type<RealScalar, int, const Real<double>&,
                const Submatrix<RealMatrix<double>>, Eigen::MatrixXd>(
      [&]<typename T> {
        cls.def(
            "__add__",
            [](const RealMatrix<double>& lhs, T&& rhs) {
              if constexpr (!MatrixLike<T>) {
                return Real{lhs} + unwrap_scalar(rhs);
              } else {
                return lhs + rhs;
              }
            },
            nb::is_operator(), "rhs"_a);
        cls.def(
            "__radd__",
            [](const RealMatrix<double>& rhs, T&& lhs) {
              if constexpr (!MatrixLike<T>) {
                return unwrap_scalar(lhs) + Real{rhs};
              } else {
                return lhs + rhs;
              }
            },
            nb::is_operator(), "lhs"_a);
        cls.def(
            "__sub__",
            [](const RealMatrix<double>& lhs, T&& rhs) {
              if constexpr (!MatrixLike<T>) {
                return Real{lhs} - unwrap_scalar(rhs);
              } else {
                return lhs - rhs;
              }
            },
            nb::is_operator(), "rhs"_a);
        cls.def(
            "__rsub__",
            [](const RealMatrix<double>& rhs, T&& lhs) {
              if constexpr (!MatrixLike<T>) {
                return unwrap_scalar(lhs) - Real{rhs};
              } else {
                return lhs - rhs;
              }
            },
            nb::is_operator(), "lhs"_a);
      });

  cls.def(
      "__pow__",
      [](const RealMatrix<double>& self, int power) {
        return self.cwise_transform(
            [=](const auto& elem) { return pow(elem, power); });
      },
      nb::is_operator(), "power"_a);
  // Products and quotients with complex numbers
  cls.def(
      "__mul__",
      [](const RealMatrix<double>& lhs, ComplexScalar rhs) {
        return lhs * rhs.value;
      },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 8));
  cls.def(
      "__rmul__",
      [](const RealMatrix<double>& rhs, ComplexScalar lhs) {
        return lhs.value * rhs;
      },
      nb::is_operator(), "lhs"_a, DOC(slp, operator, mul, 9));
  cls.def(
      "__truediv__",
      [](const RealMatrix<double>& lhs, ComplexScalar rhs) {
        return lhs / rhs.value;
      },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, div, 5));
  cls.def(
      "__truediv__",
      [](const RealMatrix<double>& lhs, const Complex<double>& rhs) {
        return lhs / rhs;
      },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, div, 5));

  // In-place division by a complex number returns a ComplexMatrix. Type
  // checkers require each in-place operator to have the same overloads as its
  // binary operator.
  cls.def(
      "__itruediv__",
      [](const RealMatrix<double>& lhs, ComplexScalar rhs) {
        return lhs / rhs.value;
      },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, div, 5));
  cls.def(
      "__itruediv__",
      [](const RealMatrix<double>& lhs, const Complex<double>& rhs) {
        return lhs / rhs;
      },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, div, 5));

  // Arithmetic with constant complex matrices
  def_complex_array_operators(cls);

  cls.def_prop_ro("T", &RealMatrix<double>::T, DOC(slp, Matrix, T));
  cls.def("trace", &RealMatrix<double>::trace, DOC(slp, Matrix, trace));
  cls.def("squared_norm", &RealMatrix<double>::squared_norm,
          DOC(slp, Matrix, squared_norm));
  cls.def("norm", &RealMatrix<double>::norm, DOC(slp, Matrix, norm));
  cls.def(
      "dot",
      [](const RealMatrix<double>& self, const RealMatrix<double>& other) {
        return RealVector<double>{self}.dot(other);
      },
      "other"_a, DOC(slp, Matrix, dot));
  cls.def(
      "dot",
      [](const RealMatrix<double>& self, const Eigen::MatrixXd& other) {
        return RealVector<double>{self}.dot(RealMatrix<double>{other});
      },
      "other"_a, DOC(slp, Matrix, dot));
  cls.def("rows", &RealMatrix<double>::rows, DOC(slp, Matrix, rows));
  cls.def("cols", &RealMatrix<double>::cols, DOC(slp, Matrix, cols));
  cls.def_prop_ro("shape", [](const RealMatrix<double>& self) {
    return nb::make_tuple(self.rows(), self.cols());
  });
  cls.def("value",
          nb::overload_cast<int, int>(&RealMatrix<double>::value, nb::const_),
          "row"_a, "col"_a, DOC(slp, Matrix, value));
  cls.def("value",
          nb::overload_cast<int>(&RealMatrix<double>::value, nb::const_),
          "index"_a, DOC(slp, Matrix, value, 2));
  cls.def("value", nb::overload_cast<>(&RealMatrix<double>::value, nb::const_),
          DOC(slp, Matrix, value, 3));
  cls.def(
      "cwise_map",
      [](const RealMatrix<double>& self,
         const std::function<Real<double>(const Real<double>& x)>& unary_op) {
        return self.cwise_transform(unary_op);
      },
      "unary_op"_a, DOC(slp, Matrix, cwise_transform));
  cls.def("exp", &RealMatrix<double>::exp, DOC(slp, Matrix, exp));
  cls.def_static("identity", &RealMatrix<double>::identity, "rows"_a,
                 DOC(slp, Matrix, identity));
  cls.def_static("zero", &RealMatrix<double>::zero, "rows"_a, "cols"_a,
                 DOC(slp, Matrix, zero));
  cls.def_static("one", &RealMatrix<double>::one, "rows"_a, "cols"_a,
                 DOC(slp, Matrix, one));
  cls.def_static("constant", &RealMatrix<double>::constant, "rows"_a, "cols"_a,
                 "constant"_a, DOC(slp, Matrix, constant));

  // Comparison operators. Like C++'s, which are templates, they don't apply
  // implicit conversions to matrix operands.
  def_real_scalar_comparisons(cls);
  cls.def(
      "__eq__",
      [](const RealMatrix<double>& lhs, ComplexScalar rhs) {
        return lhs == rhs.value;
      },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, eq, 7));
  for_each_type<nb::detail::self_t, int, Real<double>>([&]<typename T> {
    auto rhs = [] {
      if constexpr (std::same_as<nb::detail::self_t, T>) {
        return "rhs"_a.noconvert();
      } else {
        return "rhs"_a;
      }
    }();
    cls.def(nb::self == T(), rhs, DOC(slp, operator, eq, 11));
    cls.def(nb::self < T(), rhs, DOC(slp, operator, lt));
    cls.def(nb::self <= T(), rhs, DOC(slp, operator, le));
    cls.def(nb::self > T(), rhs, DOC(slp, operator, gt));
    cls.def(nb::self >= T(), rhs, DOC(slp, operator, ge));
    if constexpr (!std::same_as<nb::detail::self_t, T>) {
      cls.def(T() == nb::self, "rhs"_a, DOC(slp, operator, eq, 11));
      cls.def(T() < nb::self, "rhs"_a, DOC(slp, operator, lt));
      cls.def(T() <= nb::self, "rhs"_a, DOC(slp, operator, le));
      cls.def(T() > nb::self, "rhs"_a, DOC(slp, operator, gt));
      cls.def(T() >= nb::self, "rhs"_a, DOC(slp, operator, ge));
    }
  });
  for_each_type<const Submatrix<RealMatrix<double>>&, Eigen::MatrixXd>(
      [&]<typename T> {
        cls.def(
            "__eq__",
            [](const RealMatrix<double>& lhs, T&& rhs) { return lhs == rhs; },
            nb::is_operator(), "rhs"_a, DOC(slp, operator, eq, 11));
        cls.def(
            "__lt__",
            [](const RealMatrix<double>& lhs, T&& rhs) { return lhs < rhs; },
            nb::is_operator(), "rhs"_a, DOC(slp, operator, lt));
        cls.def(
            "__le__",
            [](const RealMatrix<double>& lhs, T&& rhs) { return lhs <= rhs; },
            nb::is_operator(), "rhs"_a, DOC(slp, operator, le));
        cls.def(
            "__gt__",
            [](const RealMatrix<double>& lhs, T&& rhs) { return lhs > rhs; },
            nb::is_operator(), "rhs"_a, DOC(slp, operator, gt));
        cls.def(
            "__ge__",
            [](const RealMatrix<double>& lhs, T&& rhs) { return lhs >= rhs; },
            nb::is_operator(), "rhs"_a, DOC(slp, operator, ge));
      });

  cls.def("__len__", &RealMatrix<double>::rows, DOC(slp, Matrix, rows));

  cls.def(
      "__iter__",
      [](const RealMatrix<double>& self) {
        return nb::make_iterator(nb::type<RealMatrix<double>>(),
                                 "value_iterator", self.begin(), self.end());
      },
      nb::keep_alive<0, 1>());

  // Binary cwise_map() for every pair of real matrix operands with at least one
  // RealMatrix or RealSubmatrix
  for_each_type_product<
      type_list<const RealMatrix<double>&, const Submatrix<RealMatrix<double>>&,
                Eigen::MatrixXd>,
      type_list<const RealMatrix<double>&,
                const Submatrix<RealMatrix<double>>&>>(
      [&]<typename LHS, typename RHS> {
        autodiff.def(
            "cwise_map",
            [](LHS lhs, RHS rhs,
               const std::function<Real<double>(
                   const Real<double>& x, const Real<double>& y)>& binary_op) {
              return cwise_transform(lhs, rhs, binary_op);
            },
            "lhs"_a, "rhs"_a, "binary_op"_a, DOC(slp, cwise_transform));
      });
  for_each_type<const RealMatrix<double>&,
                const Submatrix<RealMatrix<double>>&>([&]<typename LHS> {
    autodiff.def(
        "cwise_map",
        [](LHS lhs, Eigen::MatrixXd rhs,
           const std::function<Real<double>(
               const Real<double>& x, const Real<double>& y)>& binary_op) {
          return cwise_transform(lhs, rhs, binary_op);
        },
        "lhs"_a, "rhs"_a, "binary_op"_a, DOC(slp, cwise_transform));
  });

  autodiff.def(
      "block",
      nb::overload_cast<
          const gch::small_vector<gch::small_vector<RealMatrix<double>>>&>(
          &block<double>),
      "list"_a, DOC(slp, block, 3));

  autodiff.def(
      "block_diag",
      [](nb::args blocks) {
        RealMatrix<double> result(0, 0);
        for (nb::handle item : blocks) {
          RealMatrix<double> block;
          if (nb::isinstance<nb::float_>(item) ||
              nb::isinstance<nb::int_>(item)) {
            result = block_diag(result, Real<double>{nb::cast<double>(item)});
          } else if (nb::isinstance<Real<double>>(item)) {
            result = block_diag(result, nb::cast<Real<double>>(item));
          } else if (auto values =
                         try_cast_to_eigen<double>(nb::borrow(item))) {
            result = block_diag(result, *values);
          } else if (nb::try_cast(item, block)) {
            result = block_diag(result, block);
          } else {
            throw nb::next_overload();
          }
        }
        return result;
      },
      nb::sig("def block_diag(*blocks: float | Real | RealMatrix | "
              "numpy.typing.NDArray[numpy.float64]) -> RealMatrix"),
      DOC(slp, block_diag));

  autodiff.def(
      "solve",
      nb::overload_cast<const RealMatrix<double>&, const RealMatrix<double>&>(
          &solve<double, RealMatrix<double>>),
      "A"_a, "B"_a, DOC(slp, solve));
  autodiff.def(
      "solve",
      [](const RealMatrix<double>& A, nb::DRef<Eigen::MatrixXd> B) {
        return solve(A, RealMatrix<double>(B));
      },
      "A"_a, "B"_a, DOC(slp, solve));
  autodiff.def(
      "solve",
      [](nb::DRef<Eigen::MatrixXd> A, const RealMatrix<double>& B) {
        return solve(RealMatrix<double>(A), B);
      },
      "A"_a, "B"_a, DOC(slp, solve));

  autodiff.def(
      "cross",
      [](const RealMatrix<double>& a, const RealMatrix<double>& b) {
        return cross(a, b);
      },
      "a"_a, "b"_a, DOC(slp, cross));
  autodiff.def(
      "cross",
      [](const RealMatrix<double>& a, nb::DRef<Eigen::MatrixXd> b) {
        return cross(a, b);
      },
      "a"_a, "b"_a, DOC(slp, cross));
  autodiff.def(
      "cross",
      [](nb::DRef<Eigen::MatrixXd> a, const RealMatrix<double>& b) {
        return cross(a, b);
      },
      "a"_a, "b"_a, DOC(slp, cross));

  // RealMatrix multiplication with SciPy sparse matrices on the right. SciPy
  // sparse matrices on the left don't defer to reflected operators.
  cls.def(
      "__matmul__",
      [](const RealMatrix<double>& lhs, const SciPySparseMatrix<double>& rhs) {
        return lhs * rhs.value;
      },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 4));
}

}  // namespace slp
