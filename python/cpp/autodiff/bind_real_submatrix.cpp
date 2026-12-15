// Copyright (c) Sleipnir contributors

#include <nanobind/eigen/dense.h>
#include <nanobind/eigen/sparse.h>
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
#include <string>
#include <tuple>

#include <Eigen/Core>
#include <Eigen/SparseCore>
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
#include "slice_tuple.hpp"
#include "small_vector_caster.hpp"
#include "submatrix_assign.hpp"

namespace nb = nanobind;

namespace slp {

void bind_real_submatrix(nb::module_& autodiff,
                         nb::class_<Submatrix<RealMatrix<double>>>& cls) {
  using namespace nb::literals;

  cls.def(
      "set_value",
      [](Submatrix<RealMatrix<double>>& self, RealScalar value) {
        self.set_value(value.value);
      },
      "value"_a, DOC(slp, Submatrix, set_value));
  cls.def(
      "set_value",
      [](Submatrix<RealMatrix<double>>& self,
         nb::DRef<Eigen::MatrixXd> values) { self.set_value(values); },
      "values"_a, DOC(slp, Submatrix, set_value, 2));
  for_each_type<Eigen::MatrixXf, Eigen::MatrixX<int64_t>,
                Eigen::MatrixX<int32_t>>([&]<typename T> {
    cls.def(
        "set_value",
        [](Submatrix<RealMatrix<double>>& self, nb::DRef<T> values) {
          self.set_value(values.template cast<double>());
        },
        "values"_a, DOC(slp, Submatrix, set_value, 2));
  });
  cls.def(
      "__setitem__",
      [](Submatrix<RealMatrix<double>>& self, int row,
         const Real<double>& value) {
        row = element_index(self, row);
        return self[row] = value;
      },
      "row"_a, "value"_a);
  cls.def(
      "__setitem__",
      [](Submatrix<RealMatrix<double>>& self, SliceTuple slices,
         nb::object value) {
        if (slices.size() != 2) {
          throw nb::index_error(
              std::format("Expected 2 slices, got {}.", slices.size()).c_str());
        }

        auto row_slice = to_slice(slices[0], self.rows());
        auto col_slice = to_slice(slices[1], self.cols());

        assign(self[row_slice, col_slice], value, "RealSubmatrix");
      },
      "slices"_a, "value"_a);
  cls.def(
      "__getitem__",
      [](Submatrix<RealMatrix<double>>& self, int row) -> Real<double>& {
        row = element_index(self, row);
        return self[row];
      },
      nb::keep_alive<0, 1>(), "row"_a, DOC(slp, Submatrix, operator, array, 3));
  cls.def(
      "__getitem__",
      [](Submatrix<RealMatrix<double>>& self,
         std::tuple<int, int> slices) -> Real<double>& {
        auto [row, col] = element_index(self, slices);
        return self[row, col];
      },
      nb::rv_policy::reference_internal, "slices"_a,
      DOC(slp, Submatrix, operator, array));
  cls.def(
      "__getitem__",
      [](Submatrix<RealMatrix<double>>& self,
         SliceTuple slices) -> Submatrix<RealMatrix<double>> {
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
      [](Submatrix<RealMatrix<double>>& self, int row) {
        return self.block(row, 0, 1, self.cols());
      },
      "row"_a, nb::keep_alive<0, 1>(), DOC(slp, Submatrix, row));
  cls.def(
      "col",
      [](Submatrix<RealMatrix<double>>& self, int col) {
        return self.block(0, col, self.rows(), 1);
      },
      "col"_a, nb::keep_alive<0, 1>(), DOC(slp, Submatrix, col));

  // RealSubmatrix-matrix products. Products with a RealMatrix on the left are
  // bound on RealMatrix.
  cls.def(
      "__mul__",
      [](const Submatrix<RealMatrix<double>>& lhs,
         const Submatrix<RealMatrix<double>>& rhs) {
        return cwise_transform(lhs, rhs, std::multiplies{});
      },
      nb::is_operator(), "rhs"_a);
  cls.def(
      "__matmul__",
      [](const Submatrix<RealMatrix<double>>& lhs,
         const Submatrix<RealMatrix<double>>& rhs) { return lhs * rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 6));

  // RealSubmatrix products with NumPy arrays. These are also handled by
  // __array_ufunc__ below, but type checkers only see these overloads.
  cls.def(
      "__mul__",
      [](const Submatrix<RealMatrix<double>>& lhs, Eigen::MatrixXd rhs) {
        return cwise_transform(lhs, rhs, std::multiplies{});
      },
      nb::is_operator(), "rhs"_a);
  cls.def(
      "__matmul__",
      [](const Submatrix<RealMatrix<double>>& lhs, Eigen::MatrixXd rhs) {
        return lhs * rhs;
      },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 6));
  cls.def(
      "__rmul__",
      [](const Submatrix<RealMatrix<double>>& rhs, Eigen::MatrixXd lhs) {
        return cwise_transform(lhs, rhs, std::multiplies{});
      },
      nb::is_operator(), "lhs"_a);
  cls.def(
      "__rmatmul__",
      [](const Submatrix<RealMatrix<double>>& rhs, Eigen::MatrixXd lhs) {
        return lhs * rhs;
      },
      nb::is_operator(), "lhs"_a, DOC(slp, operator, mul, 6));

  // NumPy ufuncs with a RealSubmatrix operand call its operators and autodiff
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
          DOC(slp, Submatrix, operator, idiv));
  for_each_type<RealScalar, int, const Real<double>&, Eigen::MatrixXd>(
      [&]<typename T> {
        cls.def(
            "__add__",
            [](const Submatrix<RealMatrix<double>>& lhs, T&& rhs) {
              if constexpr (!MatrixLike<T>) {
                return Real<double>{lhs} + unwrap_scalar(rhs);
              } else {
                return lhs + rhs;
              }
            },
            nb::is_operator(), "rhs"_a);
        cls.def(
            "__radd__",
            [](const Submatrix<RealMatrix<double>>& rhs, T&& lhs) {
              if constexpr (!MatrixLike<T>) {
                return unwrap_scalar(lhs) + Real<double>{rhs};
              } else {
                return lhs + rhs;
              }
            },
            nb::is_operator(), "lhs"_a);
        cls.def(
            "__sub__",
            [](const Submatrix<RealMatrix<double>>& lhs, T&& rhs) {
              if constexpr (!MatrixLike<T>) {
                return Real<double>{lhs} - unwrap_scalar(rhs);
              } else {
                return lhs - rhs;
              }
            },
            nb::is_operator(), "rhs"_a);
        cls.def(
            "__rsub__",
            [](const Submatrix<RealMatrix<double>>& rhs, T&& lhs) {
              if constexpr (!MatrixLike<T>) {
                return unwrap_scalar(lhs) - Real<double>{rhs};
              } else {
                return lhs - rhs;
              }
            },
            nb::is_operator(), "lhs"_a);
      });

  cls.def(
      "__pow__",
      [](const Submatrix<RealMatrix<double>>& self, int power) {
        return self.cwise_transform(
            [=](const auto& elem) { return pow(elem, power); });
      },
      nb::is_operator(), "power"_a);
  // Products and quotients with complex numbers
  cls.def(
      "__mul__",
      [](const Submatrix<RealMatrix<double>>& lhs, ComplexScalar rhs) {
        return lhs * rhs.value;
      },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 9));
  cls.def(
      "__rmul__",
      [](const Submatrix<RealMatrix<double>>& rhs, ComplexScalar lhs) {
        return lhs.value * rhs;
      },
      nb::is_operator(), "lhs"_a, DOC(slp, operator, mul, 10));
  cls.def(
      "__truediv__",
      [](const Submatrix<RealMatrix<double>>& lhs, ComplexScalar rhs) {
        return lhs / rhs.value;
      },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, div, 5));
  cls.def(
      "__truediv__",
      [](const Submatrix<RealMatrix<double>>& lhs, const Complex<double>& rhs) {
        return lhs / rhs;
      },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, div, 5));

  // In-place division by a complex number returns a ComplexMatrix. Type
  // checkers require each in-place operator to have the same overloads as its
  // binary operator.
  cls.def(
      "__itruediv__",
      [](const Submatrix<RealMatrix<double>>& lhs, ComplexScalar rhs) {
        return lhs / rhs.value;
      },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, div, 5));
  cls.def(
      "__itruediv__",
      [](const Submatrix<RealMatrix<double>>& lhs, const Complex<double>& rhs) {
        return lhs / rhs;
      },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, div, 5));

  // Arithmetic with constant complex matrices
  def_complex_array_operators(cls);

  cls.def_prop_ro("T", &Submatrix<RealMatrix<double>>::T,
                  DOC(slp, Submatrix, T));
  cls.def("trace", &Submatrix<RealMatrix<double>>::trace,
          DOC(slp, Submatrix, trace));
  cls.def("squared_norm", &Submatrix<RealMatrix<double>>::squared_norm,
          DOC(slp, Submatrix, squared_norm));
  cls.def("norm", &Submatrix<RealMatrix<double>>::norm,
          DOC(slp, Submatrix, norm));
  cls.def(
      "dot",
      [](const Submatrix<RealMatrix<double>>& self,
         const RealMatrix<double>& other) {
        return RealVector<double>{self}.dot(other);
      },
      "other"_a, DOC(slp, Submatrix, dot));
  cls.def(
      "dot",
      [](const Submatrix<RealMatrix<double>>& self,
         const Eigen::MatrixXd& other) {
        return RealVector<double>{self}.dot(RealMatrix<double>{other});
      },
      "other"_a, DOC(slp, Submatrix, dot));
  cls.def("rows", &Submatrix<RealMatrix<double>>::rows,
          DOC(slp, Submatrix, rows));
  cls.def("cols", &Submatrix<RealMatrix<double>>::cols,
          DOC(slp, Submatrix, cols));
  cls.def_prop_ro("shape", [](const Submatrix<RealMatrix<double>>& self) {
    return nb::make_tuple(self.rows(), self.cols());
  });
  cls.def("value",
          nb::overload_cast<int, int>(&Submatrix<RealMatrix<double>>::value),
          "row"_a, "col"_a, DOC(slp, Submatrix, value));
  cls.def("value",
          nb::overload_cast<int>(&Submatrix<RealMatrix<double>>::value),
          "index"_a, DOC(slp, Submatrix, value, 2));
  cls.def("value", nb::overload_cast<>(&Submatrix<RealMatrix<double>>::value),
          DOC(slp, Submatrix, value, 3));
  cls.def(
      "cwise_map",
      [](const Submatrix<RealMatrix<double>>& self,
         const std::function<Real<double>(const Real<double>& x)>& unary_op) {
        return self.cwise_transform(unary_op);
      },
      "unary_op"_a, DOC(slp, Submatrix, cwise_transform));
  cls.def("exp", &Submatrix<RealMatrix<double>>::exp, DOC(slp, Submatrix, exp));

  // Comparison operators. Like C++'s, which are templates, they don't apply
  // implicit conversions to matrix operands.
  def_real_scalar_comparisons(cls);
  cls.def(
      "__eq__",
      [](const Submatrix<RealMatrix<double>>& lhs, ComplexScalar rhs) {
        return lhs == rhs.value;
      },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, eq, 9));
  for_each_type<nb::detail::self_t, int, Real<double>>([&]<typename T> {
    auto rhs = [] {
      if constexpr (std::same_as<nb::detail::self_t, T>) {
        return "rhs"_a.noconvert();
      } else {
        return "rhs"_a;
      }
    }();
    cls.def(nb::self == T(), rhs, DOC(slp, operator, eq, 13));
    cls.def(nb::self < T(), rhs, DOC(slp, operator, lt));
    cls.def(nb::self <= T(), rhs, DOC(slp, operator, le));
    cls.def(nb::self > T(), rhs, DOC(slp, operator, gt));
    cls.def(nb::self >= T(), rhs, DOC(slp, operator, ge));
    if constexpr (!std::same_as<nb::detail::self_t, T>) {
      cls.def(T() == nb::self, "rhs"_a, DOC(slp, operator, eq, 13));
      cls.def(T() < nb::self, "rhs"_a, DOC(slp, operator, lt));
      cls.def(T() <= nb::self, "rhs"_a, DOC(slp, operator, le));
      cls.def(T() > nb::self, "rhs"_a, DOC(slp, operator, gt));
      cls.def(T() >= nb::self, "rhs"_a, DOC(slp, operator, ge));
    }
  });
  for_each_type<const RealMatrix<double>&, Eigen::MatrixXd>([&]<typename T> {
    auto rhs = [] {
      if constexpr (std::same_as<T, const RealMatrix<double>&>) {
        return "rhs"_a.noconvert();
      } else {
        return "rhs"_a;
      }
    }();
    cls.def(
        "__eq__",
        [](const Submatrix<RealMatrix<double>>& lhs, T&& rhs) {
          return lhs == rhs;
        },
        nb::is_operator(), rhs, DOC(slp, operator, eq, 13));
    cls.def(
        "__lt__",
        [](const Submatrix<RealMatrix<double>>& lhs, T&& rhs) {
          return lhs < rhs;
        },
        nb::is_operator(), rhs, DOC(slp, operator, lt));
    cls.def(
        "__le__",
        [](const Submatrix<RealMatrix<double>>& lhs, T&& rhs) {
          return lhs <= rhs;
        },
        nb::is_operator(), rhs, DOC(slp, operator, le));
    cls.def(
        "__gt__",
        [](const Submatrix<RealMatrix<double>>& lhs, T&& rhs) {
          return lhs > rhs;
        },
        nb::is_operator(), rhs, DOC(slp, operator, gt));
    cls.def(
        "__ge__",
        [](const Submatrix<RealMatrix<double>>& lhs, T&& rhs) {
          return lhs >= rhs;
        },
        nb::is_operator(), rhs, DOC(slp, operator, ge));
  });

  cls.def("__len__", &Submatrix<RealMatrix<double>>::rows,
          DOC(slp, Submatrix, rows));

  cls.def(
      "__iter__",
      [](const Submatrix<RealMatrix<double>>& self) {
        return nb::make_iterator(nb::type<Submatrix<RealMatrix<double>>>(),
                                 "value_iterator", self.begin(), self.end());
      },
      nb::keep_alive<0, 1>());

  // RealMatrix multiplication with SciPy sparse matrices on the right. These
  // come after every other overload because the sparse caster converts scalars
  // to 1x1 matrices. SciPy sparse matrices on the left don't defer to reflected
  // operators.
  cls.def(
      "__matmul__",
      [](const Submatrix<RealMatrix<double>>& lhs,
         const Eigen::SparseMatrix<double>& rhs) { return lhs * rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 6));
}

}  // namespace slp
