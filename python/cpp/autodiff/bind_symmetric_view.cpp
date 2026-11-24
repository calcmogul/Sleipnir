// Copyright (c) Sleipnir contributors

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/tuple.h>

#include <concepts>
#include <stdexcept>
#include <tuple>

#include <Eigen/Core>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/submatrix.hpp>

#include "array_ufunc.hpp"
#include "docstrings.hpp"
#include "for_each_type.hpp"
#include "real_scalar.hpp"

namespace nb = nanobind;

namespace slp {

void bind_symmetric_view(nb::module_& autodiff,
                         nb::class_<SymmetricView<double>>& cls) {
  using namespace nb::literals;

  using SV = SymmetricView<double>;
  using VM = RealMatrix<double>;
  using VB = Submatrix<VM>;

  cls.def(nb::init<const VM&>(), "matrix"_a,
          DOC(slp, SymmetricView, SymmetricView));
  cls.def("rows", &SV::rows, DOC(slp, SymmetricView, rows));
  cls.def("cols", &SV::cols, DOC(slp, SymmetricView, cols));
  cls.def_prop_ro("shape", [](const SV& self) {
    return nb::make_tuple(self.rows(), self.cols());
  });
  cls.def(
      "__getitem__",
      [](const SV& self, std::tuple<int, int> slices) -> Real<double> {
        auto [row, col] = slices;
        if (row < 0) {
          row += self.rows();
        }
        if (col < 0) {
          col += self.cols();
        }
        if (row < 0 || row >= self.rows() || col < 0 || col >= self.cols()) {
          throw std::out_of_range("Index out of bounds");
        }
        return self[row, col];
      },
      "slices"_a, DOC(slp, SymmetricView, operator, array));

  for_each_type<RealScalar, int, const Real<double>&, const VM&, const VB&,
                Eigen::MatrixXd, const SV&>([&]<typename T> {
    cls.def(
        "__eq__",
        [](const SV& lhs, T rhs) { return lhs == unwrap_scalar(rhs); },
        nb::is_operator(), "rhs"_a, DOC(slp, operator, eq, 6));
  });

  // Python calls the operators above reflected for other operands on the left,
  // which gives the same constraints since equality is symmetric

  // NumPy ufuncs with a SymmetricView operand call its operators and autodiff
  // functions
  def_array_ufunc(cls, autodiff);
}

}  // namespace slp
