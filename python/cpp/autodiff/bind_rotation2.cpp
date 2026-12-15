// Copyright (c) Sleipnir contributors

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>

#include <Eigen/Core>
#include <sleipnir/autodiff/manifold/manifold_point.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/rotation2.hpp>
#include <sleipnir/autodiff/unit_vector.hpp>

#include "docstrings.hpp"
#include "real_vector_caster.hpp"

namespace nb = nanobind;

namespace slp {

void bind_rotation2(nb::class_<Rotation2<double>, ManifoldPoint<double>>& cls) {
  using namespace nb::literals;

  using UC = Rotation2<double>;

  cls.def(nb::init<double>(), "angle"_a, DOC(slp, Rotation2, Rotation2));
  cls.def(nb::init<const Real<double>&>(), "angle"_a,
          DOC(slp, Rotation2, Rotation2, 3));

  // Python can't enforce const references, so the components are returned by
  // value. They're handles to the same expressions.
  cls.def(
      "cos", [](const UC& self) { return Real{self.cos()}; },
      DOC(slp, Rotation2, cos));
  cls.def(
      "sin", [](const UC& self) { return Real{self.sin()}; },
      DOC(slp, Rotation2, sin));
  cls.def("angle", &UC::angle, DOC(slp, Rotation2, angle));

  cls.def("value", &UC::value, DOC(slp, Rotation2, value));
  cls.def("set_value", &UC::set_value, "angle"_a,
          DOC(slp, Rotation2, set_value));

  cls.def(
      "__mul__", [](const UC& lhs, const UC& rhs) { return lhs * rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 16));
  cls.def(
      "__matmul__",
      [](const UC& lhs, const UnitVector<double>& rhs) { return lhs * rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 18));
  cls.def(
      "__matmul__",
      [](const UC& lhs, const RealMatrix<double>& rhs) { return lhs * rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 17));
  cls.def(
      "__matmul__",
      [](const UC& lhs, const Eigen::MatrixXd& rhs) { return lhs * rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 17));
  cls.def(
      "__eq__", [](const UC& lhs, const UC& rhs) { return lhs == rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, eq, 16));
  cls.def("relative_to", &UC::relative_to, "other"_a,
          DOC(slp, Rotation2, relative_to));
  cls.def("inverse", &UC::inverse, DOC(slp, Rotation2, inverse));
  cls.def("to_matrix", &UC::to_matrix, DOC(slp, Rotation2, to_matrix));
}

}  // namespace slp
