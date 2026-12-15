// Copyright (c) Sleipnir contributors

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <sleipnir/autodiff/manifold/manifold_point.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/rotation3.hpp>
#include <sleipnir/autodiff/unit_vector.hpp>

#include "docstrings.hpp"
#include "real_vector_caster.hpp"

namespace nb = nanobind;

namespace slp {

void bind_rotation3(nb::class_<Rotation3<double>, ManifoldPoint<double>>& cls) {
  using namespace nb::literals;

  using UQ = Rotation3<double>;

  cls.def(
      "__init__",
      [](UQ* self, const Eigen::Vector4d& q) {
        new (self) UQ{Eigen::Quaterniond{q[0], q[1], q[2], q[3]}};
      },
      "q"_a,
      R"doc(Constructs a constant rotation from a quaternion, which is normalized.

Args:
    q: The quaternion [w, x, y, z].

Precondition:
    q has nonzero norm.)doc");
  cls.def(
      "__init__",
      [](UQ* self, double w, double x, double y, double z) {
        new (self) UQ{Eigen::Quaterniond{w, x, y, z}};
      },
      "w"_a, "x"_a, "y"_a, "z"_a, DOC(slp, Rotation3, Rotation3));
  cls.def(nb::init<const RealMatrix<double>&>(), "rvec"_a,
          DOC(slp, Rotation3, Rotation3, 2));
  cls.def(
      "__init__",
      [](UQ* self, const Eigen::MatrixXd& rvec) {
        new (self) UQ{RealVector<double>{rvec}};
      },
      "rvec"_a, DOC(slp, Rotation3, Rotation3, 2));

  // Python can't enforce const references, so the components are returned by
  // value. They're handles to the same expressions.
  cls.def(
      "w", [](const UQ& self) { return Real{self.w()}; },
      DOC(slp, Rotation3, w));
  cls.def(
      "x", [](const UQ& self) { return Real{self.x()}; },
      DOC(slp, Rotation3, x));
  cls.def(
      "y", [](const UQ& self) { return Real{self.y()}; },
      DOC(slp, Rotation3, y));
  cls.def(
      "z", [](const UQ& self) { return Real{self.z()}; },
      DOC(slp, Rotation3, z));

  cls.def(
      "value",
      [](UQ& self) {
        auto q = self.value();
        return Eigen::Vector4d{q.w(), q.x(), q.y(), q.z()};
      },
      "Returns the rotation's value as the unit quaternion [w, x, y, z].");
  cls.def(
      "set_value",
      [](UQ& self, double w, double x, double y, double z) {
        self.set_value(Eigen::Quaterniond{w, x, y, z});
      },
      "w"_a, "x"_a, "y"_a, "z"_a, DOC(slp, Rotation3, set_value));

  cls.def(
      "__mul__", [](const UQ& lhs, const UQ& rhs) { return lhs * rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 19));
  cls.def(
      "__matmul__",
      [](const UQ& lhs, const UnitVector<double>& rhs) { return lhs * rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 21));
  cls.def(
      "__matmul__",
      [](const UQ& lhs, const RealMatrix<double>& rhs) { return lhs * rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 20));
  cls.def(
      "__matmul__",
      [](const UQ& lhs, const Eigen::MatrixXd& rhs) { return lhs * rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 20));
  cls.def(
      "__eq__", [](const UQ& lhs, const UQ& rhs) { return lhs == rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, eq, 17));
  cls.def("relative_to", &UQ::relative_to, "other"_a,
          DOC(slp, Rotation3, relative_to));
  cls.def("inverse", &UQ::inverse, DOC(slp, Rotation3, inverse));
  cls.def("to_matrix", &UQ::to_matrix, DOC(slp, Rotation3, to_matrix));
  cls.def("to_vector", &UQ::to_vector, DOC(slp, Rotation3, to_vector));
}

}  // namespace slp
