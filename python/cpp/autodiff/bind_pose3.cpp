// Copyright (c) Sleipnir contributors

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <sleipnir/autodiff/line3.hpp>
#include <sleipnir/autodiff/manifold/manifold_point.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/pose3.hpp>
#include <sleipnir/autodiff/rotation3.hpp>
#include <sleipnir/autodiff/twist3.hpp>
#include <sleipnir/util/assert.hpp>

#include "docstrings.hpp"
#include "real_vector_caster.hpp"

namespace nb = nanobind;

namespace slp {

void bind_pose3(nb::class_<Pose3<double>, ManifoldPoint<double>>& cls) {
  using namespace nb::literals;

  using P = Pose3<double>;

  cls.def(
      "__init__",
      [](P* self, const Eigen::MatrixXd& translation,
         const Eigen::Vector4d& rotation) {
        slp_assert(translation.rows() == 3 && translation.cols() == 1);
        new (self) P{Eigen::Vector3d{translation},
                     Eigen::Quaterniond{rotation[0], rotation[1], rotation[2],
                                        rotation[3]}};
      },
      "translation"_a, "rotation"_a,
      R"doc(Constructs a constant pose.

Args:
    translation: The translation.
    rotation: The rotation as a quaternion [w, x, y, z]. It's normalized,
        so it must have nonzero norm.)doc");
  cls.def(nb::init<const RealMatrix<double>&, Rotation3<double>>(),
          "translation"_a, "rotation"_a, DOC(slp, Pose3, Pose3, 2));
  cls.def(
      "__init__",
      [](P* self, const Eigen::MatrixXd& translation,
         const Rotation3<double>& rotation) {
        new (self) P{RealVector<double>{translation}, rotation};
      },
      "translation"_a, "rotation"_a, DOC(slp, Pose3, Pose3, 2));

  // Python can't enforce const references, so the parts are returned by value.
  // They're handles to the same expressions, so setting their values sets the
  // pose's value.
  cls.def(
      "translation",
      [](const P& self) { return RealVector<double>{self.translation()}; },
      DOC(slp, Pose3, translation));
  cls.def(
      "rotation", [](const P& self) { return Rotation3{self.rotation()}; },
      DOC(slp, Pose3, rotation));

  cls.def(
      "__mul__", [](const P& lhs, const P& rhs) { return lhs * rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 13));
  cls.def(
      "__matmul__",
      [](const P& lhs, const RealMatrix<double>& rhs) { return lhs * rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 14));
  cls.def(
      "__matmul__",
      [](const P& lhs, const Eigen::MatrixXd& rhs) { return lhs * rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 14));
  cls.def(
      "__mul__",
      [](const P& lhs, const Line3<double>& rhs) { return lhs * rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 4));
  cls.def(
      "__eq__", [](const P& lhs, const P& rhs) { return lhs == rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, eq, 11));
  cls.def("inverse", &P::inverse, DOC(slp, Pose3, inverse));
  cls.def("log", &P::log, DOC(slp, Pose3, log));
  cls.def("relative_to", &P::relative_to, "other"_a,
          DOC(slp, Pose3, relative_to));
  cls.def("to_matrix", &P::to_matrix, DOC(slp, Pose3, to_matrix));
}

}  // namespace slp
