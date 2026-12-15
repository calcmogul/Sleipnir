// Copyright (c) Sleipnir contributors

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>

#include <Eigen/Core>
#include <sleipnir/autodiff/line3.hpp>
#include <sleipnir/autodiff/manifold/manifold_point.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/util/assert.hpp>

#include "docstrings.hpp"
#include "real_vector_caster.hpp"

namespace nb = nanobind;

namespace slp {

void bind_line3(nb::class_<Line3<double>, ManifoldPoint<double>>& cls) {
  using namespace nb::literals;

  using L = Line3<double>;

  cls.def(
      "__init__",
      [](L* self, const Eigen::MatrixXd& point,
         const Eigen::MatrixXd& direction) {
        slp_assert(point.rows() == 3 && point.cols() == 1);
        slp_assert(direction.rows() == 3 && direction.cols() == 1);
        new (self) L{Eigen::Vector3d{point}, Eigen::Vector3d{direction}};
      },
      "point"_a, "direction"_a, DOC(slp, Line3, Line3));

  cls.def("direction", &L::direction, DOC(slp, Line3, direction));
  cls.def("closest_point_to_origin", &L::closest_point_to_origin,
          DOC(slp, Line3, closest_point_to_origin));
  cls.def("moment", &L::moment, DOC(slp, Line3, moment));
  cls.def(
      "distance",
      [](const L& self, const RealVector<double>& point) {
        return self.distance(point);
      },
      "point"_a, DOC(slp, Line3, distance));
  cls.def(
      "distance",
      [](const L& self, const Eigen::MatrixXd& point) {
        slp_assert(point.rows() == 3 && point.cols() == 1);
        return self.distance(RealVector<double>{point});
      },
      "point"_a, DOC(slp, Line3, distance));
  cls.def(
      "set_value",
      [](L& self, const Eigen::MatrixXd& point,
         const Eigen::MatrixXd& direction) {
        slp_assert(point.rows() == 3 && point.cols() == 1);
        slp_assert(direction.rows() == 3 && direction.cols() == 1);
        self.set_value(Eigen::Vector3d{point}, Eigen::Vector3d{direction});
      },
      "point"_a, "direction"_a, DOC(slp, Line3, set_value));

  cls.def(
      "__eq__", [](const L& lhs, const L& rhs) { return lhs == rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, eq, 7));
}

}  // namespace slp
