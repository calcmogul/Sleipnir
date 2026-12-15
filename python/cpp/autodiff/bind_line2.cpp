// Copyright (c) Sleipnir contributors

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>

#include <Eigen/Core>
#include <sleipnir/autodiff/line2.hpp>
#include <sleipnir/autodiff/manifold/manifold_point.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/util/assert.hpp>

#include "docstrings.hpp"
#include "real_vector_caster.hpp"

namespace nb = nanobind;

namespace slp {

void bind_line2(nb::class_<Line2<double>, ManifoldPoint<double>>& cls) {
  using namespace nb::literals;

  using L = Line2<double>;

  cls.def(
      "__init__",
      [](L* self, const Eigen::MatrixXd& point,
         const Eigen::MatrixXd& direction) {
        slp_assert(point.rows() == 2 && point.cols() == 1);
        slp_assert(direction.rows() == 2 && direction.cols() == 1);
        new (self) L{Eigen::Vector2d{point}, Eigen::Vector2d{direction}};
      },
      "point"_a, "direction"_a, DOC(slp, Line2, Line2));

  cls.def("direction", &L::direction, DOC(slp, Line2, direction));
  cls.def("closest_point_to_origin", &L::closest_point_to_origin,
          DOC(slp, Line2, closest_point_to_origin));
  cls.def(
      "signed_distance",
      [](const L& self, const RealVector<double>& point) {
        return self.signed_distance(point);
      },
      "point"_a, DOC(slp, Line2, signed_distance));
  cls.def(
      "signed_distance",
      [](const L& self, const Eigen::MatrixXd& point) {
        slp_assert(point.rows() == 2 && point.cols() == 1);
        return self.signed_distance(RealVector<double>{point});
      },
      "point"_a, DOC(slp, Line2, signed_distance));
  cls.def(
      "distance",
      [](const L& self, const RealVector<double>& point) {
        return self.distance(point);
      },
      "point"_a, DOC(slp, Line2, distance));
  cls.def(
      "distance",
      [](const L& self, const Eigen::MatrixXd& point) {
        slp_assert(point.rows() == 2 && point.cols() == 1);
        return self.distance(RealVector<double>{point});
      },
      "point"_a, DOC(slp, Line2, distance));
  cls.def(
      "set_value",
      [](L& self, const Eigen::MatrixXd& point,
         const Eigen::MatrixXd& direction) {
        slp_assert(point.rows() == 2 && point.cols() == 1);
        slp_assert(direction.rows() == 2 && direction.cols() == 1);
        self.set_value(Eigen::Vector2d{point}, Eigen::Vector2d{direction});
      },
      "point"_a, "direction"_a, DOC(slp, Line2, set_value));

  cls.def(
      "__eq__", [](const L& lhs, const L& rhs) { return lhs == rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, eq, 6));
}

}  // namespace slp
