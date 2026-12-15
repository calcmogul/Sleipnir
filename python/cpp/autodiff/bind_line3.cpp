// Copyright (c) Sleipnir contributors

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>

#include <Eigen/Core>
#include <sleipnir/autodiff/line3.hpp>

#include "docstrings.hpp"
#include "real_vector_caster.hpp"

namespace nb = nanobind;

namespace slp {

void bind_line3(nb::class_<Line3<double>>& cls) {
  using namespace nb::literals;

  using L = Line3<double>;

  cls.def(nb::init<const Eigen::Vector3d&, const Eigen::Vector3d&>(), "point"_a,
          "direction"_a, DOC(slp, Line3, Line3));

  cls.def("direction", &L::direction, DOC(slp, Line3, direction));
  cls.def("closest_point_to_origin", &L::closest_point_to_origin,
          DOC(slp, Line3, closest_point_to_origin));
  cls.def("moment", &L::moment, DOC(slp, Line3, moment));
  cls.def("set_value", &L::set_value, "point"_a, "direction"_a,
          DOC(slp, Line3, set_value));

  cls.def(
      "__eq__", [](const L& lhs, const L& rhs) { return lhs == rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, eq, 7));
}

}  // namespace slp
