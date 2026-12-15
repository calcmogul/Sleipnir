// Copyright (c) Sleipnir contributors

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>

#include <Eigen/Core>
#include <sleipnir/autodiff/line2.hpp>

#include "docstrings.hpp"
#include "real_vector_caster.hpp"

namespace nb = nanobind;

namespace slp {

void bind_line2(nb::class_<Line2<double>>& cls) {
  using namespace nb::literals;

  using L = Line2<double>;

  cls.def(nb::init<const Eigen::Vector2d&, const Eigen::Vector2d&>(), "point"_a,
          "direction"_a, DOC(slp, Line2, Line2));

  cls.def("direction", &L::direction, DOC(slp, Line2, direction));
  cls.def("closest_point_to_origin", &L::closest_point_to_origin,
          DOC(slp, Line2, closest_point_to_origin));
  cls.def("set_value", &L::set_value, "point"_a, "direction"_a,
          DOC(slp, Line2, set_value));

  cls.def(
      "__eq__", [](const L& lhs, const L& rhs) { return lhs == rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, eq, 6));
}

}  // namespace slp
