// Copyright (c) Sleipnir contributors

#include <nanobind/nanobind.h>
#include <nanobind/stl/function.h>

#include <functional>

#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/optimization/control/rk4.hpp>

#include "docstrings.hpp"
#include "state_components.hpp"

namespace nb = nanobind;

namespace slp {

void bind_rk4(nb::module_& optimization) {
  using namespace nb::literals;

  optimization.def(
      "rk4",
      [](const std::function<nb::object(nb::object, nb::object)>& f,
         const nb::object& x, const nb::object& u,
         const Real<double>& dt) { return rk4(f, x, u, dt); },
      nb::sig("def rk4[State, Input](f: collections.abc.Callable[[State, "
              "Input], object], x: State, u: Input, dt: "
              "sleipnir._sleipnir.autodiff.Real) -> State"),
      "f"_a, "x"_a, "u"_a, "dt"_a, DOC(slp, rk4));
}

}  // namespace slp
