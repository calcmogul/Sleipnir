// Copyright (c) Sleipnir contributors

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/chrono.h>
#include <nanobind/stl/function.h>

#include <chrono>
#include <format>
#include <functional>

#include <Eigen/Core>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/optimization/control/dynamics_type.hpp>
#include <sleipnir/optimization/control/ocp.hpp>
#include <sleipnir/optimization/control/timestep_method.hpp>
#include <sleipnir/optimization/control/transcription_method.hpp>
#include <sleipnir/optimization/problem.hpp>

#include "docstrings.hpp"
#include "real_vector_caster.hpp"
#include "small_vector_caster.hpp"
#include "state_components.hpp"

namespace nb = nanobind;

namespace nanobind::detail {

// nanobind's duration caster accepts a float in seconds as well as a
// timedelta, but its type annotation only advertises timedelta because float is
// an implicit conversion. Advertise float in the stub's input type so mypy
// accepts passing a float to the dt parameter of OCP's constructor,
// set_min_timestep(), and set_max_timestep().
template <>
class type_caster<std::chrono::duration<double>>
    : public duration_caster<std::chrono::duration<double>> {
 public:
  static constexpr auto Name =
      io_name("datetime.timedelta | float", "datetime.timedelta");
};

}  // namespace nanobind::detail

namespace slp {

namespace {

/// Converts a value to the same type as a state.
///
/// If the state is a vector, a scalar sets every element, and arrays are
/// converted to a RealMatrix. Other values are returned unchanged.
///
/// @param x The state.
/// @param value The value.
/// @return The converted value.
nb::object to_state(const nb::object& x, const nb::object& value) {
  if (!nb::isinstance<RealMatrix<double>>(x)) {
    return value;
  }

  if (Eigen::MatrixXd matrix; nb::try_cast(value, matrix)) {
    if (matrix.cols() != 1) {
      throw nb::value_error(
          std::format("Expected a column vector, got a {}x{} matrix.",
                      matrix.rows(), matrix.cols())
              .c_str());
    }
    return nb::cast(RealMatrix<double>{matrix});
  } else if (Real<double> scalar; nb::try_cast(value, scalar)) {
    RealMatrix<double> vector{nb::cast<const RealMatrix<double>&>(x).rows(), 1};
    for (auto& elem : vector) {
      elem = scalar;
    }
    return nb::cast(vector);
  } else {
    return value;
  }
}

constexpr const char* INIT_DOC =
    R"doc(Builds an optimization problem using system dynamics (explicit ODE or
discrete).

Pass num_states if the states are vectors. Pass make_state if the states contain
rotations or poses. rk4() documents the state types and their derivatives.

Args:
    num_states: The number of system states.
    make_state: Function that creates one state's decision variables in the
        given problem and returns the state.
    num_inputs: The number of system inputs.
    dt: The timestep for fixed-step integration.
    num_steps: The number of control points.
    dynamics: Function representing explicit ODE or discrete dynamics.
        <ul>
          <li>Explicit ODE: dx/dt = f(x, u)</li>
          <li>Discrete: xₖ₊₁ = f(xₖ, uₖ)</li>
        </ul>
    dynamics_type: The type of system dynamics.
    timestep_method: The timestep method.
    transcription_method: The transcription method.

Precondition:
    The states are vectors if the transcription method is direct
    collocation.)doc";

}  // namespace

void bind_ocp(nb::class_<OCP<double, nb::object>, Problem<double>>& cls) {
  using namespace nb::literals;

  cls.def(
      "__init__",
      [](OCP<double, nb::object>* self, int num_states, int num_inputs,
         std::chrono::duration<double> dt, int num_steps,
         const std::function<nb::object(nb::object, RealVector<double>)>&
             dynamics,
         DynamicsType dynamics_type, TimestepMethod timestep_method,
         TranscriptionMethod transcription_method) {
        new (self) OCP<double, nb::object>{num_states,
                                           num_inputs,
                                           dt,
                                           num_steps,
                                           dynamics,
                                           dynamics_type,
                                           timestep_method,
                                           transcription_method};
      },
      nb::sig("def __init__(self: OCP[sleipnir._sleipnir.autodiff.RealMatrix], "
              "num_states: int, num_inputs: "
              "int, dt: datetime.timedelta | float, num_steps: int, "
              "dynamics: collections.abc.Callable[["
              "sleipnir._sleipnir.autodiff.RealMatrix, "
              "sleipnir._sleipnir.autodiff.RealMatrix], "
              "sleipnir._sleipnir.autodiff.RealMatrix], "
              "dynamics_type: DynamicsType = ..., timestep_method: "
              "TimestepMethod = ..., transcription_method: "
              "TranscriptionMethod = ...) -> None"),
      "num_states"_a, "num_inputs"_a, "dt"_a, "num_steps"_a, "dynamics"_a,
      "dynamics_type"_a = DynamicsType::EXPLICIT_ODE,
      "timestep_method"_a = TimestepMethod::FIXED,
      "transcription_method"_a = TranscriptionMethod::DIRECT_TRANSCRIPTION,
      INIT_DOC);
  cls.def(
      "__init__",
      [](nb::pointer_and_handle<OCP<double, nb::object>> self,
         const std::function<nb::object(nb::object)>& make_state,
         int num_inputs, std::chrono::duration<double> dt, int num_steps,
         const std::function<nb::object(nb::object, RealVector<double>)>&
             dynamics,
         DynamicsType dynamics_type, TimestepMethod timestep_method,
         TranscriptionMethod transcription_method) {
        // The constructor passes the partially constructed problem to
        // make_state(). Its Problem base class is constructed by then, so mark
        // the Python object as usable but not destructible.
        auto make = [&](Problem<double>&) {
          nb::inst_set_state(self.h, true, false);
          return make_state(nb::borrow(self.h));
        };
        try {
          new (self.p) OCP<double, nb::object>{make,
                                               num_inputs,
                                               dt,
                                               num_steps,
                                               dynamics,
                                               dynamics_type,
                                               timestep_method,
                                               transcription_method};
        } catch (...) {
          nb::inst_set_state(self.h, false, false);
          throw;
        }
      },
      nb::sig("def __init__(self, make_state: "
              "collections.abc.Callable[[Problem], State], num_inputs: "
              "int, dt: datetime.timedelta | float, num_steps: int, "
              "dynamics: collections.abc.Callable[[State, "
              "sleipnir._sleipnir.autodiff.RealMatrix], object], "
              "dynamics_type: DynamicsType = ..., timestep_method: "
              "TimestepMethod = ..., transcription_method: "
              "TranscriptionMethod = ...) -> None"),
      "make_state"_a, "num_inputs"_a, "dt"_a, "num_steps"_a, "dynamics"_a,
      "dynamics_type"_a = DynamicsType::EXPLICIT_ODE,
      "timestep_method"_a = TimestepMethod::FIXED,
      "transcription_method"_a = TranscriptionMethod::DIRECT_TRANSCRIPTION,
      INIT_DOC);

  cls.def(
      "constrain_initial_state",
      [](OCP<double, nb::object>& self, const nb::object& initial_state) {
        self.constrain_initial_state(
            to_state(self.initial_state(), initial_state));
      },
      nb::sig("def constrain_initial_state(self, initial_state: State | "
              "sleipnir._sleipnir.autodiff.Real | "
              "sleipnir._sleipnir.autodiff.RealMatrix | "
              "numpy.typing.NDArray[numpy.float64]) -> None"),
      "initial_state"_a, DOC(slp, OCP, constrain_initial_state));
  cls.def(
      "constrain_final_state",
      [](OCP<double, nb::object>& self, const nb::object& final_state) {
        self.constrain_final_state(to_state(self.final_state(), final_state));
      },
      nb::sig("def constrain_final_state(self, final_state: State | "
              "sleipnir._sleipnir.autodiff.Real | "
              "sleipnir._sleipnir.autodiff.RealMatrix | "
              "numpy.typing.NDArray[numpy.float64]) -> None"),
      "final_state"_a, DOC(slp, OCP, constrain_final_state));

  cls.def(
      "for_each_step",
      [](OCP<double, nb::object>& self,
         const std::function<void(nb::object, RealVector<double>)>& callback) {
        self.for_each_step(
            [&](const nb::object& x, const RealVector<double>& u) {
              callback(x, u);
            });
      },
      nb::sig(
          "def for_each_step(self, callback: collections.abc.Callable[[State, "
          "sleipnir._sleipnir.autodiff.RealMatrix], None]) -> None"),
      "callback"_a, DOC(slp, OCP, for_each_step));

  cls.def("set_lower_input_bound",
          &OCP<double, nb::object>::set_lower_input_bound<double>,
          "lower_bound"_a, DOC(slp, OCP, set_lower_input_bound));
  cls.def("set_lower_input_bound",
          &OCP<double, nb::object>::set_lower_input_bound<int>, "lower_bound"_a,
          DOC(slp, OCP, set_lower_input_bound));
  cls.def("set_lower_input_bound",
          &OCP<double, nb::object>::set_lower_input_bound<Real<double>>,
          "lower_bound"_a, DOC(slp, OCP, set_lower_input_bound));
  cls.def(
      "set_lower_input_bound",
      [](OCP<double, nb::object>& self, nb::DRef<Eigen::MatrixXd> lower_bound) {
        if (lower_bound.cols() != 1) {
          throw nb::value_error(
              std::format("Expected a column vector, got a {}x{} matrix.",
                          lower_bound.rows(), lower_bound.cols())
                  .c_str());
        }
        self.set_lower_input_bound(lower_bound.col(0));
      },
      "lower_bound"_a, DOC(slp, OCP, set_lower_input_bound));
  cls.def("set_lower_input_bound",
          &OCP<double, nb::object>::set_lower_input_bound<RealVector<double>>,
          "lower_bound"_a, DOC(slp, OCP, set_lower_input_bound));

  cls.def("set_upper_input_bound",
          &OCP<double, nb::object>::set_upper_input_bound<double>,
          "upper_bound"_a, DOC(slp, OCP, set_upper_input_bound));
  cls.def("set_upper_input_bound",
          &OCP<double, nb::object>::set_upper_input_bound<int>, "upper_bound"_a,
          DOC(slp, OCP, set_upper_input_bound));
  cls.def("set_upper_input_bound",
          &OCP<double, nb::object>::set_upper_input_bound<Real<double>>,
          "upper_bound"_a, DOC(slp, OCP, set_upper_input_bound));
  cls.def(
      "set_upper_input_bound",
      [](OCP<double, nb::object>& self, nb::DRef<Eigen::MatrixXd> upper_bound) {
        if (upper_bound.cols() != 1) {
          throw nb::value_error(
              std::format("Expected a column vector, got a {}x{} matrix.",
                          upper_bound.rows(), upper_bound.cols())
                  .c_str());
        }
        self.set_upper_input_bound(upper_bound.col(0));
      },
      "upper_bound"_a, DOC(slp, OCP, set_upper_input_bound));
  cls.def("set_upper_input_bound",
          &OCP<double, nb::object>::set_upper_input_bound<RealVector<double>>,
          "upper_bound"_a, DOC(slp, OCP, set_upper_input_bound));

  cls.def("set_min_timestep", &OCP<double, nb::object>::set_min_timestep,
          "min_timestep"_a, DOC(slp, OCP, set_min_timestep));
  cls.def("set_max_timestep", &OCP<double, nb::object>::set_max_timestep,
          "max_timestep"_a, DOC(slp, OCP, set_max_timestep));

  cls.def("U", &OCP<double, nb::object>::U, DOC(slp, OCP, U));
  cls.def("dt", &OCP<double, nb::object>::dt, DOC(slp, OCP, dt));

  cls.def(
      "X", [](OCP<double, nb::object>& self) { return self.X(); },
      nb::sig("def X(self) -> list[State]"), DOC(slp, OCP, X));
  cls.def("initial_state", &OCP<double, nb::object>::initial_state,
          nb::sig("def initial_state(self) -> State"),
          DOC(slp, OCP, initial_state));
  cls.def("final_state", &OCP<double, nb::object>::final_state,
          nb::sig("def final_state(self) -> State"),
          DOC(slp, OCP, final_state));
}

}  // namespace slp
