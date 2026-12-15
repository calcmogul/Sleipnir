// Copyright (c) Sleipnir contributors

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/operators.h>
#include <nanobind/stl/complex.h>

#include <complex>
#include <concepts>
#include <utility>

#include <Eigen/Core>
#include <sleipnir/autodiff/complex.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/submatrix.hpp>

#include "array_ufunc.hpp"
#include "complex_scalar.hpp"
#include "docstrings.hpp"
#include "for_each_type.hpp"
#include "real_scalar.hpp"

namespace nb = nanobind;

namespace slp {

/// Bind unary math function of a Complex.
template <typename F, typename... Args>
void def_complex_unary_math(nb::module_& autodiff, const char* name, F&& f,
                            Args&&... args) {
  // Python complex number overload
  autodiff.def(
      name, [=](ComplexScalar x) { return f(Complex{x.value}); },
      std::forward<Args>(args)...);

  // Complex overload
  autodiff.def(name, f, std::forward<Args>(args)...);

  // ComplexMatrix overload
  autodiff.def(
      name,
      [=](const ComplexMatrix<double>& x) { return x.cwise_transform(f); },
      std::forward<Args>(args)...);

  // ComplexSubmatrix overload
  autodiff.def(
      name,
      [=](const Submatrix<ComplexMatrix<double>>& x) {
        return x.cwise_transform(f);
      },
      std::forward<Args>(args)...);
}

void bind_complex(nb::module_& autodiff, nb::class_<Complex<double>>& cls) {
  using namespace nb::literals;

  using C = Complex<double>;
  using V = Real<double>;

  cls.def(nb::init<>(), DOC(slp, Complex, Complex));
  // The complex constructor comes before the Real one so that NumPy complex
  // scalars, which convert to float with a warning, keep their imaginary part
  cls.def(nb::init<std::complex<double>>(), "value"_a,
          DOC(slp, Complex, Complex, 6));
  cls.def(nb::init<const V&>(), "real"_a, DOC(slp, Complex, Complex, 7));
  cls.def(nb::init<V, V>(), "real"_a, "imag"_a, DOC(slp, Complex, Complex, 8));
  cls.def("set_value", &C::set_value, "value"_a, DOC(slp, Complex, set_value));
  cls.def("value", &C::value, DOC(slp, Complex, value));
  cls.def("type", &C::type, DOC(slp, Complex, type));

  // Python can't enforce const references, so the parts are returned by value.
  // They're handles to the same expressions.
  cls.def(
      "real", [](const C& self) { return V{self.real()}; },
      DOC(slp, Complex, real));
  cls.def(
      "imag", [](const C& self) { return V{self.imag()}; },
      DOC(slp, Complex, imag));

  // Arithmetic with scalars. ComplexScalar comes first so that nanobind's
  // second overload pass converts complex NumPy scalars directly instead of
  // implicitly converting them to Complex.
  for_each_type<ComplexScalar, RealScalar, const V&, const C&>([&]<typename T> {
    cls.def(
        "__mul__", [](const C& lhs, T rhs) { return lhs * unwrap_scalar(rhs); },
        nb::is_operator(), "rhs"_a);
    cls.def(
        "__imul__",
        [](C& lhs, T rhs) -> C& { return lhs *= unwrap_scalar(rhs); },
        nb::is_operator(), nb::rv_policy::move, "rhs"_a,
        DOC(slp, Complex, operator, imul));
    cls.def(
        "__truediv__",
        [](const C& lhs, T rhs) { return lhs / unwrap_scalar(rhs); },
        nb::is_operator(), "rhs"_a);
    cls.def(
        "__itruediv__",
        [](C& lhs, T rhs) -> C& { return lhs /= unwrap_scalar(rhs); },
        nb::is_operator(), nb::rv_policy::move, "rhs"_a,
        DOC(slp, Complex, operator, idiv));
    cls.def(
        "__add__", [](const C& lhs, T rhs) { return lhs + unwrap_scalar(rhs); },
        nb::is_operator(), "rhs"_a);
    cls.def(
        "__iadd__",
        [](C& lhs, T rhs) -> C& { return lhs += unwrap_scalar(rhs); },
        nb::is_operator(), nb::rv_policy::move, "rhs"_a,
        DOC(slp, Complex, operator, iadd));
    cls.def(
        "__sub__", [](const C& lhs, T rhs) { return lhs - unwrap_scalar(rhs); },
        nb::is_operator(), "rhs"_a);
    cls.def(
        "__isub__",
        [](C& lhs, T rhs) -> C& { return lhs -= unwrap_scalar(rhs); },
        nb::is_operator(), nb::rv_policy::move, "rhs"_a,
        DOC(slp, Complex, operator, isub));
    if constexpr (!std::same_as<T, const C&>) {
      cls.def(
          "__rmul__",
          [](const C& rhs, T lhs) { return unwrap_scalar(lhs) * rhs; },
          nb::is_operator(), "lhs"_a);
      cls.def(
          "__rtruediv__",
          [](const C& rhs, T lhs) { return unwrap_scalar(lhs) / rhs; },
          nb::is_operator(), "lhs"_a);
      cls.def(
          "__radd__",
          [](const C& rhs, T lhs) { return unwrap_scalar(lhs) + rhs; },
          nb::is_operator(), "lhs"_a);
      cls.def(
          "__rsub__",
          [](const C& rhs, T lhs) { return unwrap_scalar(lhs) - rhs; },
          nb::is_operator(), "lhs"_a);
    }
  });

  // Addition and subtraction with real matrices require a 1x1 matrix
  for_each_type<const RealMatrix<double>&,
                const Submatrix<RealMatrix<double>>&>([&]<typename T> {
    cls.def(
        "__add__", [](const C& lhs, T rhs) { return lhs + V{rhs}; },
        nb::is_operator(), "rhs"_a);
    cls.def(
        "__iadd__", [](C& lhs, T rhs) -> C& { return lhs += V{rhs}; },
        nb::is_operator(), nb::rv_policy::move, "rhs"_a,
        DOC(slp, Complex, operator, iadd));
    cls.def(
        "__sub__", [](const C& lhs, T rhs) { return lhs - V{rhs}; },
        nb::is_operator(), "rhs"_a);
    cls.def(
        "__isub__", [](C& lhs, T rhs) -> C& { return lhs -= V{rhs}; },
        nb::is_operator(), nb::rv_policy::move, "rhs"_a,
        DOC(slp, Complex, operator, isub));
    cls.def(
        "__radd__", [](const C& rhs, T lhs) { return V{lhs} + rhs; },
        nb::is_operator(), "lhs"_a);
    cls.def(
        "__rsub__", [](const C& rhs, T lhs) { return V{lhs} - rhs; },
        nb::is_operator(), "lhs"_a);
  });

  // Scalar-matrix multiplication and division with real matrices and NumPy
  // arrays. In-place multiplication returns a ComplexMatrix. Type checkers
  // require each in-place operator to have the same overloads as its binary
  // operator.
  for_each_type<const RealMatrix<double>&, Eigen::MatrixXd, Eigen::MatrixXcd>(
      [&]<typename T> {
        cls.def(
            "__mul__", [](const C& lhs, T rhs) { return lhs * rhs; },
            nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 11));
        cls.def(
            "__imul__", [](const C& lhs, T rhs) { return lhs * rhs; },
            nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 11));
        cls.def(
            "__rmul__", [](const C& rhs, T lhs) { return lhs * rhs; },
            nb::is_operator(), "lhs"_a, DOC(slp, operator, mul, 10));
        if constexpr (!std::same_as<T, const RealMatrix<double>&>) {
          cls.def(
              "__rtruediv__", [](const C& rhs, T lhs) { return lhs / rhs; },
              nb::is_operator(), "lhs"_a, DOC(slp, operator, div, 5));
        }
      });

  // NumPy ufuncs with a Complex operand call its operators and autodiff
  // functions
  def_array_ufunc(cls, autodiff);

  cls.def(
      "__pow__", [](const C& self, int power) { return pow(self, power); },
      nb::is_operator(), "power"_a, DOC(slp, pow, 2));
  cls.def(+nb::self);
  cls.def(-nb::self);
  cls.def("__abs__", nb::overload_cast<const C&>(&abs<C>), DOC(slp, abs));

  // Comparison operators
  for_each_type<ComplexScalar, RealScalar, const V&, const C&>([&]<typename T> {
    if constexpr (std::same_as<T, const C&>) {
      cls.def(
          "__eq__", [](const C& lhs, T rhs) { return lhs == rhs; },
          nb::is_operator(), "rhs"_a, DOC(slp, operator, eq));
    } else {
      cls.def(
          "__eq__",
          [](const C& lhs, T rhs) { return lhs == unwrap_scalar(rhs); },
          nb::is_operator(), "rhs"_a, DOC(slp, operator, eq, 2));
    }
  });

  // Math functions
  def_complex_unary_math(autodiff, "abs", nb::overload_cast<const C&>(&abs<C>),
                         "x"_a, DOC(slp, abs));
  def_complex_unary_math(autodiff, "acos",
                         nb::overload_cast<const C&>(&acos<C>), "x"_a,
                         DOC(slp, acos));
  def_complex_unary_math(autodiff, "arg", &arg<double>, "x"_a, DOC(slp, arg));
  def_complex_unary_math(autodiff, "asin",
                         nb::overload_cast<const C&>(&asin<C>), "x"_a,
                         DOC(slp, asin));
  def_complex_unary_math(autodiff, "atan",
                         nb::overload_cast<const C&>(&atan<C>), "x"_a,
                         DOC(slp, atan));
  def_complex_unary_math(autodiff, "conj", &conj<double>, "x"_a,
                         DOC(slp, conj));
  def_complex_unary_math(autodiff, "cos", nb::overload_cast<const C&>(&cos<C>),
                         "x"_a, DOC(slp, cos));
  def_complex_unary_math(autodiff, "cosh",
                         nb::overload_cast<const C&>(&cosh<C>), "x"_a,
                         DOC(slp, cosh));
  def_complex_unary_math(autodiff, "exp", nb::overload_cast<const C&>(&exp<C>),
                         "x"_a, DOC(slp, exp));
  autodiff.def(
      "if_else",
      [](const EqualityConstraints<double>& cond, const C& t, const C& f) {
        return if_else(cond, t, f);
      },
      "cond"_a, "t"_a, "f"_a, DOC(slp, if_else));
  autodiff.def(
      "if_else",
      [](const InequalityConstraints<double>& cond, const C& t, const C& f) {
        return if_else(cond, t, f);
      },
      "cond"_a, "t"_a, "f"_a, DOC(slp, if_else, 2));
  def_complex_unary_math(autodiff, "imag", &imag<double>, "x"_a,
                         DOC(slp, imag));
  def_complex_unary_math(autodiff, "log", nb::overload_cast<const C&>(&log<C>),
                         "x"_a, DOC(slp, log));
  def_complex_unary_math(autodiff, "log10",
                         nb::overload_cast<const C&>(&log10<C>), "x"_a,
                         DOC(slp, log10));
  using RealScalars = type_list<RealScalar, const V&>;
  for_each_type_product<RealScalars, RealScalars>([&]<typename M, typename A> {
    autodiff.def(
        "polar",
        [](M magnitude, A angle) {
          return polar<double>(unwrap_scalar(magnitude), unwrap_scalar(angle));
        },
        "magnitude"_a, "angle"_a, DOC(slp, polar));
  });
  // The int power comes before RealScalar so that integral powers multiply the
  // base by itself
  for_each_type<int, ComplexScalar, RealScalar, const V&>([&]<typename T> {
    autodiff.def(
        "pow",
        [](const C& base, T power) { return pow(base, unwrap_scalar(power)); },
        "base"_a, "power"_a, DOC(slp, pow, 2));
    if constexpr (!std::same_as<T, int>) {
      autodiff.def(
          "pow",
          [](T base, const C& power) {
            return pow(unwrap_scalar(base), power);
          },
          "base"_a, "power"_a, DOC(slp, pow));
    }
  });
  autodiff.def("pow", nb::overload_cast<const C&, const C&>(&pow<C>), "base"_a,
               "power"_a, DOC(slp, pow, 3));
  def_complex_unary_math(autodiff, "real", &real<double>, "x"_a,
                         DOC(slp, real));
  def_complex_unary_math(autodiff, "sin", nb::overload_cast<const C&>(&sin<C>),
                         "x"_a, DOC(slp, sin));
  def_complex_unary_math(autodiff, "sinh",
                         nb::overload_cast<const C&>(&sinh<C>), "x"_a,
                         DOC(slp, sinh));
  def_complex_unary_math(autodiff, "sqrt",
                         nb::overload_cast<const C&>(&sqrt<C>), "x"_a,
                         DOC(slp, sqrt));
  def_complex_unary_math(autodiff, "tan", nb::overload_cast<const C&>(&tan<C>),
                         "x"_a, DOC(slp, tan));
  def_complex_unary_math(autodiff, "tanh",
                         nb::overload_cast<const C&>(&tanh<C>), "x"_a,
                         DOC(slp, tanh));
}

}  // namespace slp
