// Copyright (c) Sleipnir contributors

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/operators.h>
#include <nanobind/stl/string.h>

#include <concepts>
#include <utility>

#include <sleipnir/autodiff/complex.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/submatrix.hpp>

#include "array_ufunc.hpp"
#include "complex_scalar.hpp"
#include "docstrings.hpp"
#include "for_each_type.hpp"
#include "real_scalar.hpp"
#include "real_scalar_comparisons.hpp"

namespace nb = nanobind;

#if defined(__APPLE__) && defined(__clang__) && __clang_major__ >= 10
#pragma clang diagnostic ignored "-Wself-assign-overloaded"
#elif defined(__clang__) && __clang_major__ >= 7
#pragma clang diagnostic ignored "-Wself-assign-overloaded"
#endif

namespace slp {

/// Bind unary math function.
template <typename F, typename... Args>
void def_unary_math(nb::module_& autodiff, const char* name, F&& f,
                    Args&&... args) {
  // Python real number overload. RealScalar rejects complex NumPy scalars,
  // which double's caster converts by dropping the imaginary part.
  autodiff.def(
      name, [=](RealScalar x) { return f(x.value); },
      std::forward<Args>(args)...);

  // Real overload
  autodiff.def(name, f, std::forward<Args>(args)...);

  // RealMatrix overload
  autodiff.def(
      name, [=](const RealMatrix<double>& x) { return x.cwise_transform(f); },
      std::forward<Args>(args)...);

  // RealSubmatrix overload
  autodiff.def(
      name,
      [=](const Submatrix<RealMatrix<double>>& x) {
        return x.cwise_transform(f);
      },
      std::forward<Args>(args)...);
}

/// Bind binary math function.
template <typename F, typename... Args>
void def_binary_math(nb::module_& autodiff, const char* name, F&& f,
                     Args&&... args) {
  using V = Real<double>;
  using Ts = type_list<RealScalar, const V&>;
  for_each_type_product<Ts, Ts>([&]<typename L, typename R> {
    if constexpr (std::same_as<L, const V&> && std::same_as<R, const V&>) {
      autodiff.def(name, f, std::forward<Args>(args)...);
    } else {
      autodiff.def(
          name,
          [=](L&& l, R&& r) { return f(unwrap_scalar(l), unwrap_scalar(r)); },
          std::forward<Args>(args)...);
    }
  });
}

/// Bind ternary math function.
template <typename F, typename... Args>
void def_ternary_math(nb::module_& autodiff, const char* name, F&& f,
                      Args&&... args) {
  using V = Real<double>;
  using Ts = type_list<RealScalar, const V&>;
  for_each_type_product<Ts, Ts, Ts>([&]<typename L, typename M, typename R> {
    if constexpr (std::same_as<L, const V&> && std::same_as<M, const V&> &&
                  std::same_as<R, const V&>) {
      autodiff.def(name, f, std::forward<Args>(args)...);
    } else {
      autodiff.def(
          name,
          [=](L&& l, M&& m, R&& r) {
            return f(unwrap_scalar(l), unwrap_scalar(m), unwrap_scalar(r));
          },
          std::forward<Args>(args)...);
    }
  });
}

/// Bind arithmetic operators between Real and Python real numbers.
///
/// RealScalar rejects complex NumPy scalars, so they reach the complex
/// overloads instead of dropping their imaginary part. nanobind's operator
/// templates need a C++ operator for the argument type, so these unwrap the
/// RealScalar themselves.
///
/// @param cls The Real class.
void def_real_scalar_arithmetic(nb::class_<Real<double>>& cls) {
  using namespace nb::literals;

  using V = Real<double>;
  using R = RealScalar;

  cls.def(
      "__mul__", [](const V& lhs, R rhs) { return lhs * rhs.value; },
      nb::is_operator(), "rhs"_a);
  cls.def(
      "__imul__", [](V& lhs, R rhs) -> V& { return lhs *= rhs.value; },
      nb::is_operator(), nb::rv_policy::move, "rhs"_a,
      DOC(slp, Real, operator, imul));
  cls.def(
      "__truediv__", [](const V& lhs, R rhs) { return lhs / rhs.value; },
      nb::is_operator(), "rhs"_a);
  cls.def(
      "__itruediv__", [](V& lhs, R rhs) -> V& { return lhs /= rhs.value; },
      nb::is_operator(), nb::rv_policy::move, "rhs"_a,
      DOC(slp, Real, operator, idiv));
  cls.def(
      "__add__", [](const V& lhs, R rhs) { return lhs + rhs.value; },
      nb::is_operator(), "rhs"_a);
  cls.def(
      "__iadd__", [](V& lhs, R rhs) -> V& { return lhs += rhs.value; },
      nb::is_operator(), nb::rv_policy::move, "rhs"_a,
      DOC(slp, Real, operator, iadd));
  cls.def(
      "__sub__", [](const V& lhs, R rhs) { return lhs - rhs.value; },
      nb::is_operator(), "rhs"_a);
  cls.def(
      "__isub__", [](V& lhs, R rhs) -> V& { return lhs -= rhs.value; },
      nb::is_operator(), nb::rv_policy::move, "rhs"_a,
      DOC(slp, Real, operator, isub));
  cls.def(
      "__rmul__", [](const V& rhs, R lhs) { return lhs.value * rhs; },
      nb::is_operator(), "lhs"_a);
  cls.def(
      "__rtruediv__", [](const V& rhs, R lhs) { return lhs.value / rhs; },
      nb::is_operator(), "lhs"_a);
  cls.def(
      "__radd__", [](const V& rhs, R lhs) { return lhs.value + rhs; },
      nb::is_operator(), "lhs"_a);
  cls.def(
      "__rsub__", [](const V& rhs, R lhs) { return lhs.value - rhs; },
      nb::is_operator(), "lhs"_a);
}

void bind_real(nb::module_& autodiff, nb::class_<Real<double>>& cls) {
  using namespace nb::literals;

  using V = Real<double>;

  cls.def(nb::init<>(), DOC(slp, Real, Real));
  // RealScalar rejects complex NumPy scalars and arrays, which double's caster
  // converts by dropping the imaginary part
  cls.def(
      "__init__",
      [](Real<double>* self, RealScalar value) {
        new (self) Real{value.value};
      },
      "value"_a, DOC(slp, Real, Real, 3));
  nb::implicitly_convertible<RealScalar, Real<double>>();
  cls.def(
      "set_value",
      [](Real<double>& self, RealScalar value) { self.set_value(value.value); },
      "value"_a, DOC(slp, Real, set_value));
  cls.def("value", &Real<double>::value, DOC(slp, Real, value));
  cls.def("type", &Real<double>::type, DOC(slp, Real, type));

  def_real_scalar_arithmetic(cls);
  for_each_type<nb::detail::self_t, int>([&]<typename T> {
    cls.def(nb::self * T(), "rhs"_a);
    cls.def(nb::self *= T(), "rhs"_a, DOC(slp, Real, operator, imul));
    cls.def(nb::self / T(), "rhs"_a);
    cls.def(nb::self /= T(), "rhs"_a, DOC(slp, Real, operator, idiv));
    cls.def(nb::self + T(), "rhs"_a);
    cls.def(nb::self += T(), "rhs"_a, DOC(slp, Real, operator, iadd));
    cls.def(nb::self - T(), "rhs"_a);
    cls.def(nb::self -= T(), "rhs"_a, DOC(slp, Real, operator, isub));
    if constexpr (!std::same_as<T, nb::detail::self_t>) {
      cls.def(T() * nb::self, "lhs"_a);
      cls.def(T() / nb::self, "lhs"_a);
      cls.def(T() + nb::self, "lhs"_a);
      cls.def(T() - nb::self, "lhs"_a);
    }
  });

  cls.def(
      "__add__",
      [](const Real<double>& lhs, const RealMatrix<double>& rhs) {
        return lhs + Real{rhs};
      },
      nb::is_operator(), "rhs"_a);
  cls.def(
      "__sub__",
      [](const Real<double>& lhs, const RealMatrix<double>& rhs) {
        return lhs - Real{rhs};
      },
      nb::is_operator(), "rhs"_a);
  cls.def(
      "__iadd__",
      [](Real<double>& lhs, const RealMatrix<double>& rhs) -> Real<double>& {
        return lhs += Real{rhs};
      },
      nb::is_operator(), nb::rv_policy::move, "rhs"_a,
      DOC(slp, Real, operator, iadd));
  cls.def(
      "__isub__",
      [](Real<double>& lhs, const RealMatrix<double>& rhs) -> Real<double>& {
        return lhs -= Real{rhs};
      },
      nb::is_operator(), nb::rv_policy::move, "rhs"_a,
      DOC(slp, Real, operator, isub));

  // Scalar-matrix multiplication and division with NumPy arrays. These are also
  // handled by __array_ufunc__ below, but type checkers only see these
  // overloads.
  cls.def(
      "__mul__",
      [](const Real<double>& lhs, Eigen::MatrixXd rhs) { return lhs * rhs; },
      nb::is_operator(), "rhs"_a);
  cls.def(
      "__imul__",
      [](const Real<double>& lhs, Eigen::MatrixXd rhs) { return lhs * rhs; },
      nb::is_operator(), "rhs"_a);
  cls.def(
      "__rmul__",
      [](const Real<double>& rhs, Eigen::MatrixXd lhs) { return lhs * rhs; },
      nb::is_operator(), "lhs"_a);
  cls.def(
      "__rtruediv__",
      [](const Real<double>& rhs, Eigen::MatrixXd lhs) { return lhs / rhs; },
      nb::is_operator(), "lhs"_a);
  cls.def(
      "__mul__",
      [](const Real<double>& lhs, Eigen::MatrixXcd rhs) { return lhs * rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 11));
  cls.def(
      "__imul__",
      [](const Real<double>& lhs, Eigen::MatrixXcd rhs) { return lhs * rhs; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, mul, 11));
  cls.def(
      "__rmul__",
      [](const Real<double>& rhs, Eigen::MatrixXcd lhs) { return lhs * rhs; },
      nb::is_operator(), "lhs"_a, DOC(slp, operator, mul, 10));
  cls.def(
      "__rtruediv__",
      [](const Real<double>& rhs, Eigen::MatrixXcd lhs) { return lhs / rhs; },
      nb::is_operator(), "lhs"_a, DOC(slp, operator, div, 5));

  // Arithmetic with constant complex numbers
  using C = ComplexScalar;
  cls.def(
      "__add__", [](const Real<double>& lhs, C rhs) { return lhs + rhs.value; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, add));
  cls.def(
      "__radd__",
      [](const Real<double>& rhs, C lhs) { return lhs.value + rhs; },
      nb::is_operator(), "lhs"_a, DOC(slp, operator, add, 2));
  cls.def(
      "__sub__", [](const Real<double>& lhs, C rhs) { return lhs - rhs.value; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, sub));
  cls.def(
      "__rsub__",
      [](const Real<double>& rhs, C lhs) { return lhs.value - rhs; },
      nb::is_operator(), "lhs"_a, DOC(slp, operator, sub, 2));
  cls.def(
      "__mul__", [](const Real<double>& lhs, C rhs) { return lhs * rhs.value; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, mul));
  cls.def(
      "__rmul__",
      [](const Real<double>& rhs, C lhs) { return lhs.value * rhs; },
      nb::is_operator(), "lhs"_a, DOC(slp, operator, mul, 2));
  cls.def(
      "__truediv__",
      [](const Real<double>& lhs, C rhs) { return lhs / rhs.value; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, div));
  cls.def(
      "__rtruediv__",
      [](const Real<double>& rhs, C lhs) { return lhs.value / rhs; },
      nb::is_operator(), "lhs"_a, DOC(slp, operator, div, 2));

  // In-place operators with constant complex numbers return a Complex. Type
  // checkers require each in-place operator to have the same overloads as its
  // binary operator.
  cls.def(
      "__iadd__",
      [](const Real<double>& lhs, C rhs) { return lhs + rhs.value; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, add));
  cls.def(
      "__isub__",
      [](const Real<double>& lhs, C rhs) { return lhs - rhs.value; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, sub));
  cls.def(
      "__imul__",
      [](const Real<double>& lhs, C rhs) { return lhs * rhs.value; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, mul));
  cls.def(
      "__itruediv__",
      [](const Real<double>& lhs, C rhs) { return lhs / rhs.value; },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, div));

  // NumPy ufuncs with a Real operand call its operators and autodiff functions
  def_array_ufunc(cls, autodiff);

  cls.def(
      "__pow__",
      [](const Real<double>& self, int power) { return pow(self, power); },
      nb::is_operator(), "power"_a, DOC(slp, pow, 5));
  cls.def(+nb::self);
  cls.def(-nb::self);
  cls.def("__abs__", &abs<double>, DOC(slp, abs, 2));

  // Comparison operators
  def_real_scalar_comparisons(cls);
  cls.def(
      "__eq__",
      [](const Real<double>& lhs, ComplexScalar rhs) {
        return lhs == rhs.value;
      },
      nb::is_operator(), "rhs"_a, DOC(slp, operator, eq, 4));
  for_each_type<nb::detail::self_t, int>([&]<typename T> {
    cls.def(nb::self == T(), "rhs"_a, DOC(slp, operator, eq, 13));
    cls.def(nb::self < T(), "rhs"_a, DOC(slp, operator, lt));
    cls.def(nb::self <= T(), "rhs"_a, DOC(slp, operator, le));
    cls.def(nb::self > T(), "rhs"_a, DOC(slp, operator, gt));
    cls.def(nb::self >= T(), "rhs"_a, DOC(slp, operator, ge));
    if constexpr (!std::same_as<T, nb::detail::self_t>) {
      cls.def(T() == nb::self, "lhs"_a, DOC(slp, operator, eq, 13));
      cls.def(T() < nb::self, "lhs"_a, DOC(slp, operator, lt));
      cls.def(T() <= nb::self, "lhs"_a, DOC(slp, operator, le));
      cls.def(T() > nb::self, "lhs"_a, DOC(slp, operator, gt));
      cls.def(T() >= nb::self, "lhs"_a, DOC(slp, operator, ge));
    }
  });

  // Math functions
  def_unary_math(autodiff, "abs", &abs<double>, "x"_a, DOC(slp, abs, 2));
  def_unary_math(autodiff, "acos", &acos<double>, "x"_a, DOC(slp, acos, 2));
  def_unary_math(autodiff, "asin", &asin<double>, "x"_a, DOC(slp, asin, 2));
  def_unary_math(autodiff, "atan", &atan<double>, "x"_a, DOC(slp, atan, 2));
  def_binary_math(autodiff, "atan2", &atan2<double>, "y"_a, "x"_a,
                  DOC(slp, atan2));
  def_unary_math(autodiff, "cbrt", &cbrt<double>, "x"_a, DOC(slp, cbrt));
  def_ternary_math(autodiff, "clamp", &clamp<double>, "x"_a, "lo"_a, "hi"_a,
                   DOC(slp, clamp));
  def_unary_math(autodiff, "cos", &cos<double>, "x"_a, DOC(slp, cos, 2));
  def_unary_math(autodiff, "cosh", &cosh<double>, "x"_a, DOC(slp, cosh, 2));
  def_unary_math(autodiff, "erf", &erf<double>, "x"_a, DOC(slp, erf));
  def_unary_math(autodiff, "exp", &exp<double>, "x"_a, DOC(slp, exp, 4));
  def_binary_math(autodiff, "hypot",
                  nb::overload_cast<const V&, const V&>(&hypot<double>), "x"_a,
                  "y"_a, DOC(slp, hypot, 3));
  def_ternary_math(
      autodiff, "hypot",
      nb::overload_cast<const V&, const V&, const V&>(&hypot<double>), "x"_a,
      "y"_a, "z"_a, DOC(slp, hypot, 4));
  autodiff.def(
      "if_else",
      [](const EqualityConstraints<double>& cond, const V& t, const V& f) {
        return if_else(cond, t, f);
      },
      "cond"_a, "t"_a, "f"_a, DOC(slp, if_else, 3));
  autodiff.def(
      "if_else",
      [](const InequalityConstraints<double>& cond, const V& t, const V& f) {
        return if_else(cond, t, f);
      },
      "cond"_a, "t"_a, "f"_a, DOC(slp, if_else, 4));
  def_unary_math(autodiff, "log", &log<double>, "x"_a, DOC(slp, log, 2));
  def_unary_math(autodiff, "log10", &log10<double>, "x"_a, DOC(slp, log10, 2));
  def_binary_math(autodiff, "max",
                  nb::overload_cast<const V&, const V&>(&max<double>), "a"_a,
                  "b"_a, DOC(slp, max));
  def_binary_math(autodiff, "min",
                  nb::overload_cast<const V&, const V&>(&min<double>), "a"_a,
                  "b"_a, DOC(slp, min));
  def_binary_math(autodiff, "pow",
                  nb::overload_cast<const V&, const V&>(&pow<double>), "base"_a,
                  "power"_a, DOC(slp, pow, 6));
  def_unary_math(autodiff, "sign", &sign<double>, "x"_a, DOC(slp, sign));
  def_unary_math(autodiff, "sin", &sin<double>, "x"_a, DOC(slp, sin, 2));
  def_unary_math(autodiff, "sinh", &sinh<double>, "x"_a, DOC(slp, sinh, 2));
  def_unary_math(autodiff, "sqrt", &sqrt<double>, "x"_a, DOC(slp, sqrt, 2));
  def_unary_math(autodiff, "tan", &tan<double>, "x"_a, DOC(slp, tan, 2));
  def_unary_math(autodiff, "tanh", &tanh<double>, "x"_a, DOC(slp, tanh, 2));
}

}  // namespace slp
