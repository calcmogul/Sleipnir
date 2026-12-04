// Copyright (c) Sleipnir contributors

#pragma once

#include <stdint.h>

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <initializer_list>
#include <ranges>
#include <source_location>
#include <string_view>
#include <type_traits>
#include <utility>

#include <Eigen/Core>
#include <gch/small_vector.hpp>

#include "sleipnir/autodiff/detail/entry.hpp"
#include "sleipnir/autodiff/detail/expression.hpp"
#include "sleipnir/autodiff/detail/expression_functions.hpp"
#include "sleipnir/autodiff/detail/expression_graph.hpp"
#include "sleipnir/autodiff/detail/sleipnir_base.hpp"
#include "sleipnir/autodiff/expression_type.hpp"
#include "sleipnir/autodiff/matrix_fwd.hpp"
#include "sleipnir/util/assert.hpp"
#include "sleipnir/util/concepts.hpp"

#ifndef SLEIPNIR_DISABLE_DIAGNOSTICS
#include "sleipnir/util/detail/print.hpp"
#endif

namespace slp {

// Forward declarations for friend declarations in Real

template <typename Scalar>
class Real;

template <typename Scalar>
struct EqualityConstraints;

template <typename Scalar>
struct InequalityConstraints;

namespace detail {

enum class ExpressionRole : uint8_t;

template <typename Scalar>
gch::small_vector<std::string_view> replaceable_nonsmooth_functions(
    const Real<Scalar>& x, ExpressionRole role);

template <typename Scalar>
Matrix<Real<Scalar>, Dynamic, 1> gradient_tree(
    const detail::ExpressionGraph<Scalar>& top_list,
    const Matrix<Real<Scalar>, Dynamic, 1>& wrt);

}  // namespace detail

template <typename Scalar, int UpLo = Eigen::Lower | Eigen::Upper>
  requires(UpLo == Eigen::Lower) || (UpLo == (Eigen::Lower | Eigen::Upper))
class Hessian;

template <typename Scalar>
class Jacobian;

template <typename Scalar>
class Problem;

/// A real-valued autodiff expression.
///
/// @tparam Scalar_ Scalar type.
template <typename Scalar_>
class Real : public detail::SleipnirBase {
 public:
  /// Scalar type alias.
  using Scalar = Scalar_;

  /// Constructs a linear Real with a value of zero.
  Real() = default;

  /// Constructs an empty Real.
  explicit constexpr Real(std::nullptr_t) : expr{nullptr} {}

  /// Constructs a Real from a scalar type.
  ///
  /// @param value The value of the Real.
  // NOLINTNEXTLINE(google-explicit-constructor)
  Real(Scalar value)
    requires(!MatrixLike<Scalar>)
      : expr{detail::make_expression_ptr<detail::ConstantExpression<Scalar>>(
            value)} {}

  /// Constructs a Real from a floating-point type.
  ///
  /// @param value The value of the Real.
  // NOLINTNEXTLINE(google-explicit-constructor)
  Real(std::floating_point auto value)
      : expr{detail::make_expression_ptr<detail::ConstantExpression<Scalar>>(
            Scalar(value))} {}

  /// Constructs a Real from an integral type.
  ///
  /// @param value The value of the Real.
  // NOLINTNEXTLINE(google-explicit-constructor)
  Real(std::integral auto value)
      : expr{detail::make_expression_ptr<detail::ConstantExpression<Scalar>>(
            Scalar(value))} {}

  /// Constructs a Real pointing to the specified expression.
  ///
  /// @param expr The autodiff variable.
  explicit Real(const detail::ExpressionPtr<Scalar>& expr) : expr{expr} {}

  /// Constructs a Real pointing to the specified expression.
  ///
  /// @param expr The autodiff variable.
  explicit constexpr Real(detail::ExpressionPtr<Scalar>&& expr)
      : expr{std::move(expr)} {}

  /// Assignment operator for scalar.
  ///
  /// @param value The value of the Real.
  /// @return This variable.
  Real<Scalar>& operator=(RealScalarLike auto value) {
    expr =
        detail::make_expression_ptr<detail::ConstantExpression<Scalar>>(value);
    m_graph_initialized = false;

    return *this;
  }

  /// Sets Real's internal value.
  ///
  /// @param value The value of the Real.
  void set_value(Scalar value) {
#ifndef SLEIPNIR_DISABLE_DIAGNOSTICS
    if (!expr->is_leaf) {
      auto location = std::source_location::current();
      detail::println(
          stderr,
          "WARNING: {}:{}: {}: Modified the value of a dependent variable",
          location.file_name(), location.line(), location.function_name());
    }
#endif
    expr->val = Scalar(value);
  }

  /// Returns the value of this variable.
  ///
  /// @return The value of this variable.
  Scalar value() {
    if (!m_graph_initialized) {
      m_graph = detail::topological_sort(expr);
      m_graph_initialized = true;
    }
    detail::update_values(m_graph);

    return Scalar(expr->val);
  }

  /// Returns the type of this expression (constant, linear, quadratic, or
  /// nonlinear).
  ///
  /// @return The type of this expression.
  ExpressionType type() const { return expr->type(); }

  /// Real-scalar multiplication operator.
  ///
  /// @tparam RHS Operator right-hand side type.
  /// @param lhs Operator left-hand side.
  /// @param rhs Operator right-hand side.
  /// @return Result of multiplication.
  template <detail::RealOperand<Scalar> RHS>
  friend Real operator*(const Real& lhs, const RHS& rhs) {
    const Real& r = rhs;
    return Real{lhs.expr * r.expr};
  }

  /// Scalar-Real multiplication operator.
  ///
  /// @tparam LHS Operator left-hand side type.
  /// @param lhs Operator left-hand side.
  /// @param rhs Operator right-hand side.
  /// @return Result of multiplication.
  template <detail::RealOperand<Scalar> LHS>
    requires(!SleipnirType<LHS>)
  friend Real operator*(const LHS& lhs, const Real& rhs) {
    return Real{lhs} * rhs;
  }

  /// Real compound multiplication operator.
  ///
  /// @tparam RHS Operator right-hand side type: a RealOperand, or a matrix
  ///     of autodiff expressions that converts to a Real.
  /// @param rhs Operator right-hand side.
  /// @return Result of multiplication.
  template <typename RHS>
    requires detail::RealOperand<RHS, Scalar> ||
             std::convertible_to<const RHS&, Real>
  Real& operator*=(const RHS& rhs) {
    const Real& r = rhs;
    *this = *this * r;
    return *this;
  }

  /// Real-scalar division operator.
  ///
  /// @tparam RHS Operator right-hand side type.
  /// @param lhs Operator left-hand side.
  /// @param rhs Operator right-hand side.
  /// @return Result of division.
  template <detail::RealOperand<Scalar> RHS>
  friend Real operator/(const Real& lhs, const RHS& rhs) {
    const Real& r = rhs;
    return Real{lhs.expr / r.expr};
  }

  /// Scalar-Real division operator.
  ///
  /// @tparam LHS Operator left-hand side type.
  /// @param lhs Operator left-hand side.
  /// @param rhs Operator right-hand side.
  /// @return Result of division.
  template <detail::RealOperand<Scalar> LHS>
    requires(!SleipnirType<LHS>)
  friend Real operator/(const LHS& lhs, const Real& rhs) {
    return Real{lhs} / rhs;
  }

  /// Real compound division operator.
  ///
  /// @tparam RHS Operator right-hand side type: a RealOperand, or a matrix
  ///     of autodiff expressions that converts to a Real.
  /// @param rhs Operator right-hand side.
  /// @return Result of division.
  template <typename RHS>
    requires detail::RealOperand<RHS, Scalar> ||
             std::convertible_to<const RHS&, Real>
  Real& operator/=(const RHS& rhs) {
    const Real& r = rhs;
    *this = *this / r;
    return *this;
  }

  /// Real-scalar addition operator.
  ///
  /// @tparam RHS Operator right-hand side type.
  /// @param lhs Operator left-hand side.
  /// @param rhs Operator right-hand side.
  /// @return Result of addition.
  template <detail::RealOperand<Scalar> RHS>
  friend Real operator+(const Real& lhs, const RHS& rhs) {
    const Real& r = rhs;
    return Real{lhs.expr + r.expr};
  }

  /// Scalar-Real addition operator.
  ///
  /// @tparam LHS Operator left-hand side type.
  /// @param lhs Operator left-hand side.
  /// @param rhs Operator right-hand side.
  /// @return Result of addition.
  template <detail::RealOperand<Scalar> LHS>
    requires(!SleipnirType<LHS>)
  friend Real operator+(const LHS& lhs, const Real& rhs) {
    return Real{lhs} + rhs;
  }

  /// Real compound addition operator.
  ///
  /// @tparam RHS Operator right-hand side type: a RealOperand, or a matrix
  ///     of autodiff expressions that converts to a Real.
  /// @param rhs Operator right-hand side.
  /// @return Result of addition.
  template <typename RHS>
    requires detail::RealOperand<RHS, Scalar> ||
             std::convertible_to<const RHS&, Real>
  Real& operator+=(const RHS& rhs) {
    const Real& r = rhs;
    *this = *this + r;
    return *this;
  }

  /// Real-scalar subtraction operator.
  ///
  /// @tparam RHS Operator right-hand side type.
  /// @param lhs Operator left-hand side.
  /// @param rhs Operator right-hand side.
  /// @return Result of subtraction.
  template <detail::RealOperand<Scalar> RHS>
  friend Real operator-(const Real& lhs, const RHS& rhs) {
    const Real& r = rhs;
    return Real{lhs.expr - r.expr};
  }

  /// Scalar-Real subtraction operator.
  ///
  /// @tparam LHS Operator left-hand side type.
  /// @param lhs Operator left-hand side.
  /// @param rhs Operator right-hand side.
  /// @return Result of subtraction.
  template <detail::RealOperand<Scalar> LHS>
    requires(!SleipnirType<LHS>)
  friend Real operator-(const LHS& lhs, const Real& rhs) {
    return Real{lhs} - rhs;
  }

  /// Real compound subtraction operator.
  ///
  /// @tparam RHS Operator right-hand side type: a RealOperand, or a matrix
  ///     of autodiff expressions that converts to a Real.
  /// @param rhs Operator right-hand side.
  /// @return Result of subtraction.
  template <typename RHS>
    requires detail::RealOperand<RHS, Scalar> ||
             std::convertible_to<const RHS&, Real>
  Real& operator-=(const RHS& rhs) {
    const Real& r = rhs;
    *this = *this - r;
    return *this;
  }

  /// Unary plus operator.
  ///
  /// @param lhs Operand for unary plus.
  friend Real operator+(const Real& lhs) { return lhs; }

  /// Unary minus operator.
  ///
  /// @param lhs Operand for unary minus.
  friend Real operator-(const Real& lhs) { return Real{-lhs.expr}; }

 private:
  /// The expression node
  detail::ExpressionPtr<Scalar> expr =
      detail::make_expression_ptr<detail::DecisionVariableExpression<Scalar>>();

  /// Used to update the value of this variable based on the values of its
  /// dependent variables
  detail::ExpressionGraph<Scalar> m_graph;

  /// Used for lazy initialization of m_graph
  bool m_graph_initialized = false;

  template <typename Scalar>
  friend Real<Scalar> abs(const Real<Scalar>& x);
  template <typename Scalar>
  friend Real<Scalar> acos(const Real<Scalar>& x);
  template <typename Scalar>
  friend Real<Scalar> asin(const Real<Scalar>& x);
  template <typename Scalar>
  friend Real<Scalar> atan(const Real<Scalar>& x);
  template <typename Scalar>
  friend Real<Scalar> atan2(const RealScalarLike auto& y,
                            const Real<Scalar>& x);
  template <typename Scalar>
  friend Real<Scalar> atan2(const Real<Scalar>& y,
                            const RealScalarLike auto& x);
  template <typename Scalar>
  friend Real<Scalar> atan2(const Real<Scalar>& y, const Real<Scalar>& x);
  template <typename Scalar>
  friend Real<Scalar> cbrt(const Real<Scalar>& x);
  template <typename Scalar>
  friend Real<Scalar> clamp(const Real<Scalar>& x,
                            const std::type_identity_t<Real<Scalar>>& lo,
                            const std::type_identity_t<Real<Scalar>>& hi);
  template <typename Scalar>
  friend Real<Scalar> cos(const Real<Scalar>& x);
  template <typename Scalar>
  friend Real<Scalar> cosh(const Real<Scalar>& x);
  template <typename Scalar>
  friend Real<Scalar> erf(const Real<Scalar>& x);
  template <typename Scalar>
  friend Real<Scalar> exp(const Real<Scalar>& x);
  template <typename Scalar>
  friend Real<Scalar> hypot(const RealScalarLike auto& x,
                            const Real<Scalar>& y);
  template <typename Scalar>
  friend Real<Scalar> hypot(const Real<Scalar>& x,
                            const RealScalarLike auto& y);
  template <typename Scalar>
  friend Real<Scalar> hypot(const Real<Scalar>& x, const Real<Scalar>& y);
  template <typename Scalar>
  friend Real<Scalar> if_else(const EqualityConstraints<Scalar>& cond,
                              const std::type_identity_t<Real<Scalar>>& t,
                              const std::type_identity_t<Real<Scalar>>& f);
  template <typename Scalar>
  friend Real<Scalar> if_else(const InequalityConstraints<Scalar>& cond,
                              const std::type_identity_t<Real<Scalar>>& t,
                              const std::type_identity_t<Real<Scalar>>& f);
  template <typename Scalar>
  friend Real<Scalar> log(const Real<Scalar>& x);
  template <typename Scalar>
  friend Real<Scalar> log10(const Real<Scalar>& x);
  template <typename Scalar>
  friend Real<Scalar> max(const RealScalarLike auto& a, const Real<Scalar>& b);
  template <typename Scalar>
  friend Real<Scalar> max(const Real<Scalar>& a, const RealScalarLike auto& b);
  template <typename Scalar>
  friend Real<Scalar> max(const Real<Scalar>& a, const Real<Scalar>& b);
  template <typename Scalar>
  friend Real<Scalar> min(const RealScalarLike auto& a, const Real<Scalar>& b);
  template <typename Scalar>
  friend Real<Scalar> min(const Real<Scalar>& a, const RealScalarLike auto& b);
  template <typename Scalar>
  friend Real<Scalar> min(const Real<Scalar>& a, const Real<Scalar>& b);
  template <typename Scalar>
  friend Real<Scalar> pow(const RealScalarLike auto& base,
                          const Real<Scalar>& power);
  template <typename Scalar>
  friend Real<Scalar> pow(const Real<Scalar>& base,
                          const RealScalarLike auto& power);
  template <typename Scalar>
  friend Real<Scalar> pow(const Real<Scalar>& base, const Real<Scalar>& power);
  template <typename Scalar>
  friend Real<Scalar> sign(const Real<Scalar>& x);
  template <typename Scalar>
  friend Real<Scalar> sin(const Real<Scalar>& x);
  template <typename Scalar>
  friend Real<Scalar> sinh(const Real<Scalar>& x);
  template <typename Scalar>
  friend Real<Scalar> sqrt(const Real<Scalar>& x);
  template <typename Scalar>
  friend Real<Scalar> tan(const Real<Scalar>& x);
  template <typename Scalar>
  friend Real<Scalar> tanh(const Real<Scalar>& x);
  template <typename Scalar>
  friend Real<Scalar> hypot(const Real<Scalar>& x, const Real<Scalar>& y,
                            const Real<Scalar>& z);

  template <typename Scalar>
  friend Matrix<Real<Scalar>, Dynamic, 1> detail::gradient_tree(
      const detail::ExpressionGraph<Scalar>& top_list,
      const Matrix<Real<Scalar>, Dynamic, 1>& wrt);
  template <typename Scalar, int UpLo>
    requires(UpLo == Eigen::Lower) || (UpLo == (Eigen::Lower | Eigen::Upper))
  friend class Hessian;
  template <typename Scalar>
  friend class Jacobian;
  template <typename Scalar>
  friend class Problem;
  template <typename Scalar>
  friend gch::small_vector<std::string_view>
  detail::replaceable_nonsmooth_functions(const Real<Scalar>& x,
                                          detail::ExpressionRole role);
};

// @cond Suppress Doxygen
template <typename Element, int Rows, int Cols>
Real(Matrix<Element, Rows, Cols>) -> Real<typename Element::Scalar>;

template <std::floating_point T>
Real(T) -> Real<T>;

template <std::integral T>
Real(T) -> Real<T>;
// @endcond

/// abs() for Reals.
///
/// The magnitude isn't differentiable at zero.
///
/// @tparam Scalar Scalar type.
/// @param x The argument.
/// @return The absolute value of x.
template <typename Scalar>
Real<Scalar> abs(const Real<Scalar>& x) {
  return Real{detail::abs(x.expr)};
}

/// acos() for Reals.
///
/// @tparam Scalar Scalar type.
/// @param x The argument.
/// @return The arccosine of x.
template <typename Scalar>
Real<Scalar> acos(const Real<Scalar>& x) {
  return Real{detail::acos(x.expr)};
}

/// asin() for Reals.
///
/// @tparam Scalar Scalar type.
/// @param x The argument.
/// @return The arcsine of x.
template <typename Scalar>
Real<Scalar> asin(const Real<Scalar>& x) {
  return Real{detail::asin(x.expr)};
}

/// atan() for Reals.
///
/// @tparam Scalar Scalar type.
/// @param x The argument.
/// @return The arctangent of x.
template <typename Scalar>
Real<Scalar> atan(const Real<Scalar>& x) {
  return Real{detail::atan(x.expr)};
}

/// atan2() for Reals.
///
/// @tparam Scalar Scalar type.
/// @param y The y argument.
/// @param x The x argument.
/// @return The angle of the point (x, y) in radians.
template <typename Scalar>
Real<Scalar> atan2(const RealScalarLike auto& y, const Real<Scalar>& x) {
  return Real{detail::atan2(Real<Scalar>(y).expr, x.expr)};
}

/// atan2() for Reals.
///
/// @tparam Scalar Scalar type.
/// @param y The y argument.
/// @param x The x argument.
/// @return The angle of the point (x, y) in radians.
template <typename Scalar>
Real<Scalar> atan2(const Real<Scalar>& y, const RealScalarLike auto& x) {
  return Real{detail::atan2(y.expr, Real<Scalar>(x).expr)};
}

/// atan2() for Reals.
///
/// @tparam Scalar Scalar type.
/// @param y The y argument.
/// @param x The x argument.
/// @return The angle of the point (x, y) in radians.
template <typename Scalar>
Real<Scalar> atan2(const Real<Scalar>& y, const Real<Scalar>& x) {
  return Real{detail::atan2(y.expr, x.expr)};
}

/// cbrt() for Reals.
///
/// @tparam Scalar Scalar type.
/// @param x The argument.
/// @return The cube root of x.
template <typename Scalar>
Real<Scalar> cbrt(const Real<Scalar>& x) {
  return Real{detail::cbrt(x.expr)};
}

/// clamp() for Reals.
///
/// Returns lo if x < lo, hi if x > hi, and x otherwise.
///
/// @tparam Scalar Scalar type.
/// @param x The argument.
/// @param lo The lower bound.
/// @param hi The upper bound.
/// @pre lo ≤ hi.
/// @return x clamped to [lo, hi].
template <typename Scalar>
Real<Scalar> clamp(const Real<Scalar>& x,
                   const std::type_identity_t<Real<Scalar>>& lo,
                   const std::type_identity_t<Real<Scalar>>& hi) {
  return Real{detail::clamp(x.expr, lo.expr, hi.expr)};
}

/// cos() for Reals.
///
/// @tparam Scalar Scalar type.
/// @param x The argument.
/// @return The cosine of x.
template <typename Scalar>
Real<Scalar> cos(const Real<Scalar>& x) {
  return Real{detail::cos(x.expr)};
}

/// cosh() for Reals.
///
/// @tparam Scalar Scalar type.
/// @param x The argument.
/// @return The hyperbolic cosine of x.
template <typename Scalar>
Real<Scalar> cosh(const Real<Scalar>& x) {
  return Real{detail::cosh(x.expr)};
}

/// erf() for Reals.
///
/// @tparam Scalar Scalar type.
/// @param x The argument.
/// @return The error function of x.
template <typename Scalar>
Real<Scalar> erf(const Real<Scalar>& x) {
  return Real{detail::erf(x.expr)};
}

/// exp() for Reals.
///
/// @tparam Scalar Scalar type.
/// @param x The argument.
/// @return e raised to the power x.
template <typename Scalar>
Real<Scalar> exp(const Real<Scalar>& x) {
  return Real{detail::exp(x.expr)};
}

/// hypot() for Reals.
///
/// @tparam Scalar Scalar type.
/// @param x The x argument.
/// @param y The y argument.
/// @return √(x² + y²).
template <typename Scalar>
Real<Scalar> hypot(const RealScalarLike auto& x, const Real<Scalar>& y) {
  return Real{detail::hypot(Real<Scalar>(x).expr, y.expr)};
}

/// hypot() for Reals.
///
/// @tparam Scalar Scalar type.
/// @param x The x argument.
/// @param y The y argument.
/// @return √(x² + y²).
template <typename Scalar>
Real<Scalar> hypot(const Real<Scalar>& x, const RealScalarLike auto& y) {
  return Real{detail::hypot(x.expr, Real<Scalar>(y).expr)};
}

/// hypot() for Reals.
///
/// @tparam Scalar Scalar type.
/// @param x The x argument.
/// @param y The y argument.
/// @return √(x² + y²).
template <typename Scalar>
Real<Scalar> hypot(const Real<Scalar>& x, const Real<Scalar>& y) {
  return Real{detail::hypot(x.expr, y.expr)};
}

/// log() for Reals.
///
/// @tparam Scalar Scalar type.
/// @param x The argument.
/// @return The natural logarithm of x.
template <typename Scalar>
Real<Scalar> log(const Real<Scalar>& x) {
  return Real{detail::log(x.expr)};
}

/// log10() for Reals.
///
/// @tparam Scalar Scalar type.
/// @param x The argument.
/// @return The base-10 logarithm of x.
template <typename Scalar>
Real<Scalar> log10(const Real<Scalar>& x) {
  return Real{detail::log10(x.expr)};
}

/// max() for Reals.
///
/// Returns the greater of a and b. If the values are equivalent, returns a.
///
/// @tparam Scalar Scalar type.
/// @param a The a argument.
/// @param b The b argument.
/// @return The greater of a and b.
template <typename Scalar>
Real<Scalar> max(const RealScalarLike auto& a, const Real<Scalar>& b) {
  return Real{detail::max(Real<Scalar>(a).expr, b.expr)};
}

/// max() for Reals.
///
/// Returns the greater of a and b. If the values are equivalent, returns a.
///
/// @tparam Scalar Scalar type.
/// @param a The a argument.
/// @param b The b argument.
/// @return The greater of a and b.
template <typename Scalar>
Real<Scalar> max(const Real<Scalar>& a, const RealScalarLike auto& b) {
  return Real{detail::max(a.expr, Real<Scalar>(b).expr)};
}

/// max() for Reals.
///
/// Returns the greater of a and b. If the values are equivalent, returns a.
///
/// @tparam Scalar Scalar type.
/// @param a The a argument.
/// @param b The b argument.
/// @return The greater of a and b.
template <typename Scalar>
Real<Scalar> max(const Real<Scalar>& a, const Real<Scalar>& b) {
  return Real{detail::max(a.expr, b.expr)};
}

/// min() for Reals.
///
/// Returns the lesser of a and b. If the values are equivalent, returns a.
///
/// @tparam Scalar Scalar type.
/// @param a The a argument.
/// @param b The b argument.
/// @return The lesser of a and b.
template <typename Scalar>
Real<Scalar> min(const RealScalarLike auto& a, const Real<Scalar>& b) {
  return Real{detail::min(Real<Scalar>(a).expr, b.expr)};
}

/// min() for Reals.
///
/// Returns the lesser of a and b. If the values are equivalent, returns a.
///
/// @tparam Scalar Scalar type.
/// @param a The a argument.
/// @param b The b argument.
/// @return The lesser of a and b.
template <typename Scalar>
Real<Scalar> min(const Real<Scalar>& a, const RealScalarLike auto& b) {
  return Real{detail::min(a.expr, Real<Scalar>(b).expr)};
}

/// min() for Reals.
///
/// Returns the lesser of a and b. If the values are equivalent, returns a.
///
/// @tparam Scalar Scalar type.
/// @param a The a argument.
/// @param b The b argument.
/// @return The lesser of a and b.
template <typename Scalar>
Real<Scalar> min(const Real<Scalar>& a, const Real<Scalar>& b) {
  return Real{detail::min(a.expr, b.expr)};
}

/// pow() for Reals.
///
/// @tparam Scalar Scalar type.
/// @param base The base.
/// @param power The power.
/// @return The base raised to the power.
template <typename Scalar>
Real<Scalar> pow(const RealScalarLike auto& base, const Real<Scalar>& power) {
  return Real{detail::pow(Real<Scalar>(base).expr, power.expr)};
}

/// pow() for Reals.
///
/// @tparam Scalar Scalar type.
/// @param base The base.
/// @param power The power.
/// @return The base raised to the power.
template <typename Scalar>
Real<Scalar> pow(const Real<Scalar>& base, const RealScalarLike auto& power) {
  return Real{detail::pow(base.expr, Real<Scalar>(power).expr)};
}

/// pow() for Reals.
///
/// @tparam Scalar Scalar type.
/// @param base The base.
/// @param power The power.
/// @return The base raised to the power.
template <typename Scalar>
Real<Scalar> pow(const Real<Scalar>& base, const Real<Scalar>& power) {
  return Real{detail::pow(base.expr, power.expr)};
}

/// sign() for Reals.
///
/// @tparam Scalar Scalar type.
/// @param x The argument.
/// @return The sign of x.
template <typename Scalar>
Real<Scalar> sign(const Real<Scalar>& x) {
  return Real{detail::sign(x.expr)};
}

/// sin() for Reals.
///
/// @tparam Scalar Scalar type.
/// @param x The argument.
/// @return The sine of x.
template <typename Scalar>
Real<Scalar> sin(const Real<Scalar>& x) {
  return Real{detail::sin(x.expr)};
}

/// sinh() for Reals.
///
/// @tparam Scalar Scalar type.
/// @param x The argument.
/// @return The hyperbolic sine of x.
template <typename Scalar>
Real<Scalar> sinh(const Real<Scalar>& x) {
  return Real{detail::sinh(x.expr)};
}

/// sqrt() for Reals.
///
/// The square root isn't differentiable at zero.
///
/// @tparam Scalar Scalar type.
/// @param x The argument.
/// @return The square root of x.
template <typename Scalar>
Real<Scalar> sqrt(const Real<Scalar>& x) {
  return Real{detail::sqrt(x.expr)};
}

/// tan() for Reals.
///
/// @tparam Scalar Scalar type.
/// @param x The argument.
/// @return The tangent of x.
template <typename Scalar>
Real<Scalar> tan(const Real<Scalar>& x) {
  return Real{detail::tan(x.expr)};
}

/// tanh() for Reals.
///
/// @tparam Scalar Scalar type.
/// @param x The argument.
/// @return The hyperbolic tangent of x.
template <typename Scalar>
Real<Scalar> tanh(const Real<Scalar>& x) {
  return Real{detail::tanh(x.expr)};
}

/// hypot() for Reals.
///
/// @tparam Scalar Scalar type.
/// @param x The x argument.
/// @param y The y argument.
/// @param z The z argument.
/// @return √(x² + y² + z²).
template <typename Scalar>
Real<Scalar> hypot(const Real<Scalar>& x, const Real<Scalar>& y,
                   const Real<Scalar>& z) {
  return Real{detail::hypot(x.expr, y.expr, z.expr)};
}

// The standard form for equality constraints is c(x) = 0, and the standard form
// for inequality constraints is c(x) ≥ 0. make_constraints() takes constraints
// of the form lhs = rhs or lhs ≥ rhs and converts them to lhs - rhs = 0 or
// lhs - rhs ≥ 0.

// @cond Suppress Doxygen
template <typename Scalar, RealScalarLike LHS, RealScalarLike RHS>
  requires SleipnirRealScalarLike<LHS, Scalar> ||
           SleipnirRealScalarLike<RHS, Scalar>
auto make_constraints(LHS&& lhs, RHS&& rhs) {
  gch::small_vector<Real<Scalar>> constraints;
  constraints.emplace_back(lhs - rhs);

  return constraints;
}

template <typename Scalar, RealScalarLike LHS, RealMatrixLike RHS>
  requires SleipnirRealScalarLike<LHS, Scalar> ||
           SleipnirRealMatrixLike<RHS, Scalar>
auto make_constraints(LHS&& lhs, RHS&& rhs) {
  gch::small_vector<Real<Scalar>> constraints;
  constraints.reserve(rhs.rows() * rhs.cols());

  for (int row = 0; row < rhs.rows(); ++row) {
    for (int col = 0; col < rhs.cols(); ++col) {
      // Make right-hand side zero
      constraints.emplace_back(lhs - detail::entry(rhs, row, col));
    }
  }

  return constraints;
}

template <typename Scalar, RealMatrixLike LHS, RealScalarLike RHS>
  requires SleipnirRealMatrixLike<LHS, Scalar> ||
           SleipnirRealScalarLike<RHS, Scalar>
auto make_constraints(LHS&& lhs, RHS&& rhs) {
  gch::small_vector<Real<Scalar>> constraints;
  constraints.reserve(lhs.rows() * lhs.cols());

  for (int row = 0; row < lhs.rows(); ++row) {
    for (int col = 0; col < lhs.cols(); ++col) {
      // Make right-hand side zero
      constraints.emplace_back(detail::entry(lhs, row, col) - rhs);
    }
  }

  return constraints;
}

template <typename Scalar, RealMatrixLike LHS, RealMatrixLike RHS>
  requires SleipnirRealMatrixLike<LHS, Scalar> ||
           SleipnirRealMatrixLike<RHS, Scalar>
auto make_constraints(LHS&& lhs, RHS&& rhs) {
  slp_assert(lhs.rows() == rhs.rows() && lhs.cols() == rhs.cols());

  gch::small_vector<Real<Scalar>> constraints;
  constraints.reserve(lhs.rows() * lhs.cols());

  for (int row = 0; row < lhs.rows(); ++row) {
    for (int col = 0; col < lhs.cols(); ++col) {
      // Make right-hand side zero
      constraints.emplace_back(detail::entry(lhs, row, col) -
                               detail::entry(rhs, row, col));
    }
  }

  return constraints;
}
// @endcond

/// A vector of equality constraints of the form cₑ(x) = 0.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
struct EqualityConstraints {
  /// A vector of scalar equality constraints.
  gch::small_vector<Real<Scalar>> constraints;

  /// Concatenates multiple equality constraints.
  ///
  /// @param equality_constraints The list of EqualityConstraints to
  ///     concatenate.
  EqualityConstraints(
      std::initializer_list<EqualityConstraints> equality_constraints) {
    for (const auto& elem : equality_constraints) {
      constraints.insert(constraints.end(), elem.constraints.begin(),
                         elem.constraints.end());
    }
  }

  /// Constructs an equality constraint from a left and right side.
  ///
  /// The standard form for equality constraints is c(x) = 0. This function
  /// takes a constraint of the form lhs = rhs and converts it to lhs - rhs = 0.
  ///
  /// @tparam LHS Left-hand side type.
  /// @tparam RHS Right-hand side type.
  /// @param lhs Left-hand side.
  /// @param rhs Right-hand side.
  template <typename LHS, typename RHS>
    requires detail::RealComparisonOperand<LHS, Scalar> &&
             detail::RealComparisonOperand<RHS, Scalar> &&
             (SleipnirType<LHS> || SleipnirType<RHS>)
  EqualityConstraints(LHS&& lhs, RHS&& rhs)
      : constraints{make_constraints<Scalar>(lhs, rhs)} {}

  /// Implicit conversion operator to bool.
  // NOLINTNEXTLINE(google-explicit-constructor)
  operator bool() {
    return std::ranges::all_of(constraints, [](auto& constraint) {
      return constraint.value() == Scalar(0);
    });
  }
};

/// A vector of inequality constraints of the form cᵢ(x) ≥ 0.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
struct InequalityConstraints {
  /// A vector of scalar inequality constraints.
  gch::small_vector<Real<Scalar>> constraints;

  /// Whether each scalar inequality constraint came from a strict comparison
  /// (< or >).
  ///
  /// The solver treats strict and non-strict inequality constraints the same.
  /// if_else() and the conversion to bool distinguish them.
  gch::small_vector<bool> strict;

  /// Concatenates multiple inequality constraints.
  ///
  /// @param inequality_constraints The list of InequalityConstraints to
  ///     concatenate.
  InequalityConstraints(
      std::initializer_list<InequalityConstraints> inequality_constraints) {
    for (const auto& elem : inequality_constraints) {
      constraints.insert(constraints.end(), elem.constraints.begin(),
                         elem.constraints.end());
      strict.insert(strict.end(), elem.strict.begin(), elem.strict.end());
    }
  }

  /// Constructs an inequality constraint from a left and right side.
  ///
  /// The standard form for inequality constraints is c(x) ≥ 0. This function
  /// takes a constraints of the form lhs ≥ rhs and converts it to lhs - rhs ≥
  /// 0.
  ///
  /// @tparam LHS Left-hand side type.
  /// @tparam RHS Right-hand side type.
  /// @param lhs Left-hand side.
  /// @param rhs Right-hand side.
  /// @param strict Whether the comparison is strict (lhs > rhs).
  template <typename LHS, typename RHS>
    requires detail::RealComparisonOperand<LHS, Scalar> &&
                 detail::RealComparisonOperand<RHS, Scalar> &&
                 (SleipnirType<LHS> || SleipnirType<RHS>)
  InequalityConstraints(LHS&& lhs, RHS&& rhs, bool strict = false)
      : constraints{make_constraints<Scalar>(lhs, rhs)},
        strict(constraints.size(), strict) {}

  /// Implicit conversion operator to bool.
  // NOLINTNEXTLINE(google-explicit-constructor)
  operator bool() {
    return std::ranges::all_of(
        std::views::zip(constraints, strict), [](auto&& elem) {
          auto& [constraint, is_strict] = elem;
          return is_strict ? constraint.value() > Scalar(0)
                           : constraint.value() >= Scalar(0);
        });
  }
};

/// Equality operator that returns an equality constraint for two Reals.
///
/// @tparam LHS Left-hand side type.
/// @tparam RHS Right-hand side type.
/// @tparam Scalar Scalar type.
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
/// @return The equality constraint.
template <typename LHS, typename RHS,
          typename Scalar = detail::operand_scalar_t<LHS, RHS>>
  requires detail::RealComparisonOperand<LHS, Scalar> && SleipnirType<LHS> &&
           detail::RealComparisonOperand<RHS, Scalar> && (!SleipnirType<RHS>) &&
           (!UnitVectorLike<LHS>) && (!UnitVectorLike<RHS>)
auto operator==(LHS&& lhs, RHS&& rhs) {
  return EqualityConstraints<Scalar>{lhs, rhs};
}

/// Equality operator that returns an equality constraint for two Reals.
///
/// @tparam LHS Left-hand side type.
/// @tparam RHS Right-hand side type.
/// @tparam Scalar Scalar type.
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
/// @return The equality constraint.
template <typename LHS, typename RHS,
          typename Scalar = detail::operand_scalar_t<LHS, RHS>>
  requires detail::RealComparisonOperand<LHS, Scalar> && (!SleipnirType<LHS>) &&
           detail::RealComparisonOperand<RHS, Scalar> && SleipnirType<RHS> &&
           (!UnitVectorLike<LHS>) && (!UnitVectorLike<RHS>)
auto operator==(LHS&& lhs, RHS&& rhs) {
  return EqualityConstraints<Scalar>{lhs, rhs};
}

/// Equality operator that returns an equality constraint for two Reals.
///
/// @tparam LHS Left-hand side type.
/// @tparam RHS Right-hand side type.
/// @tparam Scalar Scalar type.
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
/// @return The equality constraint.
template <typename LHS, typename RHS,
          typename Scalar = detail::operand_scalar_t<LHS, RHS>>
  requires detail::RealComparisonOperand<LHS, Scalar> && SleipnirType<LHS> &&
           detail::RealComparisonOperand<RHS, Scalar> && SleipnirType<RHS> &&
           (!UnitVectorLike<LHS>) && (!UnitVectorLike<RHS>)
auto operator==(LHS&& lhs, RHS&& rhs) {
  return EqualityConstraints<Scalar>{lhs, rhs};
}

/// Less-than comparison operator that returns an inequality constraint for two
/// Reals.
///
/// @tparam LHS Left-hand side type.
/// @tparam RHS Right-hand side type.
/// @tparam Scalar Scalar type.
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
/// @return The inequality constraint.
template <typename LHS, typename RHS,
          typename Scalar = detail::operand_scalar_t<LHS, RHS>>
  requires detail::RealComparisonOperand<LHS, Scalar> &&
           detail::RealComparisonOperand<RHS, Scalar> &&
           (SleipnirType<LHS> || SleipnirType<RHS>)
auto operator<(LHS&& lhs, RHS&& rhs) {
  return decltype(rhs >= lhs){rhs, lhs, true};
}

/// Less-than-or-equal-to comparison operator that returns an inequality
/// constraint for two Reals.
///
/// @tparam LHS Left-hand side type.
/// @tparam RHS Right-hand side type.
/// @tparam Scalar Scalar type.
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
/// @return The inequality constraint.
template <typename LHS, typename RHS,
          typename Scalar = detail::operand_scalar_t<LHS, RHS>>
  requires detail::RealComparisonOperand<LHS, Scalar> &&
           detail::RealComparisonOperand<RHS, Scalar> &&
           (SleipnirType<LHS> || SleipnirType<RHS>)
auto operator<=(LHS&& lhs, RHS&& rhs) {
  return rhs >= lhs;
}

/// Greater-than comparison operator that returns an inequality constraint for
/// two Reals.
///
/// @tparam LHS Left-hand side type.
/// @tparam RHS Right-hand side type.
/// @tparam Scalar Scalar type.
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
/// @return The inequality constraint.
template <typename LHS, typename RHS,
          typename Scalar = detail::operand_scalar_t<LHS, RHS>>
  requires detail::RealComparisonOperand<LHS, Scalar> &&
           detail::RealComparisonOperand<RHS, Scalar> &&
           (SleipnirType<LHS> || SleipnirType<RHS>)
auto operator>(LHS&& lhs, RHS&& rhs) {
  return decltype(lhs >= rhs){lhs, rhs, true};
}

/// Greater-than-or-equal-to comparison operator that returns an inequality
/// constraint for two Reals.
///
/// @tparam LHS Left-hand side type.
/// @tparam RHS Right-hand side type.
/// @tparam Scalar Scalar type.
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
/// @return The inequality constraint.
template <typename LHS, typename RHS,
          typename Scalar = detail::operand_scalar_t<LHS, RHS>>
  requires detail::RealComparisonOperand<LHS, Scalar> && SleipnirType<LHS> &&
           detail::RealComparisonOperand<RHS, Scalar> && (!SleipnirType<RHS>)
auto operator>=(LHS&& lhs, RHS&& rhs) {
  return InequalityConstraints<Scalar>{lhs, rhs};
}

/// Greater-than-or-equal-to comparison operator that returns an inequality
/// constraint for two Reals.
///
/// @tparam LHS Left-hand side type.
/// @tparam RHS Right-hand side type.
/// @tparam Scalar Scalar type.
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
/// @return The inequality constraint.
template <typename LHS, typename RHS,
          typename Scalar = detail::operand_scalar_t<LHS, RHS>>
  requires detail::RealComparisonOperand<LHS, Scalar> && (!SleipnirType<LHS>) &&
           detail::RealComparisonOperand<RHS, Scalar> && SleipnirType<RHS>
auto operator>=(LHS&& lhs, RHS&& rhs) {
  return InequalityConstraints<Scalar>{lhs, rhs};
}

/// Greater-than-or-equal-to comparison operator that returns an inequality
/// constraint for two Reals.
///
/// @tparam LHS Left-hand side type.
/// @tparam RHS Right-hand side type.
/// @tparam Scalar Scalar type.
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
/// @return The inequality constraint.
template <typename LHS, typename RHS,
          typename Scalar = detail::operand_scalar_t<LHS, RHS>>
  requires detail::RealComparisonOperand<LHS, Scalar> && SleipnirType<LHS> &&
           detail::RealComparisonOperand<RHS, Scalar> && SleipnirType<RHS>
auto operator>=(LHS&& lhs, RHS&& rhs) {
  return InequalityConstraints<Scalar>{lhs, rhs};
}

/// Returns t if the equality constraint cond is satisfied, otherwise f.
///
/// For example, if_else(x == y, t, f) returns t if x = y, otherwise f.
///
/// The condition is evaluated on the current values of its operands each time
/// the result is evaluated, and the gradient only flows through the selected
/// branch. Both branches are evaluated regardless of which one is selected.
///
/// @tparam Scalar Scalar type.
/// @param cond A scalar equality constraint.
/// @param t Value selected when cond is satisfied.
/// @param f Value selected when cond is violated.
/// @pre cond is a single constraint.
/// @return t if cond is satisfied, otherwise f.
template <typename Scalar>
Real<Scalar> if_else(const EqualityConstraints<Scalar>& cond,
                     const std::type_identity_t<Real<Scalar>>& t,
                     const std::type_identity_t<Real<Scalar>>& f) {
  slp_assert(cond.constraints.size() == 1);

  return Real{detail::if_else(detail::IfElseCondition::ZERO,
                              cond.constraints[0].expr, t.expr, f.expr)};
}

/// Returns t if the inequality constraint cond is satisfied, otherwise f.
///
/// For example, if_else(x < y, t, f) returns t if x < y, otherwise f. Strict
/// comparisons (< and >) exclude equality and non-strict comparisons (≤ and ≥)
/// include it.
///
/// The condition is evaluated on the current values of its operands each time
/// the result is evaluated, and the gradient only flows through the selected
/// branch. Both branches are evaluated regardless of which one is selected.
///
/// @tparam Scalar Scalar type.
/// @param cond A scalar inequality constraint.
/// @param t Value selected when cond is satisfied.
/// @param f Value selected when cond is violated.
/// @pre cond is a single constraint.
/// @return t if cond is satisfied, otherwise f.
template <typename Scalar>
Real<Scalar> if_else(const InequalityConstraints<Scalar>& cond,
                     const std::type_identity_t<Real<Scalar>>& t,
                     const std::type_identity_t<Real<Scalar>>& f) {
  slp_assert(cond.constraints.size() == 1);

  return Real{detail::if_else(cond.strict[0]
                                  ? detail::IfElseCondition::POSITIVE
                                  : detail::IfElseCondition::NONNEGATIVE,
                              cond.constraints[0].expr, t.expr, f.expr)};
}

/// Helper function for creating bound constraints.
///
/// @tparam L Lower bound type.
/// @tparam X Type of the Real to bound.
/// @tparam U Upper bound type.
/// @tparam Scalar Scalar type.
/// @param l Lower bound.
/// @param x Real to bound.
/// @param u Upper bound.
/// @return The bound constraints.
template <typename L, typename X, typename U,
          typename Scalar = typename std::decay_t<X>::Scalar>
  requires detail::RealComparisonOperand<L, Scalar> && SleipnirType<X> &&
           detail::RealComparisonOperand<U, Scalar>
auto bounds(L&& l, X&& x, U&& u) {
  return InequalityConstraints{l <= x, x <= u};
}

}  // namespace slp

namespace Eigen {

/// NumTraits specialization that allows instantiating Eigen types with
/// Real.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
struct NumTraits<slp::Real<Scalar>> : NumTraits<Scalar> {
  /// Real type.
  using Real = slp::Real<Scalar>;
  /// Non-integer type.
  using NonInteger = slp::Real<Scalar>;
  /// Nested type.
  using Nested = slp::Real<Scalar>;
  /// Literal type.
  using Literal = slp::Real<Scalar>;

  /// Is complex.
  static constexpr int IsComplex = 0;
  /// Is integer.
  static constexpr int IsInteger = 0;
  /// Is signed.
  static constexpr int IsSigned = 1;
  /// Require initialization.
  static constexpr int RequireInitialization = 1;

  // Costs are in units of a double read. Reading a Real through a const
  // reference is one pointer load. Adds and multiplies allocate an expression
  // node, which is two orders of magnitude slower.

  /// Read cost.
  static constexpr int ReadCost = 1;
  /// Add cost.
  static constexpr int AddCost = 150;
  /// Multiply cost.
  static constexpr int MulCost = 200;
};

}  // namespace Eigen
