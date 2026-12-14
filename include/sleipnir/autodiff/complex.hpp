// Copyright (c) Sleipnir contributors

#pragma once

#include <algorithm>
#include <complex>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <type_traits>
#include <utility>

#include <Eigen/Core>

#include "sleipnir/autodiff/detail/sleipnir_base.hpp"
#include "sleipnir/autodiff/expression_type.hpp"
#include "sleipnir/autodiff/matrix_fwd.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/util/concepts.hpp"

namespace slp {

/// A complex-valued autodiff expression.
///
/// @tparam Scalar_ Scalar type. std::complex is only specified for
///     floating-point types.
template <std::floating_point Scalar_>
class Complex : public detail::SleipnirBase {
 public:
  /// Scalar type alias.
  using Scalar = Scalar_;

  /// Constructs a linear Complex with a value of zero.
  Complex() = default;

  /// Constructs an empty Complex.
  explicit constexpr Complex(std::nullptr_t)
      : m_real{nullptr}, m_imag{nullptr} {}

  /// Constructs a Complex from a scalar type.
  ///
  /// @param value The value of the Complex.
  // NOLINTNEXTLINE(google-explicit-constructor)
  Complex(Scalar value) : m_real{value}, m_imag{Scalar(0)} {}

  /// Constructs a Complex from a floating-point type.
  ///
  /// @param value The value of the Complex.
  // NOLINTNEXTLINE(google-explicit-constructor)
  Complex(std::floating_point auto value)
      : m_real{Scalar(value)}, m_imag{Scalar(0)} {}

  /// Constructs a Complex from an integral type.
  ///
  /// @param value The value of the Complex.
  // NOLINTNEXTLINE(google-explicit-constructor)
  Complex(std::integral auto value)
      : m_real{Scalar(value)}, m_imag{Scalar(0)} {}

  /// Constructs a Complex from a std::complex.
  ///
  /// @param value The value of the Complex.
  // NOLINTNEXTLINE(google-explicit-constructor)
  Complex(const std::complex<Scalar>& value)
      : m_real{value.real()}, m_imag{value.imag()} {}

  /// Constructs a Complex from a Real with an imaginary part of zero.
  ///
  /// @param real The real part of the Complex.
  // NOLINTNEXTLINE(google-explicit-constructor)
  Complex(Real<Scalar> real) : m_real{std::move(real)}, m_imag{Scalar(0)} {}

  /// Constructs a Complex from its real and imaginary parts.
  ///
  /// @param real The real part of the Complex.
  /// @param imag The imaginary part of the Complex.
  Complex(Real<Scalar> real, Real<Scalar> imag)
      : m_real{std::move(real)}, m_imag{std::move(imag)} {}

  /// Assignment operator for scalar.
  ///
  /// @param value The value of the Complex.
  /// @return This variable.
  Complex& operator=(RealScalarLike auto value) {
    m_real = value;
    m_imag = Scalar(0);

    return *this;
  }

  /// Assignment operator for std::complex.
  ///
  /// @param value The value of the Complex.
  /// @return This variable.
  Complex& operator=(const std::complex<Scalar>& value) {
    m_real = value.real();
    m_imag = value.imag();

    return *this;
  }

  /// Sets Complex's internal value.
  ///
  /// @param value The value of the Complex.
  void set_value(const std::complex<Scalar>& value) {
    m_real.set_value(value.real());
    m_imag.set_value(value.imag());
  }

  /// Returns the value of this variable.
  ///
  /// @return The value of this variable.
  std::complex<Scalar> value() const {
    return std::complex<Scalar>{m_real.value(), m_imag.value()};
  }

  /// Returns the type of this expression (constant, linear, quadratic, or
  /// nonlinear): the higher-order type of its real and imaginary parts.
  ///
  /// @return The type of this expression.
  ExpressionType type() const { return std::max(m_real.type(), m_imag.type()); }

  /// Returns the real part.
  ///
  /// @return The real part.
  Real<Scalar>& real() { return m_real; }

  /// Returns the real part.
  ///
  /// @return The real part.
  const Real<Scalar>& real() const { return m_real; }

  /// Returns the imaginary part.
  ///
  /// @return The imaginary part.
  Real<Scalar>& imag() { return m_imag; }

  /// Returns the imaginary part.
  ///
  /// @return The imaginary part.
  const Real<Scalar>& imag() const { return m_imag; }

  /// Complex-scalar multiplication operator.
  ///
  /// @tparam RHS Operator right-hand side type.
  /// @param lhs Operator left-hand side.
  /// @param rhs Operator right-hand side.
  /// @return Result of multiplication.
  template <detail::ComplexOperand<Scalar> RHS>
  friend Complex operator*(const Complex& lhs, const RHS& rhs) {
    const Complex& r = rhs;
    return Complex{lhs.m_real * r.m_real - lhs.m_imag * r.m_imag,
                   lhs.m_real * r.m_imag + lhs.m_imag * r.m_real};
  }

  /// Scalar-Complex multiplication operator.
  ///
  /// @tparam LHS Operator left-hand side type.
  /// @param lhs Operator left-hand side.
  /// @param rhs Operator right-hand side.
  /// @return Result of multiplication.
  template <detail::ComplexOperand<Scalar> LHS>
    requires(!detail::SleipnirComplex<LHS, Scalar>)
  friend Complex operator*(const LHS& lhs, const Complex& rhs) {
    return Complex{lhs} * rhs;
  }

  /// Complex compound multiplication operator.
  ///
  /// @tparam RHS Operator right-hand side type: a ComplexOperand, or a matrix
  ///     of autodiff expressions that converts to a Complex.
  /// @param rhs Operator right-hand side.
  /// @return Result of multiplication.
  template <typename RHS>
    requires detail::ComplexOperand<RHS, Scalar> ||
             std::convertible_to<const RHS&, Complex>
  Complex& operator*=(const RHS& rhs) {
    const Complex& r = rhs;
    *this = *this * r;
    return *this;
  }

  /// Complex-scalar division operator.
  ///
  /// A real or std::complex divisor divides both parts.
  ///
  /// @tparam RHS Operator right-hand side type.
  /// @param lhs Operator left-hand side.
  /// @param rhs Operator right-hand side.
  /// @return Result of division.
  template <detail::ComplexOperand<Scalar> RHS>
  friend Complex operator/(const Complex& lhs, const RHS& rhs) {
    if constexpr (RealScalarLike<RHS>) {
      const Real<Scalar>& r = rhs;
      return Complex{lhs.m_real / r, lhs.m_imag / r};
    } else if constexpr (detail::StdComplex<RHS, Scalar>) {
      return lhs * (Scalar(1) / rhs);
    } else {
      // (a + bi)/(c + di) = ((ac + bd) + (bc − ad)i)/(c² + d²)
      Real<Scalar> denom = rhs.m_real * rhs.m_real + rhs.m_imag * rhs.m_imag;
      return Complex{
          (lhs.m_real * rhs.m_real + lhs.m_imag * rhs.m_imag) / denom,
          (lhs.m_imag * rhs.m_real - lhs.m_real * rhs.m_imag) / denom};
    }
  }

  /// Scalar-Complex division operator.
  ///
  /// @tparam LHS Operator left-hand side type.
  /// @param lhs Operator left-hand side.
  /// @param rhs Operator right-hand side.
  /// @return Result of division.
  template <detail::ComplexOperand<Scalar> LHS>
    requires(!detail::SleipnirComplex<LHS, Scalar>)
  friend Complex operator/(const LHS& lhs, const Complex& rhs) {
    return Complex{lhs} / rhs;
  }

  /// Complex compound division operator.
  ///
  /// @tparam RHS Operator right-hand side type: a ComplexOperand, or a matrix
  ///     of autodiff expressions that converts to a Complex.
  /// @param rhs Operator right-hand side.
  /// @return Result of division.
  template <typename RHS>
    requires detail::ComplexOperand<RHS, Scalar> ||
             std::convertible_to<const RHS&, Complex>
  Complex& operator/=(const RHS& rhs) {
    if constexpr (detail::ComplexOperand<RHS, Scalar>) {
      *this = *this / rhs;
    } else {
      const Complex& r = rhs;
      *this = *this / r;
    }
    return *this;
  }

  /// Complex-scalar addition operator.
  ///
  /// @tparam RHS Operator right-hand side type.
  /// @param lhs Operator left-hand side.
  /// @param rhs Operator right-hand side.
  /// @return Result of addition.
  template <detail::ComplexOperand<Scalar> RHS>
  friend Complex operator+(const Complex& lhs, const RHS& rhs) {
    const Complex& r = rhs;
    return Complex{lhs.m_real + r.m_real, lhs.m_imag + r.m_imag};
  }

  /// Scalar-Complex addition operator.
  ///
  /// @tparam LHS Operator left-hand side type.
  /// @param lhs Operator left-hand side.
  /// @param rhs Operator right-hand side.
  /// @return Result of addition.
  template <detail::ComplexOperand<Scalar> LHS>
    requires(!detail::SleipnirComplex<LHS, Scalar>)
  friend Complex operator+(const LHS& lhs, const Complex& rhs) {
    return Complex{lhs} + rhs;
  }

  /// Complex compound addition operator.
  ///
  /// @tparam RHS Operator right-hand side type: a ComplexOperand, or a matrix
  ///     of autodiff expressions that converts to a Complex.
  /// @param rhs Operator right-hand side.
  /// @return Result of addition.
  template <typename RHS>
    requires detail::ComplexOperand<RHS, Scalar> ||
             std::convertible_to<const RHS&, Complex>
  Complex& operator+=(const RHS& rhs) {
    const Complex& r = rhs;
    *this = *this + r;
    return *this;
  }

  /// Complex-scalar subtraction operator.
  ///
  /// @tparam RHS Operator right-hand side type.
  /// @param lhs Operator left-hand side.
  /// @param rhs Operator right-hand side.
  /// @return Result of subtraction.
  template <detail::ComplexOperand<Scalar> RHS>
  friend Complex operator-(const Complex& lhs, const RHS& rhs) {
    const Complex& r = rhs;
    return Complex{lhs.m_real - r.m_real, lhs.m_imag - r.m_imag};
  }

  /// Scalar-Complex subtraction operator.
  ///
  /// @tparam LHS Operator left-hand side type.
  /// @param lhs Operator left-hand side.
  /// @param rhs Operator right-hand side.
  /// @return Result of subtraction.
  template <detail::ComplexOperand<Scalar> LHS>
    requires(!detail::SleipnirComplex<LHS, Scalar>)
  friend Complex operator-(const LHS& lhs, const Complex& rhs) {
    return Complex{lhs} - rhs;
  }

  /// Complex compound subtraction operator.
  ///
  /// @tparam RHS Operator right-hand side type: a ComplexOperand, or a matrix
  ///     of autodiff expressions that converts to a Complex.
  /// @param rhs Operator right-hand side.
  /// @return Result of subtraction.
  template <typename RHS>
    requires detail::ComplexOperand<RHS, Scalar> ||
             std::convertible_to<const RHS&, Complex>
  Complex& operator-=(const RHS& rhs) {
    const Complex& r = rhs;
    *this = *this - r;
    return *this;
  }

  /// Unary plus operator.
  ///
  /// @param lhs Operand for unary plus.
  friend Complex operator+(const Complex& lhs) { return lhs; }

  /// Unary minus operator.
  ///
  /// @param lhs Operand for unary minus.
  friend Complex operator-(const Complex& lhs) {
    return Complex{-lhs.m_real, -lhs.m_imag};
  }

 private:
  /// The real part
  Real<Scalar> m_real;

  /// The imaginary part
  Real<Scalar> m_imag;
};

// @cond Suppress Doxygen
template <typename Element, int Rows, int Cols>
Complex(Matrix<Element, Rows, Cols>) -> Complex<typename Element::Scalar>;

template <std::floating_point T>
Complex(T) -> Complex<T>;

template <typename Scalar>
Complex(std::complex<Scalar>) -> Complex<Scalar>;

template <typename Scalar>
Complex(Real<Scalar>) -> Complex<Scalar>;

template <typename Scalar>
Complex(Real<Scalar>, Real<Scalar>) -> Complex<Scalar>;
// @endcond

/// abs() for Complexes: the magnitude √(a² + b²).
///
/// The magnitude isn't differentiable at zero.
///
/// @tparam Z Complex type.
/// @param x The argument.
/// @return The magnitude of x.
template <typename Z>
  requires detail::SleipnirComplex<Z, typename Z::Scalar>
Real<typename Z::Scalar> abs(const Z& x) {
  return hypot(x.real(), x.imag());
}

/// acos() for Complexes.
///
/// @tparam Z Complex type.
/// @param x The argument.
/// @return The arccosine of x.
template <typename Z>
  requires detail::SleipnirComplex<Z, typename Z::Scalar>
Z acos(const Z& x) {
  using Scalar = typename Z::Scalar;

  return std::numbers::pi_v<Scalar> / Scalar(2) - asin(x);
}

/// arg() for Complexes: the angle atan2(b, a) in radians.
///
/// The angle isn't differentiable at zero or continuous across the negative
/// real axis.
///
/// @tparam Scalar Scalar type.
/// @param x The argument.
/// @return The angle of x in radians.
template <typename Scalar>
Real<Scalar> arg(const Complex<Scalar>& x) {
  return atan2(x.imag(), x.real());
}

/// asin() for Complexes.
///
/// @tparam Z Complex type.
/// @param x The argument.
/// @return The arcsine of x.
template <typename Z>
  requires detail::SleipnirComplex<Z, typename Z::Scalar>
Z asin(const Z& x) {
  using Scalar = typename Z::Scalar;

  // asin(z) = −i log(iz + √(1 − z²))
  Complex<Scalar> w =
      log(Complex{-x.imag(), x.real()} + sqrt(Scalar(1) - x * x));
  return Complex{w.imag(), -w.real()};
}

/// atan() for Complexes.
///
/// @tparam Z Complex type.
/// @param x The argument.
/// @return The arctangent of x.
template <typename Z>
  requires detail::SleipnirComplex<Z, typename Z::Scalar>
Z atan(const Z& x) {
  using Scalar = typename Z::Scalar;

  // atan(z) = i/2 (log(1 − iz) − log(1 + iz))
  Complex<Scalar> w = log(Complex{Scalar(1) + x.imag(), -x.real()}) -
                      log(Complex{Scalar(1) - x.imag(), x.real()});
  return Complex{-w.imag() / Scalar(2), w.real() / Scalar(2)};
}

/// conj() for Complexes.
///
/// @tparam Scalar Scalar type.
/// @param x The argument.
/// @return The complex conjugate of x.
template <typename Scalar>
Complex<Scalar> conj(const Complex<Scalar>& x) {
  return Complex{x.real(), -x.imag()};
}

/// cos() for Complexes.
///
/// @tparam Z Complex type.
/// @param x The argument.
/// @return The cosine of x.
template <typename Z>
  requires detail::SleipnirComplex<Z, typename Z::Scalar>
Z cos(const Z& x) {
  return Complex{cos(x.real()) * cosh(x.imag()),
                 -sin(x.real()) * sinh(x.imag())};
}

/// cosh() for Complexes.
///
/// @tparam Z Complex type.
/// @param x The argument.
/// @return The hyperbolic cosine of x.
template <typename Z>
  requires detail::SleipnirComplex<Z, typename Z::Scalar>
Z cosh(const Z& x) {
  return Complex{cosh(x.real()) * cos(x.imag()),
                 sinh(x.real()) * sin(x.imag())};
}

/// exp() for Complexes.
///
/// @tparam Z Complex type.
/// @param x The argument.
/// @return e raised to the power x.
template <typename Z>
  requires detail::SleipnirComplex<Z, typename Z::Scalar>
Z exp(const Z& x) {
  using Scalar = typename Z::Scalar;

  Real<Scalar> magnitude = exp(x.real());
  return Complex{magnitude * cos(x.imag()), magnitude * sin(x.imag())};
}

/// imag() for Complexes.
///
/// @tparam Scalar Scalar type.
/// @param x The argument.
/// @return The imaginary part of x.
template <typename Scalar>
Real<Scalar> imag(const Complex<Scalar>& x) {
  return x.imag();
}

/// log() for Complexes.
///
/// @tparam Z Complex type.
/// @param x The argument.
/// @return The natural logarithm of x.
template <typename Z>
  requires detail::SleipnirComplex<Z, typename Z::Scalar>
Z log(const Z& x) {
  return Complex{log(abs(x)), arg(x)};
}

/// log10() for Complexes.
///
/// @tparam Z Complex type.
/// @param x The argument.
/// @return The base-10 logarithm of x.
template <typename Z>
  requires detail::SleipnirComplex<Z, typename Z::Scalar>
Z log10(const Z& x) {
  using Scalar = typename Z::Scalar;

  return log(x) / std::numbers::ln10_v<Scalar>;
}

/// polar() for Complexes.
///
/// @tparam Scalar Scalar type.
/// @param magnitude The magnitude r.
/// @param angle The angle θ in radians.
/// @return The complex number with the given magnitude and angle.
template <typename Scalar>
Complex<Scalar> polar(const Real<Scalar>& magnitude,
                      const std::type_identity_t<Real<Scalar>>& angle) {
  return Complex{magnitude * cos(angle), magnitude * sin(angle)};
}

/// pow() for Complexes.
///
/// @tparam Base Base type.
/// @tparam Z Complex type.
/// @param base The base.
/// @param power The power.
/// @return The base raised to the power.
template <typename Base, typename Z>
  requires detail::SleipnirComplex<Z, typename Z::Scalar> &&
           detail::ComplexOperand<Base, typename Z::Scalar> &&
           (!detail::SleipnirComplex<Base, typename Z::Scalar>)
Z pow(const Base& base, const Z& power) {
  using Scalar = typename Z::Scalar;

  return exp(power * log(Complex<Scalar>{base}));
}

/// pow() for Complexes.
///
/// @tparam Z Complex type.
/// @tparam Power Power type.
/// @param base The base.
/// @param power The power.
/// @return The base raised to the power.
template <typename Z, typename Power>
  requires detail::SleipnirComplex<Z, typename Z::Scalar> &&
           detail::ComplexOperand<Power, typename Z::Scalar> &&
           (!detail::SleipnirComplex<Power, typename Z::Scalar>)
Z pow(const Z& base, const Power& power) {
  using Scalar = typename Z::Scalar;

  if constexpr (std::integral<Power>) {
    // Exponentiation by squaring
    Complex result{Scalar(1)};
    Complex<Scalar> factor = base;
    auto n = power;
    if constexpr (std::signed_integral<Power>) {
      if (n < 0) {
        n = -n;
      }
    }
    for (; n > 0; n /= 2) {
      if (n % 2 == 1) {
        result *= factor;
      }
      if (n > 1) {
        factor *= factor;
      }
    }
    if constexpr (std::signed_integral<Power>) {
      if (power < 0) {
        return Scalar(1) / result;
      }
    }
    return result;
  } else {
    return exp(Complex<Scalar>{power} * log(base));
  }
}

/// pow() for Complexes.
///
/// @tparam Z Complex type.
/// @param base The base.
/// @param power The power.
/// @return The base raised to the power.
template <typename Z>
  requires detail::SleipnirComplex<Z, typename Z::Scalar>
Z pow(const Z& base, const Z& power) {
  return exp(power * log(base));
}

/// real() for Complexes.
///
/// @tparam Scalar Scalar type.
/// @param x The argument.
/// @return The real part of x.
template <typename Scalar>
Real<Scalar> real(const Complex<Scalar>& x) {
  return x.real();
}

/// sin() for Complexes.
///
/// @tparam Z Complex type.
/// @param x The argument.
/// @return The sine of x.
template <typename Z>
  requires detail::SleipnirComplex<Z, typename Z::Scalar>
Z sin(const Z& x) {
  return Complex{sin(x.real()) * cosh(x.imag()),
                 cos(x.real()) * sinh(x.imag())};
}

/// sinh() for Complexes.
///
/// @tparam Z Complex type.
/// @param x The argument.
/// @return The hyperbolic sine of x.
template <typename Z>
  requires detail::SleipnirComplex<Z, typename Z::Scalar>
Z sinh(const Z& x) {
  return Complex{sinh(x.real()) * cos(x.imag()),
                 cosh(x.real()) * sin(x.imag())};
}

/// sqrt() for Complexes.
///
/// The square root isn't differentiable at zero.
///
/// @tparam Z Complex type.
/// @param x The argument.
/// @return The square root of x.
template <typename Z>
  requires detail::SleipnirComplex<Z, typename Z::Scalar>
Z sqrt(const Z& x) {
  using Scalar = typename Z::Scalar;

  return polar(sqrt(abs(x)), arg(x) / Scalar(2));
}

/// tan() for Complexes.
///
/// @tparam Z Complex type.
/// @param x The argument.
/// @return The tangent of x.
template <typename Z>
  requires detail::SleipnirComplex<Z, typename Z::Scalar>
Z tan(const Z& x) {
  using Scalar = typename Z::Scalar;

  // tan(a + bi) = (sin 2a + i sinh 2b)/(cos 2a + cosh 2b)
  Real<Scalar> a = Scalar(2) * x.real();
  Real<Scalar> b = Scalar(2) * x.imag();
  Real<Scalar> denom = cos(a) + cosh(b);
  return Complex{sin(a) / denom, sinh(b) / denom};
}

/// tanh() for Complexes.
///
/// @tparam Z Complex type.
/// @param x The argument.
/// @return The hyperbolic tangent of x.
template <typename Z>
  requires detail::SleipnirComplex<Z, typename Z::Scalar>
Z tanh(const Z& x) {
  using Scalar = typename Z::Scalar;

  // tanh(a + bi) = (sinh 2a + i sin 2b)/(cosh 2a + cos 2b)
  Real<Scalar> a = Scalar(2) * x.real();
  Real<Scalar> b = Scalar(2) * x.imag();
  Real<Scalar> denom = cosh(a) + cos(b);
  return Complex{sinh(a) / denom, sin(b) / denom};
}

/// Real-std::complex multiplication operator.
///
/// @tparam Scalar Scalar type.
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return Result of multiplication.
template <typename Scalar>
Complex<Scalar> operator*(const Real<Scalar>& lhs,
                          const std::complex<Scalar>& rhs) {
  return Complex{lhs * rhs.real(), lhs * rhs.imag()};
}

/// std::complex-Real multiplication operator.
///
/// @tparam Scalar Scalar type.
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return Result of multiplication.
template <typename Scalar>
Complex<Scalar> operator*(const std::complex<Scalar>& lhs,
                          const Real<Scalar>& rhs) {
  return rhs * lhs;
}

/// Real-std::complex division operator.
///
/// @tparam Scalar Scalar type.
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return Result of division.
template <typename Scalar>
Complex<Scalar> operator/(const Real<Scalar>& lhs,
                          const std::complex<Scalar>& rhs) {
  return lhs * (Scalar{1} / rhs);
}

/// std::complex-Real division operator.
///
/// @tparam Scalar Scalar type.
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return Result of division.
template <typename Scalar>
Complex<Scalar> operator/(const std::complex<Scalar>& lhs,
                          const Real<Scalar>& rhs) {
  return Complex{lhs.real() / rhs, lhs.imag() / rhs};
}

/// Real-std::complex addition operator.
///
/// @tparam Scalar Scalar type.
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return Result of addition.
template <typename Scalar>
Complex<Scalar> operator+(const Real<Scalar>& lhs,
                          const std::complex<Scalar>& rhs) {
  return Complex{lhs} + rhs;
}

/// std::complex-Real addition operator.
///
/// @tparam Scalar Scalar type.
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return Result of addition.
template <typename Scalar>
Complex<Scalar> operator+(const std::complex<Scalar>& lhs,
                          const Real<Scalar>& rhs) {
  return Complex{rhs} + lhs;
}

/// Real-std::complex subtraction operator.
///
/// @tparam Scalar Scalar type.
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return Result of subtraction.
template <typename Scalar>
Complex<Scalar> operator-(const Real<Scalar>& lhs,
                          const std::complex<Scalar>& rhs) {
  return Complex{lhs} - rhs;
}

/// std::complex-Real subtraction operator.
///
/// @tparam Scalar Scalar type.
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return Result of subtraction.
template <typename Scalar>
Complex<Scalar> operator-(const std::complex<Scalar>& lhs,
                          const Real<Scalar>& rhs) {
  return Complex{lhs} - rhs;
}

/// Equality operator that returns equality constraints on the real and
/// imaginary parts of two Complexes.
///
/// @tparam Scalar Scalar type.
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
/// @return The equality constraints.
template <typename Scalar>
EqualityConstraints<Scalar> operator==(const Complex<Scalar>& lhs,
                                       const Complex<Scalar>& rhs) {
  return {lhs.real() == rhs.real(), lhs.imag() == rhs.imag()};
}

/// Equality operator that returns equality constraints on the real and
/// imaginary parts of a Complex and a scalar.
///
/// @tparam Scalar Scalar type.
/// @tparam RHS Right-hand side type.
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
/// @return The equality constraints.
template <typename Scalar, detail::ComplexOperand<Scalar> RHS>
  requires(!detail::SleipnirComplex<RHS, Scalar>)
EqualityConstraints<Scalar> operator==(const Complex<Scalar>& lhs,
                                       const RHS& rhs) {
  return lhs == Complex<Scalar>{rhs};
}

/// Equality operator that returns equality constraints on the real and
/// imaginary parts of a scalar and a Complex.
///
/// @tparam Scalar Scalar type.
/// @tparam LHS Left-hand side type.
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
/// @return The equality constraints.
template <typename Scalar, detail::ComplexOperand<Scalar> LHS>
  requires(!detail::SleipnirComplex<LHS, Scalar>)
EqualityConstraints<Scalar> operator==(const LHS& lhs,
                                       const Complex<Scalar>& rhs) {
  return Complex<Scalar>{lhs} == rhs;
}

/// Equality operator that returns equality constraints on the real and
/// imaginary parts of a Real and a std::complex.
///
/// @tparam Scalar Scalar type.
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
/// @return The equality constraints.
template <typename Scalar>
EqualityConstraints<Scalar> operator==(const Real<Scalar>& lhs,
                                       const std::complex<Scalar>& rhs) {
  return Complex{lhs} == rhs;
}

/// Equality operator that returns equality constraints on the real and
/// imaginary parts of a std::complex and a Real.
///
/// @tparam Scalar Scalar type.
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
/// @return The equality constraints.
template <typename Scalar>
EqualityConstraints<Scalar> operator==(const std::complex<Scalar>& lhs,
                                       const Real<Scalar>& rhs) {
  return lhs == Complex{rhs};
}

/// Returns t if the equality constraint cond is satisfied, otherwise f.
///
/// @tparam Scalar Scalar type.
/// @tparam T Type of the value selected when cond is satisfied.
/// @tparam F Type of the value selected when cond is violated.
/// @param cond A scalar equality constraint.
/// @param t Value selected when cond is satisfied.
/// @param f Value selected when cond is violated.
/// @return t if cond is satisfied, otherwise f.
template <typename Scalar, detail::ComplexOperand<Scalar> T,
          detail::ComplexOperand<Scalar> F>
  requires ComplexLike<T> || ComplexLike<F>
Complex<Scalar> if_else(const EqualityConstraints<Scalar>& cond, const T& t,
                        const F& f) {
  const Complex<Scalar>& ct = t;
  const Complex<Scalar>& cf = f;
  return Complex{if_else(cond, ct.real(), cf.real()),
                 if_else(cond, ct.imag(), cf.imag())};
}

/// Returns t if the inequality constraint cond is satisfied, otherwise f.
///
/// @tparam Scalar Scalar type.
/// @tparam T Type of the value selected when cond is satisfied.
/// @tparam F Type of the value selected when cond is violated.
/// @param cond A scalar inequality constraint.
/// @param t Value selected when cond is satisfied.
/// @param f Value selected when cond is violated.
/// @return t if cond is satisfied, otherwise f.
template <typename Scalar, detail::ComplexOperand<Scalar> T,
          detail::ComplexOperand<Scalar> F>
  requires ComplexLike<T> || ComplexLike<F>
Complex<Scalar> if_else(const InequalityConstraints<Scalar>& cond, const T& t,
                        const F& f) {
  const Complex<Scalar>& ct = t;
  const Complex<Scalar>& cf = f;
  return Complex{if_else(cond, ct.real(), cf.real()),
                 if_else(cond, ct.imag(), cf.imag())};
}

}  // namespace slp

namespace Eigen {

/// NumTraits specialization that allows instantiating Eigen types with
/// Complex.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
struct NumTraits<slp::Complex<Scalar>> : NumTraits<std::complex<Scalar>> {
  /// Real type.
  using Real = slp::Real<Scalar>;
  /// Non-integer type.
  using NonInteger = slp::Complex<Scalar>;
  /// Nested type.
  using Nested = slp::Complex<Scalar>;
  /// Literal type.
  using Literal = slp::Complex<Scalar>;

  /// Is complex.
  static constexpr int IsComplex = 1;
  /// Is integer.
  static constexpr int IsInteger = 0;
  /// Is signed.
  static constexpr int IsSigned = 1;
  /// Require initialization.
  static constexpr int RequireInitialization = 1;

  // Costs are in units of a double read. A Complex holds two Reals, an add
  // is two Real adds, and a multiply is four Real multiplies and two Real
  // adds.

  /// Read cost.
  static constexpr int ReadCost = 2 * NumTraits<slp::Real<Scalar>>::ReadCost;
  /// Add cost.
  static constexpr int AddCost = 2 * NumTraits<slp::Real<Scalar>>::AddCost;
  /// Multiply cost.
  static constexpr int MulCost = 4 * NumTraits<slp::Real<Scalar>>::MulCost +
                                 2 * NumTraits<slp::Real<Scalar>>::AddCost;
};

}  // namespace Eigen
