// Copyright (c) Sleipnir contributors

#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <limits>
#include <type_traits>
#include <utility>

#include <Eigen/Core>

#include "sleipnir/autodiff/expression_type.hpp"
#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/util/assert.hpp"
#include "sleipnir/util/concepts.hpp"
#include "sleipnir/util/empty.hpp"

namespace slp {

namespace detail {

/// Returns atan2(n, w)/n, where n = √n².
///
/// Near n = 0, atan2(n, w)/n loses precision, and its derivatives are infinite
/// at n = 0. Where w > 0 and n is small relative to w, this uses
///
///   atan2(n, w)/n = 1/w atan(√t)/√t
///                 = 1/w (1 − t/3 + t²/5 − t³/7 + …)
///
/// with t = n²/w², a series in n² that's smooth at n = 0. Truncating it after
/// t⁷ makes its Hessian error grow like n¹⁴, and the atan2 form's Hessian
/// roundoff grows like ε/n³, so they cross at t ≈ ε^(2/17).
///
/// The result is infinite at n = 0 with w < 0.
///
/// @param n_sq n².
/// @param w w.
/// @return atan2(n, w)/n.
template <typename Scalar>
Real<Scalar> atan2_over_norm(const Real<Scalar>& n_sq, const Real<Scalar>& w) {
  using std::pow;

  const Scalar t_max =
      pow(std::numeric_limits<Scalar>::epsilon(), Scalar(2) / Scalar(17));

  // Both branches are evaluated, and an unselected branch's infinite partial
  // derivatives would turn its zero adjoint into NaN, so each branch gets a
  // safe constant input when it's not selected. The series branch needs
  // w > 0, where t_max w|w| = t_max w².
  Real<Scalar> t_max_w_abs_w = t_max * w * abs(w);
  auto select = [&](const Real<Scalar>& series_value,
                    const Real<Scalar>& atan2_value) {
    return if_else(n_sq < t_max_w_abs_w, series_value, atan2_value);
  };

  // Series branch
  Real<Scalar> series_w = select(w, Real{Scalar(1)});
  Real<Scalar> t = select(n_sq, Real{Scalar(0)}) / (series_w * series_w);
  Real series{Scalar(-1) / Scalar(15)};
  for (int m = 6; m >= 0; --m) {
    Scalar coeff = Scalar(m % 2 == 0 ? 1 : -1) / Scalar(2 * m + 1);
    series = coeff + t * series;
  }

  // atan2 branch
  Real<Scalar> n = sqrt(select(Real{Scalar(1)}, n_sq));

  return select(series / series_w, atan2(n, w) / n);
}

}  // namespace detail

template <typename Scalar>
class Problem;

template <typename Scalar>
class Rotation2;

template <typename Scalar>
class Rotation3;

template <typename Scalar>
class UnitVector;

namespace detail {

/// Returns whether every element of a unit vector is constant.
///
/// @param v The unit vector.
/// @return Whether every element is constant.
template <typename Scalar>
bool is_constant(const UnitVector<Scalar>& v) {
  return std::ranges::all_of(v, [](const Real<Scalar>& elem) {
    return elem.type() == ExpressionType::CONSTANT;
  });
}

/// Returns the sphere's logarithm map log_b(a) in an orthonormal basis of b's
/// tangent space.
///
/// log_b(a) is the tangent vector at b that points toward a, with length equal
/// to the angle between a and b. Its only zero is a = b.
///
/// The basis comes from a Householder reflection built around b's current
/// value. It's valid unless b later moves to that reflection's one singular
/// point, which is more than 90° from b's current value.
///
/// @param a The unit vector the logarithm points to.
/// @param b The unit vector whose tangent space the logarithm is in.
/// @pre a and b have the same dimension.
/// @return The n − 1 components of log_b(a).
template <typename Scalar>
RealVector<Scalar> sphere_log(const UnitVector<Scalar>& a,
                              const UnitVector<Scalar>& b) {
  slp_assert(a.rows() == b.rows());

  const RealVector<Scalar> a_vec = a;
  RealVector<Scalar> b_vec = b;

  // With w = a·b and a's component orthogonal to b r = a − wb,
  //
  //   log_b(a) = atan2(‖r‖, w)/‖r‖ r
  Real<Scalar> w = a.dot(b_vec);
  RealVector<Scalar> r = a_vec - w * b_vec;
  Real<Scalar> r_sq = (r.T() * r)[0];
  RealVector<Scalar> log = atan2_over_norm(r_sq, w) * r;

  // The Householder reflection H = I − 2vvᵀ/vᵀv with v = b + s eₚ maps b to
  // −s eₚ, so its other columns are an orthonormal basis of b's tangent
  // space. Choosing eₚ as b's largest axis and s as that element's sign keeps
  // vᵀv ≥ 2 near b's current value.
  using std::abs;
  Eigen::VectorX<Scalar> b_value = b_vec.value();
  int p = 0;
  for (int i = 1; i < b.rows(); ++i) {
    if (abs(b_value[i]) > abs(b_value[p])) {
      p = i;
    }
  }
  const Scalar s = b_value[p] >= Scalar(0) ? Scalar(1) : Scalar(-1);
  RealVector<Scalar> v = b_vec;
  v[p] = v[p] + s;

  // Column j of H dotted with log_b(a) is log_j − 2vⱼ(vᵀlog)/vᵀv
  Real<Scalar> scale = Scalar(2) * (v.T() * log)[0] / (v.T() * v)[0];
  RealVector<Scalar> result{detail::empty, b.rows() - 1, 1};
  for (int j = 0, row = 0; j < b.rows(); ++j) {
    if (j != p) {
      result[row++] = log[j] - v[j] * scale;
    }
  }
  return result;
}

}  // namespace detail

/// A unit-length column vector of autodiff expressions.
///
/// UnitVectors are created by Problem::unit_vector_decision_variable(n), which
/// keeps them on the unit sphere during the solve, from constant Eigen
/// vectors, and by operations that preserve unit length, like negation and
/// rotate_by(). Operations that don't preserve unit length, like addition and
/// scaling, return a RealVector.
///
/// Elements are read-only. A UnitVector converts implicitly to a RealVector or
/// RealMatrix for use in general expressions.
///
/// @tparam Scalar_ Scalar type.
template <typename Scalar_>
class UnitVector {
 public:
  /// Scalar type alias.
  using Scalar = Scalar_;

  /// Constructs a constant unit vector from the normalized values.
  ///
  /// @param values The values.
  /// @pre values is a column vector.
  /// @pre values has nonzero norm.
  template <typename Derived>
    requires std::same_as<typename Derived::Scalar, Scalar>
  explicit UnitVector(const Eigen::MatrixBase<Derived>& values)
      : m_storage{detail::empty, static_cast<int>(values.rows()), 1} {
    slp_assert(values.cols() == 1);

    Scalar norm = values.norm();
    slp_assert(norm > Scalar(0));
    for (int row = 0; row < values.rows(); ++row) {
      m_storage[row] = Real{values[row] / norm};
    }
  }

  /// Returns the number of rows.
  ///
  /// @return The number of rows.
  int rows() const { return m_storage.rows(); }

  /// Returns the number of columns, which is always 1.
  ///
  /// @return The number of columns.
  int cols() const { return 1; }

  /// Returns an element.
  ///
  /// @param row The row of the element to return.
  /// @pre 0 ≤ row < rows().
  /// @return An element.
  const Real<Scalar>& operator[](int row) const {
    slp_assert(row >= 0 && row < rows());
    return m_storage[row];
  }

  /// Returns an element.
  ///
  /// @param row The row of the element to return.
  /// @param col The column of the element to return.
  /// @pre 0 ≤ row < rows().
  /// @pre col = 0.
  /// @return An element.
  const Real<Scalar>& operator[](int row, [[maybe_unused]] int col) const {
    slp_assert(row >= 0 && row < rows() && col == 0);
    return m_storage[row];
  }

  /// Returns an element's value.
  ///
  /// @param row The row of the element whose value to return.
  /// @pre 0 ≤ row < rows().
  /// @return An element's value.
  Scalar value(int row) {
    slp_assert(row >= 0 && row < rows());
    return m_storage.value(row);
  }

  /// Returns the vector's values.
  ///
  /// @return The vector's values.
  Eigen::VectorX<Scalar> value() { return m_storage.value(); }

  /// Sets the vector's values to the normalized values.
  ///
  /// This is only meaningful for UnitVectors created by
  /// Problem::unit_vector_decision_variable(n) or
  /// Problem::unit_vector_parameter(n).
  ///
  /// @param values The values.
  /// @pre values is a column vector with as many rows as the vector.
  /// @pre values has nonzero norm.
  template <typename Derived>
    requires std::same_as<typename Derived::Scalar, Scalar>
  void set_value(const Eigen::MatrixBase<Derived>& values) {
    slp_assert(values.rows() == rows() && values.cols() == 1);

    Scalar norm = values.norm();
    slp_assert(norm > Scalar(0));
    m_storage.set_value((values / norm).eval());
  }

  /// Implicit conversion to a RealVector or RealMatrix.
  ///
  /// @tparam Cols Number of columns at compile time: 1 or Dynamic.
  /// @return The vector as a column vector.
  template <int Cols>
  // NOLINTNEXTLINE (google-explicit-constructor)
  operator Matrix<Real<Scalar>, Dynamic, Cols>() const {
    return m_storage;
  }

  /// Returns the transpose.
  ///
  /// @return The transpose.
  RealRowVector<Scalar> T() const { return m_storage.T(); }

  /// Returns the dot product with another vector.
  ///
  /// @param rhs The other vector.
  /// @pre rhs has as many rows as the vector.
  /// @return The dot product.
  Real<Scalar> dot(const RealVector<Scalar>& rhs) const {
    slp_assert(rhs.rows() == rows());

    Real result{Scalar(0)};
    for (int row = 0; row < rows(); ++row) {
      result += m_storage[row] * rhs[row];
    }
    return result;
  }

  /// Returns the cross product with another vector.
  ///
  /// @param rhs The other vector.
  /// @pre The vector and rhs are 3D.
  /// @return The cross product.
  RealVector<Scalar> cross(const RealVector<Scalar>& rhs) const {
    slp_assert(rows() == 3 && rhs.rows() == 3);

    return RealVector{{m_storage[1] * rhs[2] - m_storage[2] * rhs[1]},
                      {m_storage[2] * rhs[0] - m_storage[0] * rhs[2]},
                      {m_storage[0] * rhs[1] - m_storage[1] * rhs[0]}};
  }

  /// Returns this 3D unit vector rotated by a rotation.
  ///
  /// @param q The rotation.
  /// @return The rotated unit vector.
  template <std::same_as<Rotation3<Scalar>> Rotation>
  UnitVector rotate_by(const Rotation& q) const {
    return UnitVector{q.rotate(m_storage)};
  }

  /// Returns this 2D unit vector rotated by a rotation.
  ///
  /// @param z The rotation.
  /// @pre The vector is 2D.
  /// @return The rotated unit vector.
  template <std::same_as<Rotation2<Scalar>> Rotation>
  UnitVector rotate_by(const Rotation& z) const {
    slp_assert(rows() == 2);

    const auto& v = m_storage;
    const auto& c = z.cos();
    const auto& s = z.sin();

    return UnitVector{RealVector{{c * v[0] - s * v[1]}, {s * v[0] + c * v[1]}}};
  }

  /// Returns an iterator to the beginning of the vector.
  ///
  /// @return An iterator to the beginning of the vector.
  auto begin() const { return m_storage.cbegin(); }

  /// Returns an iterator to the end of the vector.
  ///
  /// @return An iterator to the end of the vector.
  auto end() const { return m_storage.cend(); }

 private:
  RealVector<Scalar> m_storage;

  // Problem::unit_vector_decision_variable() wraps its decision variables
  // without normalizing them
  friend class Problem<Scalar>;

  // The negation of a unit vector is unit-length, so it's wrapped without
  // normalizing
  template <typename S>
  friend UnitVector<S> operator-(const UnitVector<S>& v);

  explicit UnitVector(RealVector<Scalar> storage)
      : m_storage{std::move(storage)} {}
};

template <typename Derived>
UnitVector(const Eigen::MatrixBase<Derived>&)
    -> UnitVector<typename Derived::Scalar>;

/// Unary minus operator.
///
/// @param v The vector.
/// @return The negated vector, which is also unit-length.
template <typename Scalar>
UnitVector<Scalar> operator-(const UnitVector<Scalar>& v) {
  return UnitVector<Scalar>{-RealVector<Scalar>{v}};
}

/// Unary plus operator.
///
/// @param v The vector.
/// @return The vector.
template <typename Scalar>
UnitVector<Scalar> operator+(const UnitVector<Scalar>& v) {
  return v;
}

// Matrix's arithmetic operators are templates that don't consider
// conversions, so these cover UnitVector operands.

/// Multiplication operator.
///
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return The product.
template <typename Scalar, typename LHS>
  requires(EigenRealMatrixLike<LHS> || SleipnirRealMatrixLike<LHS, Scalar> ||
           (RealScalarLike<LHS> && !SleipnirType<LHS>))
auto operator*(const LHS& lhs, const UnitVector<Scalar>& rhs) {
  return lhs * RealVector<Scalar>{rhs};
}

/// Multiplication operator.
///
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return The product.
template <typename Scalar, typename RHS>
  requires(EigenRealMatrixLike<RHS> || SleipnirRealMatrixLike<RHS, Scalar> ||
           (RealScalarLike<RHS> && !SleipnirType<RHS>))
auto operator*(const UnitVector<Scalar>& lhs, const RHS& rhs) {
  return RealVector<Scalar>{lhs} * rhs;
}

/// Multiplication operator.
///
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return The product.
template <typename Scalar>
auto operator*(const std::type_identity_t<Real<Scalar>>& lhs,
               const UnitVector<Scalar>& rhs) {
  return lhs * RealVector<Scalar>{rhs};
}

/// Multiplication operator.
///
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return The product.
template <typename Scalar>
auto operator*(const UnitVector<Scalar>& lhs,
               const std::type_identity_t<Real<Scalar>>& rhs) {
  return RealVector<Scalar>{lhs} * rhs;
}

/// Division operator.
///
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return The quotient.
template <typename Scalar, RealScalarLike RHS>
auto operator/(const UnitVector<Scalar>& lhs, const RHS& rhs) {
  return RealVector<Scalar>{lhs} / rhs;
}

/// Addition operator.
///
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return The sum.
template <typename Scalar>
auto operator+(const UnitVector<Scalar>& lhs, const UnitVector<Scalar>& rhs) {
  return RealVector<Scalar>{lhs} + RealVector<Scalar>{rhs};
}

/// Addition operator.
///
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return The sum.
template <typename Scalar, typename LHS>
  requires(EigenRealMatrixLike<LHS> || SleipnirRealMatrixLike<LHS, Scalar>)
auto operator+(const LHS& lhs, const UnitVector<Scalar>& rhs) {
  return lhs + RealVector<Scalar>{rhs};
}

/// Addition operator.
///
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return The sum.
template <typename Scalar, typename RHS>
  requires(EigenRealMatrixLike<RHS> || SleipnirRealMatrixLike<RHS, Scalar>)
auto operator+(const UnitVector<Scalar>& lhs, const RHS& rhs) {
  return RealVector<Scalar>{lhs} + rhs;
}

/// Subtraction operator.
///
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return The difference.
template <typename Scalar>
auto operator-(const UnitVector<Scalar>& lhs, const UnitVector<Scalar>& rhs) {
  return RealVector<Scalar>{lhs} - RealVector<Scalar>{rhs};
}

/// Subtraction operator.
///
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return The difference.
template <typename Scalar, typename LHS>
  requires(EigenRealMatrixLike<LHS> || SleipnirRealMatrixLike<LHS, Scalar>)
auto operator-(const LHS& lhs, const UnitVector<Scalar>& rhs) {
  return lhs - RealVector<Scalar>{rhs};
}

/// Subtraction operator.
///
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return The difference.
template <typename Scalar, typename RHS>
  requires(EigenRealMatrixLike<RHS> || SleipnirRealMatrixLike<RHS, Scalar>)
auto operator-(const UnitVector<Scalar>& lhs, const RHS& rhs) {
  return RealVector<Scalar>{lhs} - rhs;
}

/// Equality operator that returns an equality constraint for two unit
/// vectors.
///
/// The constraint is that the angle between the vectors is zero. Unit vectors
/// in ℝⁿ have n − 1 degrees of freedom, so it's n − 1 equations instead of
/// the n redundant equations of lhs − rhs = 0. Its only solution is lhs =
/// rhs.
///
/// If both vectors are decision variables, the constraint is built around
/// rhs's value when it's created, so set initial values first.
///
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
/// @return The equality constraint.
template <typename Scalar>
EqualityConstraints<Scalar> operator==(const UnitVector<Scalar>& lhs,
                                       const UnitVector<Scalar>& rhs) {
  // Build the basis around a constant operand, since its value can't change
  if (detail::is_constant(lhs) && !detail::is_constant(rhs)) {
    return detail::sphere_log(rhs, lhs) == Scalar(0);
  } else {
    return detail::sphere_log(lhs, rhs) == Scalar(0);
  }
}

/// Equality operator that returns an equality constraint for a unit vector
/// and a constant direction.
///
/// The direction is normalized. See operator==(const UnitVector&, const
/// UnitVector&).
///
/// @param lhs Left-hand side.
/// @param rhs Right-hand side. It must have nonzero norm.
/// @return The equality constraint.
template <typename Scalar, typename Derived>
  requires std::same_as<typename Derived::Scalar, Scalar>
EqualityConstraints<Scalar> operator==(const UnitVector<Scalar>& lhs,
                                       const Eigen::MatrixBase<Derived>& rhs) {
  return lhs == UnitVector{rhs};
}

/// Equality operator that returns an equality constraint for a constant
/// direction and a unit vector.
///
/// The direction is normalized. See operator==(const UnitVector&, const
/// UnitVector&).
///
/// @param lhs Left-hand side. It must have nonzero norm.
/// @param rhs Right-hand side.
/// @return The equality constraint.
template <typename Scalar, typename Derived>
  requires std::same_as<typename Derived::Scalar, Scalar>
EqualityConstraints<Scalar> operator==(const Eigen::MatrixBase<Derived>& lhs,
                                       const UnitVector<Scalar>& rhs) {
  return UnitVector{lhs} == rhs;
}

}  // namespace slp
