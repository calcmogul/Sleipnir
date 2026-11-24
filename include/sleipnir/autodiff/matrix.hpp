// Copyright (c) Sleipnir contributors

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/LU>  // IWYU pragma: keep
#include <Eigen/QR>  // IWYU pragma: keep
#include <Eigen/SparseCore>
#include <gch/small_vector.hpp>

#include "sleipnir/autodiff/complex.hpp"
#include "sleipnir/autodiff/expression_graph.hpp"
#include "sleipnir/autodiff/matrix_fwd.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/autodiff/sleipnir_base.hpp"
#include "sleipnir/autodiff/slice.hpp"
#include "sleipnir/autodiff/submatrix.hpp"
#include "sleipnir/util/assert.hpp"
#include "sleipnir/util/concepts.hpp"
#include "sleipnir/util/empty.hpp"
#include "sleipnir/util/symbol_exports.hpp"

namespace slp {

namespace detail {

/// The number of rows of a matrix operand at compile time: 1 or Dynamic.
///
/// Eigen matrices with a fixed number of rows other than 1 map to
/// Dynamic.
///
/// @tparam T Matrix operand type.
template <typename T>
constexpr int rows_v = Dynamic;

template <typename T>
  requires requires { T::RowsAtCompileTime; }
constexpr int rows_v<T> = T::RowsAtCompileTime == 1 ? 1 : Dynamic;

template <typename Element, int Rows, int Cols>
constexpr int rows_v<Matrix<Element, Rows, Cols>> = Rows;

template <typename Mat, int Rows, int Cols>
constexpr int rows_v<Submatrix<Mat, Rows, Cols>> = Rows;

/// The number of columns of a matrix operand at compile time: 1 or Dynamic.
///
/// Eigen matrices with a fixed number of columns other than 1 map to
/// Dynamic.
///
/// @tparam T Matrix operand type.
template <typename T>
constexpr int cols_v = Dynamic;

template <typename T>
  requires requires { T::ColsAtCompileTime; }
constexpr int cols_v<T> = T::ColsAtCompileTime == 1 ? 1 : Dynamic;

template <typename Element, int Rows, int Cols>
constexpr int cols_v<Matrix<Element, Rows, Cols>> = Cols;

template <typename Mat, int Rows, int Cols>
constexpr int cols_v<Submatrix<Mat, Rows, Cols>> = Cols;

/// Returns the numerator P and denominator Q of the (13, 13) Padé approximant
/// of a square matrix's exponential, exp(A)Q ≈ P.
///
/// @tparam Matrix Matrix type.
/// @tparam Scalar Scalar type.
/// @param A The matrix.
/// @return The numerator and denominator.
template <typename Matrix, typename Scalar = typename Matrix::Scalar>
std::pair<Matrix, Matrix> exp_pade(const Matrix& A) {
  // Coefficients for (13, 13) Padé approximant of exp(A) are from the
  // following program:
  //
  // ```python
  // #!/usr/bin/env python
  //
  // import mpmath as mp
  //
  // # https://en.wikipedia.org/wiki/IEEE_754#Basic_and_interchange_formats
  // mp.mp.prec = 113  # quad precision
  //
  // L = 13
  // M = 13
  // p, q = mp.pade(mp.taylor(mp.exp, 0, L + M), L, M)
  //
  // print("constexpr std::array p{")
  // for k, p_k in enumerate(p):
  //     print(f"Scalar({p_k}L){',' if k < len(p) - 1 else '};'}")
  // print("constexpr std::array q{")
  // for k, q_k in enumerate(q):
  //     print(f"Scalar({q_k}L){',' if k < len(q) - 1 else '};'}")
  // ```
  constexpr size_t NUM_COEFFS = 14;
  constexpr std::array p{Scalar(1.0L),
                         Scalar(0.499999999999999999999987615564159L),
                         Scalar(0.119999999999999999999993719796468L),
                         Scalar(0.0183333333333333333333318078905823L),
                         Scalar(0.00199275362318840579710121408775205L),
                         Scalar(0.00016304347826086956521736560868541L),
                         Scalar(1.03519668737060041407846479512981e-05L),
                         Scalar(5.17598343685300207039205144279119e-07L),
                         Scalar(2.04315135665250081725989398668247e-08L),
                         Scalar(6.30602270571759511499920806570486e-10L),
                         Scalar(1.48377004840414002705850442238441e-11L),
                         Scalar(2.52915349159796595521307855480881e-13L),
                         Scalar(2.81017054621996217245857568431558e-15L),
                         Scalar(1.54404975067030888596595580141692e-17L)};
  constexpr std::array q{Scalar(1.0L),
                         Scalar(-0.500000000000000000000012384435841L),
                         Scalar(0.120000000000000000000006104232309L),
                         Scalar(-0.0183333333333333333333347707904729L),
                         Scalar(0.00199275362318840579710166350137732L),
                         Scalar(-0.000163043478260869565217413851346892L),
                         Scalar(1.03519668737060041407885187519331e-05L),
                         Scalar(-5.17598343685300207039443859549262e-07L),
                         Scalar(2.04315135665250081726103781506842e-08L),
                         Scalar(-6.30602270571759511500345035969254e-10L),
                         Scalar(1.48377004840414002705969744674248e-11L),
                         Scalar(-2.52915349159796595521550648156349e-13L),
                         Scalar(2.81017054621996217246180850207342e-15L),
                         Scalar(-1.54404975067030888596810607146175e-17L)};
  static_assert(p.size() == NUM_COEFFS);
  static_assert(q.size() == NUM_COEFFS);

  //     13
  // P = Σ pₖAᵏ
  //    k=0
  //
  //     13
  // Q = Σ qₖAᵏ
  //    k=0
  Matrix P{Eigen::VectorX<Scalar>::Constant(A.rows(), p[0]).asDiagonal()};
  Matrix Q{Eigen::VectorX<Scalar>::Constant(A.rows(), q[0]).asDiagonal()};
  Matrix A_pow = A;
  size_t k = 1;
  while (true) {
    P += p[k] * A_pow;
    Q += q[k] * A_pow;

    ++k;
    if (k < NUM_COEFFS) {
      A_pow *= A;
    } else {
      break;
    }
  }

  return {std::move(P), std::move(Q)};
}

}  // namespace detail

/// A matrix of real-valued autodiff expressions.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
using RealMatrix = Matrix<Real<Scalar>>;

/// A column vector of real-valued autodiff expressions.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
using RealVector = Matrix<Real<Scalar>, Dynamic, 1>;

/// A row vector of real-valued autodiff expressions.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
using RealRowVector = Matrix<Real<Scalar>, 1, Dynamic>;

/// A matrix of complex-valued autodiff expressions.
///
/// @tparam Scalar Scalar type.
template <std::floating_point Scalar>
using ComplexMatrix = Matrix<Complex<Scalar>>;

/// A column vector of complex-valued autodiff expressions.
///
/// @tparam Scalar Scalar type.
template <std::floating_point Scalar>
using ComplexVector = Matrix<Complex<Scalar>, Dynamic, 1>;

/// A row vector of complex-valued autodiff expressions.
///
/// @tparam Scalar Scalar type.
template <std::floating_point Scalar>
using ComplexRowVector = Matrix<Complex<Scalar>, 1, Dynamic>;

namespace detail {

/// Returns true if a square matrix operand's value is symmetric to within
/// √ε times its largest entry, or a scalar operand.
///
/// Values computed from symmetric expressions are symmetric only to rounding,
/// so this catches asymmetric operands, like a transposed product, rather than
/// proving symmetry.
///
/// @tparam Scalar Scalar type.
/// @param operand The operand.
/// @return True if the operand's value is symmetric.
template <typename Scalar, typename T>
bool is_symmetric_value(const T& operand) {
  using std::sqrt;

  if constexpr (ScalarLike<T>) {
    return true;
  } else {
    if (operand.rows() != operand.cols()) {
      return false;
    }

    Eigen::MatrixX<Scalar> M{operand.rows(), operand.cols()};
    for (int row = 0; row < M.rows(); ++row) {
      for (int col = 0; col < M.cols(); ++col) {
        M(row, col) = Real<Scalar>{entry(operand, row, col)}.value();
      }
    }

    Scalar scale = std::max(Scalar(1), M.cwiseAbs().maxCoeff());
    return (M - M.transpose()).cwiseAbs().maxCoeff() <=
           sqrt(std::numeric_limits<Scalar>::epsilon()) * scale;
  }
}

/// Returns equality constraints between the lower triangles of two n × n
/// operands, or between an n × n operand's lower triangle and a scalar.
///
/// @tparam Scalar Scalar type.
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
/// @param n The operands' dimension.
/// @return The n(n + 1)/2 equality constraints.
template <typename Scalar, typename LHS, typename RHS>
EqualityConstraints<Scalar> lower_triangle_equality(const LHS& lhs,
                                                    const RHS& rhs, int n) {
  if constexpr (!ScalarLike<LHS>) {
    slp_assert(lhs.rows() == n && lhs.cols() == n);
  }
  if constexpr (!ScalarLike<RHS>) {
    slp_assert(rhs.rows() == n && rhs.cols() == n);
  }

  EqualityConstraints<Scalar> result{
      std::initializer_list<EqualityConstraints<Scalar>>{}};
  result.constraints.reserve(n * (n + 1) / 2);
  for (int row = 0; row < n; ++row) {
    for (int col = 0; col <= row; ++col) {
      result.constraints.emplace_back(Real<Scalar>{entry(lhs, row, col)} -
                                      entry(rhs, row, col));
    }
  }
  return result;
}

}  // namespace detail

/// A square matrix of autodiff expressions that the user asserts is symmetric.
///
/// It reads a square matrix's lower triangle and mirrors it, so its entries are
/// symmetric by construction and the upper triangle is never read. Equality
/// constraints with it constrain only the lower triangle, so a symmetric n × n
/// expression gives n(n + 1)/2 equations instead of the n² equations of an
/// elementwise comparison, whose duplicated off-diagonal equations make the
/// constraint Jacobian rank deficient.
///
/// Inequalities aren't supported, since for symmetric matrices they're
/// ambiguous between elementwise bounds and the semidefinite ordering.
///
/// @tparam Scalar_ Scalar type.
template <typename Scalar_>
class SymmetricView {
 public:
  /// Scalar type alias.
  using Scalar = Scalar_;

  /// Constructs a symmetric view of a square matrix.
  ///
  /// Matrix::symmetric_view() is shorthand for this.
  ///
  /// When assertions are enabled, the matrix's current value must be
  /// symmetric to within √ε times its largest entry.
  ///
  /// @param matrix The matrix. Its upper triangle isn't read.
  explicit SymmetricView(const RealMatrix<Scalar>& matrix)
      : m_storage{detail::empty, matrix.rows(), matrix.cols()} {
    slp_assert(matrix.rows() == matrix.cols());
    slp_assert(detail::is_symmetric_value<Scalar>(matrix));

    for (int row = 0; row < matrix.rows(); ++row) {
      for (int col = 0; col <= row; ++col) {
        m_storage[row, col] = matrix[row, col];
        m_storage[col, row] = matrix[row, col];
      }
    }
  }

  /// Returns the number of rows.
  ///
  /// @return The number of rows.
  int rows() const { return m_storage.rows(); }

  /// Returns the number of columns.
  ///
  /// @return The number of columns.
  int cols() const { return m_storage.cols(); }

  /// Returns an element. Elements (row, col) and (col, row) are the same
  /// element of the viewed matrix's lower triangle.
  ///
  /// @param row The row of the element to return.
  /// @param col The column of the element to return.
  /// @return An element.
  const Real<Scalar>& operator[](int row, int col) const {
    return m_storage[row, col];
  }

  /// Equality operator that returns equality constraints between the lower
  /// triangles of two symmetric views.
  ///
  /// @param lhs Left-hand side.
  /// @param rhs Right-hand side.
  /// @return The n(n + 1)/2 equality constraints.
  friend EqualityConstraints<Scalar> operator==(const SymmetricView& lhs,
                                                const SymmetricView& rhs) {
    return detail::lower_triangle_equality<Scalar>(lhs, rhs, lhs.rows());
  }

 private:
  // The lower triangle, mirrored so (row, col) and (col, row) alias
  RealMatrix<Scalar> m_storage;
};

/// Equality operator that returns equality constraints between the lower
/// triangles of a symmetric view and another operand.
///
/// The other operand must be symmetric too. If it's a scalar, every entry
/// of the lower triangle is constrained to it.
///
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
/// @return The n(n + 1)/2 equality constraints.
template <typename Scalar, typename RHS>
  requires ScalarLike<RHS> || EigenMatrixLike<RHS> ||
           SleipnirMatrixLike<RHS, Scalar>
EqualityConstraints<Scalar> operator==(const SymmetricView<Scalar>& lhs,
                                       const RHS& rhs) {
  slp_assert(detail::is_symmetric_value<Scalar>(rhs));
  return detail::lower_triangle_equality<Scalar>(lhs, rhs, lhs.rows());
}

/// Equality operator that returns equality constraints between the lower
/// triangles of another operand and a symmetric view.
///
/// The other operand must be symmetric too. If it's a scalar, every entry
/// of the lower triangle is constrained to it.
///
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
/// @return The n(n + 1)/2 equality constraints.
template <typename Scalar, typename LHS>
  requires ScalarLike<LHS> || EigenMatrixLike<LHS> ||
           SleipnirMatrixLike<LHS, Scalar>
EqualityConstraints<Scalar> operator==(const LHS& lhs,
                                       const SymmetricView<Scalar>& rhs) {
  slp_assert(detail::is_symmetric_value<Scalar>(lhs));
  return detail::lower_triangle_equality<Scalar>(lhs, rhs, rhs.rows());
}

/// A matrix of autodiff expressions.
///
/// @tparam Element_ Element type.
/// @tparam Rows Number of rows at compile time: 1 or Dynamic.
/// @tparam Cols Number of columns at compile time: 1 or Dynamic.
template <typename Element_, int Rows, int Cols>
  requires(Rows == 1 || Rows == Dynamic) && (Cols == 1 || Cols == Dynamic)
class Matrix : public SleipnirBase {
 public:
  /// Element type alias.
  using Element = Element_;

  /// Scalar type alias.
  using Scalar = typename Element::Scalar;

  /// Type of an element's value.
  using ElementValue = decltype(std::declval<Element&>().value());

  /// Constructs an empty Matrix.
  Matrix() = default;

  /// Constructs a zero-initialized vector with the given size.
  ///
  /// The vector is a row vector if the type has one row, and a column vector
  /// otherwise.
  ///
  /// @param size The number of vector elements.
  explicit Matrix(int size)
      : Matrix{Rows == 1 ? 1 : size, Rows == 1 ? size : 1} {}

  /// Constructs a zero-initialized Matrix with the given dimensions.
  ///
  /// @param rows The number of matrix rows.
  /// @param cols The number of matrix columns.
  Matrix(int rows, int cols) : m_rows{rows}, m_cols{cols} {
    slp_assert(Rows == Dynamic || m_rows == Rows);
    slp_assert(Cols == Dynamic || m_cols == Cols);

    m_storage.reserve(rows * cols);
    for (int index = 0; index < rows * cols; ++index) {
      m_storage.emplace_back();
    }
  }

  /// Constructs an empty Matrix with the given dimensions.
  ///
  /// @param rows The number of matrix rows.
  /// @param cols The number of matrix columns.
  Matrix(detail::empty_t, int rows, int cols) : m_rows{rows}, m_cols{cols} {
    slp_assert(Rows == Dynamic || m_rows == Rows);
    slp_assert(Cols == Dynamic || m_cols == Cols);

    m_storage.reserve(rows * cols);
    for (int index = 0; index < rows * cols; ++index) {
      m_storage.emplace_back(nullptr);
    }
  }

  /// Constructs a Matrix from a nested list of elements.
  ///
  /// @param list The nested list of elements.
  Matrix(std::initializer_list<std::initializer_list<Element>> list) {
    // Get row and column counts for destination matrix
    m_rows = list.size();
    m_cols = 0;
    if (list.size() > 0) {
      m_cols = list.begin()->size();
    }

    // Assert all column counts are the same
    for ([[maybe_unused]]
         const auto& row : list) {
      slp_assert(static_cast<int>(row.size()) == m_cols);
    }
    slp_assert(Rows == Dynamic || m_rows == Rows);
    slp_assert(Cols == Dynamic || m_cols == Cols);

    m_storage.reserve(rows() * cols());
    for (const auto& row : list) {
      std::ranges::copy(row, std::back_inserter(m_storage));
    }
  }

  /// Constructs a Matrix from a nested list of element values.
  ///
  /// This overload is for Python bindings only.
  ///
  /// @param list The nested list of element values.
  // NOLINTNEXTLINE (google-explicit-constructor)
  Matrix(const std::vector<std::vector<ElementValue>>& list) {
    // Get row and column counts for destination matrix
    m_rows = list.size();
    m_cols = 0;
    if (list.size() > 0) {
      m_cols = list.begin()->size();
    }

    // Assert all column counts are the same
    for ([[maybe_unused]]
         const auto& row : list) {
      slp_assert(static_cast<int>(row.size()) == m_cols);
    }
    slp_assert(Rows == Dynamic || m_rows == Rows);
    slp_assert(Cols == Dynamic || m_cols == Cols);

    m_storage.reserve(rows() * cols());
    for (const auto& row : list) {
      std::ranges::copy(row, std::back_inserter(m_storage));
    }
  }

  /// Constructs a Matrix from a nested list of elements.
  ///
  /// This overload is for Python bindings only.
  ///
  /// @param list The nested list of elements.
  // NOLINTNEXTLINE (google-explicit-constructor)
  Matrix(const std::vector<std::vector<Element>>& list) {
    // Get row and column counts for destination matrix
    m_rows = list.size();
    m_cols = 0;
    if (list.size() > 0) {
      m_cols = list.begin()->size();
    }

    // Assert all column counts are the same
    for ([[maybe_unused]]
         const auto& row : list) {
      slp_assert(static_cast<int>(row.size()) == m_cols);
    }
    slp_assert(Rows == Dynamic || m_rows == Rows);
    slp_assert(Cols == Dynamic || m_cols == Cols);

    m_storage.reserve(rows() * cols());
    for (const auto& row : list) {
      std::ranges::copy(row, std::back_inserter(m_storage));
    }
  }

  /// Constructs a Matrix from an Eigen matrix.
  ///
  /// @tparam Derived Eigen matrix type.
  /// @param values Eigen matrix of values.
  template <typename Derived>
    requires std::same_as<typename Derived::Scalar, Element> ||
                 (!detail::is_complex<Element> &&
                  std::same_as<typename Derived::Scalar, Scalar>)
  // NOLINTNEXTLINE (google-explicit-constructor)
  Matrix(const Eigen::MatrixBase<Derived>& values)
      : m_rows{static_cast<int>(values.rows())},
        m_cols{static_cast<int>(values.cols())} {
    slp_assert(Rows == Dynamic || m_rows == Rows);
    slp_assert(Cols == Dynamic || m_cols == Cols);

    m_storage.reserve(values.rows() * values.cols());
    for (int row = 0; row < values.rows(); ++row) {
      for (int col = 0; col < values.cols(); ++col) {
        m_storage.emplace_back(values[row, col]);
      }
    }
  }

  /// Constructs a Matrix from an Eigen diagonal matrix.
  ///
  /// @tparam Derived Eigen diagonal matrix type.
  /// @param values Diagonal matrix of values.
  template <typename Derived>
    requires std::same_as<typename Derived::Scalar, Scalar> ||
                 std::same_as<typename Derived::Scalar, Element> ||
                 std::same_as<typename Derived::Scalar, ElementValue>
  // NOLINTNEXTLINE (google-explicit-constructor)
  Matrix(const Eigen::DiagonalBase<Derived>& values)
      : m_rows{static_cast<int>(values.rows())},
        m_cols{static_cast<int>(values.cols())} {
    slp_assert(Rows == Dynamic || m_rows == Rows);
    slp_assert(Cols == Dynamic || m_cols == Cols);

    m_storage.reserve(values.rows() * values.cols());
    for (int row = 0; row < values.rows(); ++row) {
      for (int col = 0; col < values.cols(); ++col) {
        if (row == col) {
          m_storage.emplace_back(values.diagonal()[row]);
        } else {
          m_storage.emplace_back(Scalar(0));
        }
      }
    }
  }

  /// Constructs a complex Matrix from its real and imaginary parts.
  ///
  /// @param real The real part.
  /// @param imag The imaginary part.
  Matrix(const RealMatrix<Scalar>& real, const RealMatrix<Scalar>& imag)
    requires detail::is_complex<Element>
      : m_rows{real.rows()}, m_cols{real.cols()} {
    slp_assert(Rows == Dynamic || m_rows == Rows);
    slp_assert(Cols == Dynamic || m_cols == Cols);
    slp_assert(real.rows() == imag.rows() && real.cols() == imag.cols());

    m_storage.reserve(rows() * cols());
    for (int row = 0; row < rows(); ++row) {
      for (int col = 0; col < cols(); ++col) {
        m_storage.emplace_back(real[row, col], imag[row, col]);
      }
    }
  }

  /// Constructs a complex Matrix from an Eigen matrix of complex constants.
  ///
  /// @tparam T Eigen dense or sparse matrix type.
  /// @param values The matrix.
  template <typename T>
    requires detail::is_complex<Element> && (!SleipnirType<T>) &&
                 ComplexLike<T> && detail::ComplexMatrixOperand<T, Scalar>
  // NOLINTNEXTLINE (google-explicit-constructor)
  Matrix(const T& values)
      : m_rows{static_cast<int>(values.rows())},
        m_cols{static_cast<int>(values.cols())} {
    slp_assert(Rows == Dynamic || m_rows == Rows);
    slp_assert(Cols == Dynamic || m_cols == Cols);

    m_storage.reserve(rows() * cols());
    for (int row = 0; row < rows(); ++row) {
      for (int col = 0; col < cols(); ++col) {
        m_storage.emplace_back(Element{detail::entry(values, row, col)});
      }
    }
  }

  /// Constructs a complex Matrix from a real matrix operand.
  ///
  /// @tparam T Matrix operand type.
  /// @param values The matrix.
  template <typename T>
    requires detail::is_complex<Element> && (!ComplexLike<T>) &&
                 detail::ComplexMatrixOperand<T, Scalar>
  explicit Matrix(const T& values)
      : m_rows{static_cast<int>(values.rows())},
        m_cols{static_cast<int>(values.cols())} {
    slp_assert(Rows == Dynamic || m_rows == Rows);
    slp_assert(Cols == Dynamic || m_cols == Cols);

    m_storage.reserve(rows() * cols());
    for (int row = 0; row < rows(); ++row) {
      for (int col = 0; col < cols(); ++col) {
        m_storage.emplace_back(Element{detail::entry(values, row, col)});
      }
    }
  }

  /// Constructs a 1x1 Matrix from an element.
  ///
  /// @param variable Element.
  // NOLINTNEXTLINE (google-explicit-constructor)
  Matrix(const Element& variable) : m_rows{1}, m_cols{1} {
    m_storage.emplace_back(variable);
  }

  /// Constructs a 1x1 Matrix from an element.
  ///
  /// @param variable Element.
  // NOLINTNEXTLINE (google-explicit-constructor)
  Matrix(Element&& variable) : m_rows{1}, m_cols{1} {
    m_storage.emplace_back(std::move(variable));
  }

  /// Constructs a Matrix from a Submatrix.
  ///
  /// @tparam Mat Type of the matrix the Submatrix points to.
  /// @tparam R Number of Submatrix rows at compile time.
  /// @tparam C Number of Submatrix columns at compile time.
  /// @param values Submatrix of values.
  template <typename Mat, int R, int C>
    requires std::same_as<typename Mat::Element, Element>
  // NOLINTNEXTLINE (google-explicit-constructor)
  Matrix(const Submatrix<Mat, R, C>& values)
      : m_rows{values.rows()}, m_cols{values.cols()} {
    slp_assert(Rows == Dynamic || m_rows == Rows);
    slp_assert(Cols == Dynamic || m_cols == Cols);

    m_storage.reserve(rows() * cols());
    for (int row = 0; row < rows(); ++row) {
      for (int col = 0; col < cols(); ++col) {
        m_storage.emplace_back(values[row, col]);
      }
    }
  }

  /// Constructs a Matrix from a Matrix with a different compile-time shape.
  ///
  /// @tparam R Number of rows of the other Matrix at compile time.
  /// @tparam C Number of columns of the other Matrix at compile time.
  /// @param values Matrix of values.
  template <int R, int C>
    requires(R != Rows || C != Cols)
  // NOLINTNEXTLINE (google-explicit-constructor)
  Matrix(const Matrix<Element, R, C>& values)
      : m_rows{values.rows()}, m_cols{values.cols()} {
    slp_assert(Rows == Dynamic || m_rows == Rows);
    slp_assert(Cols == Dynamic || m_cols == Cols);

    m_storage.reserve(rows() * cols());
    for (const auto& elem : values) {
      m_storage.emplace_back(elem);
    }
  }

  /// Constructs a column vector from an element array.
  ///
  /// @param values Element array of values.
  explicit Matrix(std::span<const Element> values)
    requires(Cols == 1)
      : m_rows{static_cast<int>(values.size())}, m_cols{1} {
    slp_assert(Rows == Dynamic || m_rows == Rows);
    slp_assert(Cols == Dynamic || m_cols == Cols);

    m_storage.reserve(rows() * cols());
    for (int row = 0; row < rows(); ++row) {
      for (int col = 0; col < cols(); ++col) {
        m_storage.emplace_back(values[row * cols() + col]);
      }
    }
  }

  /// Constructs a Matrix from an element array.
  ///
  /// @param values Element array of values.
  /// @param rows The number of matrix rows.
  /// @param cols The number of matrix columns.
  Matrix(std::span<const Element> values, int rows, int cols)
      : m_rows{rows}, m_cols{cols} {
    slp_assert(Rows == Dynamic || m_rows == Rows);
    slp_assert(Cols == Dynamic || m_cols == Cols);
    slp_assert(static_cast<int>(values.size()) == rows * cols);

    m_storage.reserve(rows * cols);
    for (int row = 0; row < rows; ++row) {
      for (int col = 0; col < cols; ++col) {
        m_storage.emplace_back(values[row * cols + col]);
      }
    }
  }

  /// Assigns an Eigen matrix to the matrix.
  ///
  /// @tparam Derived Eigen matrix type.
  /// @param values Eigen matrix of values.
  /// @return This matrix.
  template <typename Derived>
    requires std::constructible_from<Matrix, const Derived&>
  Matrix& operator=(const Eigen::MatrixBase<Derived>& values) {
    slp_assert(rows() == values.rows() && cols() == values.cols());

    for (int row = 0; row < values.rows(); ++row) {
      for (int col = 0; col < values.cols(); ++col) {
        (*this)[row, col] = values[row, col];
      }
    }

    return *this;
  }

  /// Assigns a scalar to the matrix.
  ///
  /// This only works for matrices with one row and one column.
  ///
  /// @param value Value to assign.
  /// @return This matrix.
  Matrix& operator=(const detail::ElementOperand<Element> auto& value) {
    slp_assert(rows() == 1 && cols() == 1);

    (*this)[0, 0] = value;

    return *this;
  }

  /// Sets the Matrix's internal values.
  ///
  /// @tparam Derived Eigen matrix type.
  /// @param values Eigen matrix of values.
  template <typename Derived>
    requires std::same_as<typename Derived::Scalar, Scalar> ||
             std::same_as<typename Derived::Scalar, ElementValue>
  void set_value(const Eigen::MatrixBase<Derived>& values) {
    slp_assert(rows() == values.rows() && cols() == values.cols());

    for (int row = 0; row < values.rows(); ++row) {
      for (int col = 0; col < values.cols(); ++col) {
        (*this)[row, col].set_value(ElementValue(values[row, col]));
      }
    }
  }

  /// Returns the element at the given row and column.
  ///
  /// @param row The row.
  /// @param col The column.
  /// @return The element at the given row and column.
  Element& operator[](int row, int col) {
    slp_assert(row >= 0 && row < rows());
    slp_assert(col >= 0 && col < cols());
    return m_storage[row * cols() + col];
  }

  /// Returns the element at the given row and column.
  ///
  /// @param row The row.
  /// @param col The column.
  /// @return The element at the given row and column.
  const Element& operator[](int row, int col) const {
    slp_assert(row >= 0 && row < rows());
    slp_assert(col >= 0 && col < cols());
    return m_storage[row * cols() + col];
  }

  /// Returns the element at the given index.
  ///
  /// @param index The index.
  /// @return The element at the given index.
  Element& operator[](int index) {
    slp_assert(index >= 0 && index < rows() * cols());
    return m_storage[index];
  }

  /// Returns the element at the given index.
  ///
  /// @param index The index.
  /// @return The element at the given index.
  const Element& operator[](int index) const {
    slp_assert(index >= 0 && index < rows() * cols());
    return m_storage[index];
  }

  /// Returns a block of the matrix.
  ///
  /// @param row_offset The row offset of the block selection.
  /// @param col_offset The column offset of the block selection.
  /// @param block_rows The number of rows in the block selection.
  /// @param block_cols The number of columns in the block selection.
  /// @return A block of the matrix.
  Submatrix<Matrix> block(int row_offset, int col_offset, int block_rows,
                          int block_cols) {
    slp_assert(row_offset >= 0 && row_offset <= rows());
    slp_assert(col_offset >= 0 && col_offset <= cols());
    slp_assert(block_rows >= 0 && block_rows <= rows() - row_offset);
    slp_assert(block_cols >= 0 && block_cols <= cols() - col_offset);
    return Submatrix{*this, row_offset, col_offset, block_rows, block_cols};
  }

  /// Returns a block of the matrix.
  ///
  /// @param row_offset The row offset of the block selection.
  /// @param col_offset The column offset of the block selection.
  /// @param block_rows The number of rows in the block selection.
  /// @param block_cols The number of columns in the block selection.
  /// @return A block of the matrix.
  const Submatrix<const Matrix> block(int row_offset, int col_offset,
                                      int block_rows, int block_cols) const {
    slp_assert(row_offset >= 0 && row_offset <= rows());
    slp_assert(col_offset >= 0 && col_offset <= cols());
    slp_assert(block_rows >= 0 && block_rows <= rows() - row_offset);
    slp_assert(block_cols >= 0 && block_cols <= cols() - col_offset);
    return Submatrix{*this, row_offset, col_offset, block_rows, block_cols};
  }

  /// Returns a slice of the matrix.
  ///
  /// @param row_slice The row slice.
  /// @param col_slice The column slice.
  /// @return A slice of the matrix.
  Submatrix<Matrix> operator[](Slice row_slice, Slice col_slice) {
    int row_slice_length = row_slice.adjust(rows());
    int col_slice_length = col_slice.adjust(cols());
    return Submatrix{*this, std::move(row_slice), row_slice_length,
                     std::move(col_slice), col_slice_length};
  }

  /// Returns a slice of the matrix.
  ///
  /// @param row_slice The row slice.
  /// @param col_slice The column slice.
  /// @return A slice of the matrix.
  const Submatrix<const Matrix> operator[](Slice row_slice,
                                           Slice col_slice) const {
    int row_slice_length = row_slice.adjust(rows());
    int col_slice_length = col_slice.adjust(cols());
    return Submatrix{*this, std::move(row_slice), row_slice_length,
                     std::move(col_slice), col_slice_length};
  }

  /// Returns a slice of the matrix.
  ///
  /// The given slices aren't adjusted. This overload is for Python bindings
  /// only.
  ///
  /// @param row_slice The row slice.
  /// @param row_slice_length The row slice length.
  /// @param col_slice The column slice.
  /// @param col_slice_length The column slice length.
  /// @return A slice of the matrix.
  Submatrix<Matrix> operator[](Slice row_slice, int row_slice_length,
                               Slice col_slice, int col_slice_length) {
    return Submatrix{*this, std::move(row_slice), row_slice_length,
                     std::move(col_slice), col_slice_length};
  }

  /// Returns a slice of the matrix.
  ///
  /// The given slices aren't adjusted. This overload is for Python bindings
  /// only.
  ///
  /// @param row_slice The row slice.
  /// @param row_slice_length The row slice length.
  /// @param col_slice The column slice.
  /// @param col_slice_length The column slice length.
  /// @return A slice of the matrix.
  const Submatrix<const Matrix> operator[](Slice row_slice,
                                           int row_slice_length,
                                           Slice col_slice,
                                           int col_slice_length) const {
    return Submatrix{*this, std::move(row_slice), row_slice_length,
                     std::move(col_slice), col_slice_length};
  }

  /// Returns a segment of the vector.
  ///
  /// @param offset The offset of the segment.
  /// @param length The length of the segment.
  /// @return A segment of the vector.
  Submatrix<Matrix, Dynamic, 1> segment(int offset, int length) {
    slp_assert(cols() == 1);
    slp_assert(offset >= 0 && offset < rows());
    slp_assert(length >= 0 && length <= rows() - offset);
    return {*this, offset, 0, length, 1};
  }

  /// Returns a segment of the vector.
  ///
  /// @param offset The offset of the segment.
  /// @param length The length of the segment.
  /// @return A segment of the vector.
  const Submatrix<const Matrix, Dynamic, 1> segment(int offset,
                                                    int length) const {
    slp_assert(cols() == 1);
    slp_assert(offset >= 0 && offset < rows());
    slp_assert(length >= 0 && length <= rows() - offset);
    return {*this, offset, 0, length, 1};
  }

  /// Returns a row slice of the matrix.
  ///
  /// @param row The row to slice.
  /// @return A row slice of the matrix.
  Submatrix<Matrix, 1, Cols> row(int row) {
    slp_assert(row >= 0 && row < rows());
    return {*this, row, 0, 1, cols()};
  }

  /// Returns a row slice of the matrix.
  ///
  /// @param row The row to slice.
  /// @return A row slice of the matrix.
  const Submatrix<const Matrix, 1, Cols> row(int row) const {
    slp_assert(row >= 0 && row < rows());
    return {*this, row, 0, 1, cols()};
  }

  /// Returns a column slice of the matrix.
  ///
  /// @param col The column to slice.
  /// @return A column slice of the matrix.
  Submatrix<Matrix, Rows, 1> col(int col) {
    slp_assert(col >= 0 && col < cols());
    return {*this, 0, col, rows(), 1};
  }

  /// Returns a column slice of the matrix.
  ///
  /// @param col The column to slice.
  /// @return A column slice of the matrix.
  const Submatrix<const Matrix, Rows, 1> col(int col) const {
    slp_assert(col >= 0 && col < cols());
    return {*this, 0, col, rows(), 1};
  }

  /// Compound matrix multiplication-assignment operator.
  ///
  /// @param rhs Operand to multiply.
  /// @return Result of multiplication.
  Matrix& operator*=(const detail::MatrixOperand<Element> auto& rhs) {
    slp_assert(cols() == rhs.rows() && cols() == rhs.cols());

    for (int i = 0; i < rows(); ++i) {
      Matrix<Element, 1, Cols> lhs_old_row = row(i);
      for (int j = 0; j < rhs.cols(); ++j) {
        Element sum{Scalar(0)};
        for (int k = 0; k < cols(); ++k) {
          sum += lhs_old_row[k] * detail::entry(rhs, k, j);
        }
        (*this)[i, j] = sum;
      }
    }

    return *this;
  }

  /// Compound matrix-scalar multiplication-assignment operator.
  ///
  /// @param rhs Operand to multiply.
  /// @return Result of multiplication.
  Matrix& operator*=(const detail::ElementOperand<Element> auto& rhs) {
    for (int row = 0; row < rows(); ++row) {
      for (int col = 0; col < cols(); ++col) {
        (*this)[row, col] *= rhs;
      }
    }

    return *this;
  }

  /// Compound matrix division-assignment operator.
  ///
  /// @param rhs Operand to divide.
  /// @return Result of division.
  Matrix& operator/=(const detail::ElementOperand<Element> auto& rhs) {
    for (int row = 0; row < rows(); ++row) {
      for (int col = 0; col < cols(); ++col) {
        (*this)[row, col] /= rhs;
      }
    }

    return *this;
  }

  /// Compound addition-assignment operator.
  ///
  /// @param rhs Operand to add.
  /// @return Result of addition.
  Matrix& operator+=(const detail::MatrixOperand<Element> auto& rhs) {
    slp_assert(rows() == rhs.rows() && cols() == rhs.cols());

    for (int row = 0; row < rows(); ++row) {
      for (int col = 0; col < cols(); ++col) {
        (*this)[row, col] += detail::entry(rhs, row, col);
      }
    }

    return *this;
  }

  /// Compound addition-assignment operator.
  ///
  /// @param rhs Operand to add.
  /// @return Result of addition.
  Matrix& operator+=(const detail::ElementOperand<Element> auto& rhs) {
    slp_assert(rows() == 1 && cols() == 1);

    for (int row = 0; row < rows(); ++row) {
      for (int col = 0; col < cols(); ++col) {
        (*this)[row, col] += rhs;
      }
    }

    return *this;
  }

  /// Compound subtraction-assignment operator.
  ///
  /// @param rhs Operand to subtract.
  /// @return Result of subtraction.
  Matrix& operator-=(const detail::MatrixOperand<Element> auto& rhs) {
    slp_assert(rows() == rhs.rows() && cols() == rhs.cols());

    for (int row = 0; row < rows(); ++row) {
      for (int col = 0; col < cols(); ++col) {
        (*this)[row, col] -= detail::entry(rhs, row, col);
      }
    }

    return *this;
  }

  /// Compound subtraction-assignment operator.
  ///
  /// @param rhs Operand to subtract.
  /// @return Result of subtraction.
  Matrix& operator-=(const detail::ElementOperand<Element> auto& rhs) {
    slp_assert(rows() == 1 && cols() == 1);

    for (int row = 0; row < rows(); ++row) {
      for (int col = 0; col < cols(); ++col) {
        (*this)[row, col] -= rhs;
      }
    }

    return *this;
  }

  /// Implicit conversion operator from a Matrix whose type is 1x1 to its
  /// element.
  // NOLINTNEXTLINE (google-explicit-constructor)
  operator Element() const
    requires(Rows == 1 && Cols == 1)
  {
    return (*this)[0, 0];
  }

  /// Explicit conversion operator from a 1x1 Matrix to its element.
  explicit operator Element() const
    requires(Rows != 1 || Cols != 1)
  {
    slp_assert(rows() == 1 && cols() == 1);
    return (*this)[0, 0];
  }

  /// Returns the transpose of the matrix.
  ///
  /// @return The transpose of the matrix.
  Matrix<Element, Cols, Rows> T() const {
    Matrix<Element, Cols, Rows> result{detail::empty, cols(), rows()};

    for (int row = 0; row < rows(); ++row) {
      for (int col = 0; col < cols(); ++col) {
        result[col, row] = (*this)[row, col];
      }
    }

    return result;
  }

  /// Returns a view of this square matrix that asserts it's symmetric.
  ///
  /// The view reads the lower triangle and mirrors it, so the upper triangle
  /// is never read. Equality constraints with the view constrain only the
  /// lower triangle, which avoids the duplicated off-diagonal equations of an
  /// elementwise comparison. For example, a symmetric residual R is
  /// constrained to zero with `R.symmetric_view() == 0`.
  ///
  /// When assertions are enabled, the matrix's current value must be
  /// symmetric to within √ε times its largest entry.
  ///
  /// @return A symmetric view of this matrix.
  SymmetricView<Scalar> symmetric_view() const
    requires(!detail::is_complex<Element>)
  {
    return SymmetricView<Scalar>{*this};
  }

  /// Returns the trace of the matrix, the sum of its diagonal.
  ///
  /// @return The trace of the matrix.
  Element trace() const {
    slp_assert(rows() == cols());

    Element result{Scalar(0)};

    for (int row = 0; row < rows(); ++row) {
      result += (*this)[row, row];
    }

    return result;
  }

  /// Returns the coefficient-wise complex conjugate of the matrix.
  ///
  /// @return The coefficient-wise complex conjugate of the matrix.
  Matrix conj() const
    requires detail::is_complex<Element>
  {
    return cwise_transform([](const Element& z) { return slp::conj(z); });
  }

  /// Returns the conjugate transpose of the matrix.
  ///
  /// @return The conjugate transpose of the matrix.
  Matrix<Element, Cols, Rows> H() const
    requires detail::is_complex<Element>
  {
    Matrix<Element, Cols, Rows> result{detail::empty, cols(), rows()};

    for (int row = 0; row < rows(); ++row) {
      for (int col = 0; col < cols(); ++col) {
        result[col, row] = slp::conj((*this)[row, col]);
      }
    }

    return result;
  }

  /// Returns the real part of each element.
  ///
  /// @return The real part of each element.
  Matrix<Real<Scalar>, Rows, Cols> real() const
    requires detail::is_complex<Element>
  {
    return cwise_transform([](const Element& z) { return z.real(); });
  }

  /// Returns the imaginary part of each element.
  ///
  /// @return The imaginary part of each element.
  Matrix<Real<Scalar>, Rows, Cols> imag() const
    requires detail::is_complex<Element>
  {
    return cwise_transform([](const Element& z) { return z.imag(); });
  }

  /// Returns the number of rows in the matrix.
  ///
  /// @return The number of rows in the matrix.
  int rows() const { return m_rows; }

  /// Returns the number of columns in the matrix.
  ///
  /// @return The number of columns in the matrix.
  int cols() const { return m_cols; }

  /// Returns an element of the matrix.
  ///
  /// @param row The row of the element to return.
  /// @param col The column of the element to return.
  /// @return An element of the matrix.
  ElementValue value(int row, int col) { return (*this)[row, col].value(); }

  /// Returns an element of the matrix.
  ///
  /// @param index The index of the element to return.
  /// @return An element of the matrix.
  ElementValue value(int index) { return (*this)[index].value(); }

  /// Returns the contents of the matrix.
  ///
  /// @return The contents of the matrix.
  Eigen::MatrixX<ElementValue> value() {
    Eigen::MatrixX<ElementValue> result{rows(), cols()};

    for (int row = 0; row < rows(); ++row) {
      for (int col = 0; col < cols(); ++col) {
        result[row, col] = value(row, col);
      }
    }

    return result;
  }

  /// Converts the Matrix to an Eigen matrix.
  ///
  /// @return Eigen matrix.
  Eigen::MatrixX<Element> to_eigen() const {
    Eigen::MatrixX<Element> result{rows(), cols()};

    for (int row = 0; row < rows(); ++row) {
      for (int col = 0; col < cols(); ++col) {
        result[row, col] = (*this)[row, col];
      }
    }

    return result;
  }

  /// Transforms the matrix coefficient-wise with a unary operator.
  ///
  /// @tparam F Unary operator type.
  /// @param unary_op The unary operator to use for the transform operation.
  /// @return Result of the unary operator. Its element type is the operator's
  ///     return type.
  template <std::invocable<const Element&> F>
  Matrix<detail::transform_result_t<F, const Element&>, Rows, Cols>
  cwise_transform(F&& unary_op) const {
    Matrix<detail::transform_result_t<F, const Element&>, Rows, Cols> result{
        detail::empty, rows(), cols()};

    for (int index = 0; index < rows() * cols(); ++index) {
      result[index] = std::invoke(unary_op, m_storage[index]);
    }

    return result;
  }

  /// Returns the matrix exponential.
  ///
  /// @return The matrix exponential.
  Matrix exp() const {
    slp_assert(rows() == cols());

    auto [P, Q] = detail::exp_pade(Matrix<Element>{*this});

    // https://mpmath.org/doc/current/calculus/approximation.html#mpmath.pade
    // defines the Padé approximant as exp(A)Q ≈ P, so:
    //
    //   exp(A) ≈ P / Q
    //   exp(A) ≈ (Qᵀ \ Pᵀ)ᵀ
    return solve(Q.T(), P.T()).T();
  }

#ifndef DOXYGEN_SHOULD_SKIP_THIS

  class iterator {
   public:
    using iterator_category = std::bidirectional_iterator_tag;
    using value_type = Element;
    using difference_type = std::ptrdiff_t;
    using pointer = Element*;
    using reference = Element&;

    constexpr iterator() noexcept = default;

    explicit constexpr iterator(
        gch::small_vector<Element>::iterator it) noexcept
        : m_it{it} {}

    constexpr iterator& operator++() noexcept {
      ++m_it;
      return *this;
    }

    constexpr iterator operator++(int) noexcept {
      iterator retval = *this;
      ++(*this);
      return retval;
    }

    constexpr iterator& operator--() noexcept {
      --m_it;
      return *this;
    }

    constexpr iterator operator--(int) noexcept {
      iterator retval = *this;
      --(*this);
      return retval;
    }

    constexpr bool operator==(const iterator&) const noexcept = default;

    constexpr reference operator*() const noexcept { return *m_it; }

   private:
    gch::small_vector<Element>::iterator m_it;
  };

  class const_iterator {
   public:
    using iterator_category = std::bidirectional_iterator_tag;
    using value_type = Element;
    using difference_type = std::ptrdiff_t;
    using pointer = Element*;
    using const_reference = const Element&;

    constexpr const_iterator() noexcept = default;

    explicit constexpr const_iterator(
        gch::small_vector<Element>::const_iterator it) noexcept
        : m_it{it} {}

    constexpr const_iterator& operator++() noexcept {
      ++m_it;
      return *this;
    }

    constexpr const_iterator operator++(int) noexcept {
      const_iterator retval = *this;
      ++(*this);
      return retval;
    }

    constexpr const_iterator& operator--() noexcept {
      --m_it;
      return *this;
    }

    constexpr const_iterator operator--(int) noexcept {
      const_iterator retval = *this;
      --(*this);
      return retval;
    }

    constexpr bool operator==(const const_iterator&) const noexcept = default;

    constexpr const_reference operator*() const noexcept { return *m_it; }

   private:
    gch::small_vector<Element>::const_iterator m_it;
  };

  using reverse_iterator = std::reverse_iterator<iterator>;
  using const_reverse_iterator = std::reverse_iterator<const_iterator>;

#endif  // DOXYGEN_SHOULD_SKIP_THIS

  /// Returns begin iterator.
  ///
  /// @return Begin iterator.
  iterator begin() { return iterator{m_storage.begin()}; }

  /// Returns end iterator.
  ///
  /// @return End iterator.
  iterator end() { return iterator{m_storage.end()}; }

  /// Returns const begin iterator.
  ///
  /// @return Const begin iterator.
  const_iterator begin() const { return const_iterator{m_storage.begin()}; }

  /// Returns const end iterator.
  ///
  /// @return Const end iterator.
  const_iterator end() const { return const_iterator{m_storage.end()}; }

  /// Returns const begin iterator.
  ///
  /// @return Const begin iterator.
  const_iterator cbegin() const { return const_iterator{m_storage.cbegin()}; }

  /// Returns const end iterator.
  ///
  /// @return Const end iterator.
  const_iterator cend() const { return const_iterator{m_storage.cend()}; }

  /// Returns reverse begin iterator.
  ///
  /// @return Reverse begin iterator.
  reverse_iterator rbegin() { return reverse_iterator{end()}; }

  /// Returns reverse end iterator.
  ///
  /// @return Reverse end iterator.
  reverse_iterator rend() { return reverse_iterator{begin()}; }

  /// Returns const reverse begin iterator.
  ///
  /// @return Const reverse begin iterator.
  const_reverse_iterator rbegin() const {
    return const_reverse_iterator{end()};
  }

  /// Returns const reverse end iterator.
  ///
  /// @return Const reverse end iterator.
  const_reverse_iterator rend() const {
    return const_reverse_iterator{begin()};
  }

  /// Returns const reverse begin iterator.
  ///
  /// @return Const reverse begin iterator.
  const_reverse_iterator crbegin() const {
    return const_reverse_iterator{cend()};
  }

  /// Returns const reverse end iterator.
  ///
  /// @return Const reverse end iterator.
  const_reverse_iterator crend() const {
    return const_reverse_iterator{cbegin()};
  }

  /// Returns number of elements in matrix.
  ///
  /// @return Number of elements in matrix.
  size_t size() const { return m_storage.size(); }

  /// Returns an identity matrix.
  ///
  /// @param rows The number of matrix rows.
  /// @return An identity matrix.
  static Matrix identity(int rows) {
    Matrix result{detail::empty, rows, rows};

    for (int row = 0; row < rows; ++row) {
      for (int col = 0; col < rows; ++col) {
        result[row, col] = row == col ? Scalar(1) : Scalar(0);
      }
    }

    return result;
  }

  /// Returns a matrix filled with zeros.
  ///
  /// @param rows The number of matrix rows.
  /// @param cols The number of matrix columns.
  /// @return A matrix filled with zeros.
  static Matrix zero(int rows, int cols) {
    Matrix result{detail::empty, rows, cols};

    for (auto& elem : result) {
      elem = Scalar(0);
    }

    return result;
  }

  /// Returns a matrix filled with ones.
  ///
  /// @param rows The number of matrix rows.
  /// @param cols The number of matrix columns.
  /// @return A matrix filled with ones.
  static Matrix one(int rows, int cols) {
    Matrix result{detail::empty, rows, cols};

    for (auto& elem : result) {
      elem = Scalar(1);
    }

    return result;
  }

  /// Returns a matrix filled with a constant.
  ///
  /// @param rows The number of matrix rows.
  /// @param cols The number of matrix columns.
  /// @param constant The constant.
  /// @return A matrix filled with a constant.
  static Matrix constant(int rows, int cols, ElementValue constant) {
    Matrix result{detail::empty, rows, cols};

    for (auto& elem : result) {
      elem = constant;
    }

    return result;
  }

 private:
  gch::small_vector<Element> m_storage;
  int m_rows = Rows == 1 ? 1 : 0;
  int m_cols = Cols == 1 ? 1 : 0;
};

template <typename Derived>
  requires(!ComplexLike<typename Derived::Scalar>)
Matrix(const Eigen::MatrixBase<Derived>&)
    -> Matrix<Real<typename Derived::Scalar>>;

template <typename Derived>
  requires(!ComplexLike<typename Derived::Scalar>)
Matrix(const Eigen::DiagonalBase<Derived>&)
    -> Matrix<Real<typename Derived::Scalar>>;

template <typename Derived>
  requires ComplexLike<typename Derived::Scalar>
Matrix(const Eigen::MatrixBase<Derived>&)
    -> Matrix<Complex<detail::complex_matrix_scalar_t<Derived>>>;

template <typename Derived>
  requires ComplexLike<typename Derived::Scalar>
Matrix(const Eigen::DiagonalBase<Derived>&)
    -> Matrix<Complex<detail::complex_matrix_scalar_t<Derived>>>;

template <typename Scalar>
Matrix(const RealMatrix<Scalar>&, const RealMatrix<Scalar>&)
    -> Matrix<Complex<Scalar>>;

/// Matrix multiplication operator.
///
/// @tparam LHS Operator left-hand side type.
/// @tparam RHS Operator right-hand side type.
/// @tparam Scalar Scalar type.
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return Result of multiplication.
template <typename LHS, typename RHS,
          typename Scalar = detail::operand_scalar_t<LHS, RHS>>
  requires detail::RealMatrixProductOperands<LHS, RHS, Scalar>
Matrix<Real<Scalar>, detail::rows_v<LHS>, detail::cols_v<RHS>> operator*(
    const LHS& lhs, const RHS& rhs) {
  slp_assert(lhs.cols() == rhs.rows());

  Matrix<Real<Scalar>, detail::rows_v<LHS>, detail::cols_v<RHS>> result(
      detail::empty, lhs.rows(), rhs.cols());

  if constexpr (detail::EigenSparseMatrix<LHS>) {
    for (auto& elem : result) {
      elem = Real{Scalar(0)};
    }

    // Binds without a copy if lhs is already a column-major SparseMatrix
    const Eigen::SparseMatrix<Scalar>& A = lhs;
    for (int outer = 0; outer < A.outerSize(); ++outer) {
      for (typename Eigen::SparseMatrix<Scalar>::InnerIterator it{A, outer}; it;
           ++it) {
        int i = static_cast<int>(it.row());
        int k = static_cast<int>(it.col());
        for (int j = 0; j < rhs.cols(); ++j) {
          result[i, j] += it.value() * rhs[k, j];
        }
      }
    }
  } else if constexpr (detail::EigenSparseMatrix<RHS>) {
    for (auto& elem : result) {
      elem = Real{Scalar(0)};
    }

    // Binds without a copy if rhs is already a column-major SparseMatrix
    const Eigen::SparseMatrix<Scalar>& B = rhs;
    for (int outer = 0; outer < B.outerSize(); ++outer) {
      for (typename Eigen::SparseMatrix<Scalar>::InnerIterator it{B, outer}; it;
           ++it) {
        int k = static_cast<int>(it.row());
        int j = static_cast<int>(it.col());
        for (int i = 0; i < lhs.rows(); ++i) {
          result[i, j] += lhs[i, k] * it.value();
        }
      }
    }
  } else {
    for (int i = 0; i < lhs.rows(); ++i) {
      for (int j = 0; j < rhs.cols(); ++j) {
        Real sum{Scalar(0)};
        for (int k = 0; k < lhs.cols(); ++k) {
          sum += lhs[i, k] * rhs[k, j];
        }
        result[i, j] = sum;
      }
    }
  }

  return result;
}

/// Matrix multiplication operator.
///
/// @tparam LHS Operator left-hand side type.
/// @tparam RHS Operator right-hand side type.
/// @tparam Scalar Scalar type.
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return Result of multiplication.
template <typename LHS, typename RHS,
          typename Scalar = detail::complex_matrix_scalar_t<LHS>>
  requires detail::ComplexMatrixOperands<LHS, RHS, Scalar>
Matrix<Complex<Scalar>, detail::rows_v<LHS>, detail::cols_v<RHS>> operator*(
    const LHS& lhs, const RHS& rhs) {
  slp_assert(lhs.cols() == rhs.rows());

  Matrix<Complex<Scalar>, detail::rows_v<LHS>, detail::cols_v<RHS>> result{
      detail::empty, static_cast<int>(lhs.rows()),
      static_cast<int>(rhs.cols())};

  if constexpr (detail::EigenSparseMatrix<LHS>) {
    for (auto& elem : result) {
      elem = Complex{Scalar(0)};
    }

    // Binds without a copy if lhs is already a column-major SparseMatrix
    using Sparse = Eigen::SparseMatrix<typename LHS::Scalar>;
    const Sparse& A = lhs;
    for (int outer = 0; outer < A.outerSize(); ++outer) {
      for (typename Sparse::InnerIterator it{A, outer}; it; ++it) {
        int i = static_cast<int>(it.row());
        int k = static_cast<int>(it.col());
        for (int j = 0; j < rhs.cols(); ++j) {
          result[i, j] += it.value() * rhs[k, j];
        }
      }
    }
  } else if constexpr (detail::EigenSparseMatrix<RHS>) {
    for (auto& elem : result) {
      elem = Complex{Scalar(0)};
    }

    // Binds without a copy if rhs is already a column-major SparseMatrix
    using Sparse = Eigen::SparseMatrix<typename RHS::Scalar>;
    const Sparse& B = rhs;
    for (int outer = 0; outer < B.outerSize(); ++outer) {
      for (typename Sparse::InnerIterator it{B, outer}; it; ++it) {
        int k = static_cast<int>(it.row());
        int j = static_cast<int>(it.col());
        for (int i = 0; i < lhs.rows(); ++i) {
          result[i, j] += lhs[i, k] * it.value();
        }
      }
    }
  } else {
    for (int i = 0; i < lhs.rows(); ++i) {
      for (int j = 0; j < rhs.cols(); ++j) {
        Complex sum{Scalar(0)};
        for (int k = 0; k < lhs.cols(); ++k) {
          sum += lhs[i, k] * rhs[k, j];
        }
        result[i, j] = sum;
      }
    }
  }

  return result;
}

/// Matrix-scalar multiplication operator.
///
/// @tparam LHS Operator left-hand side type.
/// @tparam RHS Operator right-hand side type.
/// @tparam Scalar Scalar type.
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return Result of multiplication.
template <typename LHS, typename RHS,
          typename Scalar = detail::operand_scalar_t<LHS, RHS>>
  requires detail::RealMatrixScalarOperands<LHS, RHS, Scalar>
Matrix<Real<Scalar>, detail::rows_v<LHS>, detail::cols_v<LHS>> operator*(
    const LHS& lhs, const RHS& rhs) {
  Matrix<Real<Scalar>, detail::rows_v<LHS>, detail::cols_v<LHS>> result(
      detail::empty, lhs.rows(), lhs.cols());

  for (int row = 0; row < result.rows(); ++row) {
    for (int col = 0; col < result.cols(); ++col) {
      result[row, col] = lhs[row, col] * rhs;
    }
  }

  return result;
}

/// Scalar-matrix multiplication operator.
///
/// @tparam LHS Operator left-hand side type.
/// @tparam RHS Operator right-hand side type.
/// @tparam Scalar Scalar type.
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return Result of multiplication.
template <typename LHS, typename RHS,
          typename Scalar = detail::operand_scalar_t<RHS, LHS>>
  requires detail::RealMatrixScalarOperands<RHS, LHS, Scalar>
Matrix<Real<Scalar>, detail::rows_v<RHS>, detail::cols_v<RHS>> operator*(
    const LHS& lhs, const RHS& rhs) {
  Matrix<Real<Scalar>, detail::rows_v<RHS>, detail::cols_v<RHS>> result(
      detail::empty, rhs.rows(), rhs.cols());

  for (int row = 0; row < result.rows(); ++row) {
    for (int col = 0; col < result.cols(); ++col) {
      result[row, col] = rhs[row, col] * lhs;
    }
  }

  return result;
}

/// Matrix-scalar multiplication operator.
///
/// @tparam LHS Operator left-hand side type.
/// @tparam RHS Operator right-hand side type.
/// @tparam Scalar Scalar type.
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return Result of multiplication.
template <typename LHS, typename RHS,
          typename Scalar = detail::complex_matrix_scalar_t<LHS>>
  requires detail::ComplexMatrixScalarOperands<LHS, RHS, Scalar>
Matrix<Complex<Scalar>, detail::rows_v<LHS>, detail::cols_v<LHS>> operator*(
    const LHS& lhs, const RHS& rhs) {
  Matrix<Complex<Scalar>, detail::rows_v<LHS>, detail::cols_v<LHS>> result{
      detail::empty, static_cast<int>(lhs.rows()),
      static_cast<int>(lhs.cols())};

  for (int row = 0; row < result.rows(); ++row) {
    for (int col = 0; col < result.cols(); ++col) {
      result[row, col] = detail::entry(lhs, row, col) * rhs;
    }
  }

  return result;
}

/// Scalar-matrix multiplication operator.
///
/// @tparam LHS Operator left-hand side type.
/// @tparam RHS Operator right-hand side type.
/// @tparam Scalar Scalar type.
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return Result of multiplication.
template <typename LHS, typename RHS,
          typename Scalar = detail::complex_matrix_scalar_t<RHS>>
  requires detail::ComplexMatrixScalarOperands<RHS, LHS, Scalar>
Matrix<Complex<Scalar>, detail::rows_v<RHS>, detail::cols_v<RHS>> operator*(
    const LHS& lhs, const RHS& rhs) {
  return rhs * lhs;
}

/// Binary division operator.
///
/// @tparam LHS Operator left-hand side type.
/// @tparam RHS Operator right-hand side type.
/// @tparam Scalar Scalar type.
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return Result of division.
template <typename LHS, typename RHS,
          typename Scalar = detail::operand_scalar_t<LHS, RHS>>
  requires detail::RealMatrixScalarOperands<LHS, RHS, Scalar>
Matrix<Real<Scalar>, detail::rows_v<LHS>, detail::cols_v<LHS>> operator/(
    const LHS& lhs, const RHS& rhs) {
  Matrix<Real<Scalar>, detail::rows_v<LHS>, detail::cols_v<LHS>> result(
      detail::empty, lhs.rows(), lhs.cols());

  for (int row = 0; row < result.rows(); ++row) {
    for (int col = 0; col < result.cols(); ++col) {
      result[row, col] = lhs[row, col] / rhs;
    }
  }

  return result;
}

/// Binary division operator for a 1x1 matrix divisor.
///
/// @tparam LHS Operator left-hand side type.
/// @tparam RHS Operator right-hand side type.
/// @tparam Scalar Scalar type.
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return Result of division.
template <typename LHS, typename RHS,
          typename Scalar = detail::operand_scalar_t<LHS, RHS>>
  requires SleipnirMatrixLike<LHS, Scalar> && SleipnirMatrixLike<RHS, Scalar>
Matrix<Real<Scalar>, detail::rows_v<LHS>, detail::cols_v<LHS>> operator/(
    const LHS& lhs, const RHS& rhs) {
  return lhs / static_cast<Real<Scalar>>(rhs);
}

/// Binary division operator.
///
/// @tparam LHS Operator left-hand side type.
/// @tparam RHS Operator right-hand side type.
/// @tparam Scalar Scalar type.
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return Result of division.
template <typename LHS, typename RHS,
          typename Scalar = detail::complex_matrix_scalar_t<LHS>>
  requires detail::ComplexMatrixScalarOperands<LHS, RHS, Scalar>
Matrix<Complex<Scalar>, detail::rows_v<LHS>, detail::cols_v<LHS>> operator/(
    const LHS& lhs, const RHS& rhs) {
  Matrix<Complex<Scalar>, detail::rows_v<LHS>, detail::cols_v<LHS>> result{
      detail::empty, static_cast<int>(lhs.rows()),
      static_cast<int>(lhs.cols())};

  for (int row = 0; row < result.rows(); ++row) {
    for (int col = 0; col < result.cols(); ++col) {
      result[row, col] = detail::entry(lhs, row, col) / rhs;
    }
  }

  return result;
}

/// Binary division operator for a 1x1 matrix divisor.
///
/// @tparam LHS Operator left-hand side type.
/// @tparam RHS Operator right-hand side type.
/// @tparam Scalar Scalar type.
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return Result of division.
template <typename LHS, typename RHS,
          typename Scalar = detail::complex_matrix_scalar_t<LHS>>
  requires SleipnirType<LHS> && SleipnirType<RHS> &&
           detail::ComplexMatrixOperands<LHS, RHS, Scalar>
Matrix<Complex<Scalar>, detail::rows_v<LHS>, detail::cols_v<LHS>> operator/(
    const LHS& lhs, const RHS& rhs) {
  return lhs / static_cast<Complex<Scalar>>(rhs);
}

/// Unary plus operator.
///
/// @tparam Mat Operand type.
/// @param lhs Operand for unary plus.
/// @return A copy of the operand.
template <typename Mat>
  requires SleipnirType<Mat> && requires(const Mat& t) { t.rows(); }
Matrix<typename Mat::Element, detail::rows_v<Mat>, detail::cols_v<Mat>>
operator+(const Mat& lhs) {
  return lhs;
}

/// Unary minus operator.
///
/// @tparam Mat Operand type.
/// @param lhs Operand for unary minus.
/// @return Result of unary minus.
template <typename Mat>
  requires SleipnirType<Mat> && requires(const Mat& t) { t.rows(); }
Matrix<typename Mat::Element, detail::rows_v<Mat>, detail::cols_v<Mat>>
operator-(const Mat& lhs) {
  Matrix<typename Mat::Element, detail::rows_v<Mat>, detail::cols_v<Mat>>
      result{detail::empty, lhs.rows(), lhs.cols()};

  for (int row = 0; row < result.rows(); ++row) {
    for (int col = 0; col < result.cols(); ++col) {
      result[row, col] = -lhs[row, col];
    }
  }

  return result;
}

/// Binary addition operator.
///
/// @tparam LHS Operator left-hand side type.
/// @tparam RHS Operator right-hand side type.
/// @tparam Scalar Scalar type.
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return Result of addition.
template <typename LHS, typename RHS,
          typename Scalar = detail::operand_scalar_t<LHS, RHS>>
  requires detail::RealMatrixOperands<LHS, RHS, Scalar>
auto operator+(const LHS& lhs, const RHS& rhs) {
  slp_assert(lhs.rows() == rhs.rows() && lhs.cols() == rhs.cols());

  constexpr int ROWS =
      detail::rows_v<LHS> == 1 || detail::rows_v<RHS> == 1 ? 1 : Dynamic;
  constexpr int COLS =
      detail::cols_v<LHS> == 1 || detail::cols_v<RHS> == 1 ? 1 : Dynamic;
  Matrix<Real<Scalar>, ROWS, COLS> result(detail::empty, lhs.rows(),
                                          lhs.cols());

  for (int row = 0; row < result.rows(); ++row) {
    for (int col = 0; col < result.cols(); ++col) {
      result[row, col] = lhs[row, col] + rhs[row, col];
    }
  }

  return result;
}

/// Binary addition operator.
///
/// @tparam LHS Operator left-hand side type.
/// @tparam RHS Operator right-hand side type.
/// @tparam Scalar Scalar type.
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return Result of addition.
template <typename LHS, typename RHS,
          typename Scalar = detail::complex_matrix_scalar_t<LHS>>
  requires detail::ComplexMatrixOperands<LHS, RHS, Scalar>
auto operator+(const LHS& lhs, const RHS& rhs) {
  slp_assert(lhs.rows() == rhs.rows() && lhs.cols() == rhs.cols());

  constexpr int ROWS =
      detail::rows_v<LHS> == 1 || detail::rows_v<RHS> == 1 ? 1 : Dynamic;
  constexpr int COLS =
      detail::cols_v<LHS> == 1 || detail::cols_v<RHS> == 1 ? 1 : Dynamic;
  Matrix<Complex<Scalar>, ROWS, COLS> result{detail::empty,
                                             static_cast<int>(lhs.rows()),
                                             static_cast<int>(lhs.cols())};

  for (int row = 0; row < result.rows(); ++row) {
    for (int col = 0; col < result.cols(); ++col) {
      result[row, col] =
          detail::entry(lhs, row, col) + detail::entry(rhs, row, col);
    }
  }

  return result;
}

/// Binary subtraction operator.
///
/// @tparam LHS Operator left-hand side type.
/// @tparam RHS Operator right-hand side type.
/// @tparam Scalar Scalar type.
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return Result of subtraction.
template <typename LHS, typename RHS,
          typename Scalar = detail::operand_scalar_t<LHS, RHS>>
  requires detail::RealMatrixOperands<LHS, RHS, Scalar>
auto operator-(const LHS& lhs, const RHS& rhs) {
  slp_assert(lhs.rows() == rhs.rows() && lhs.cols() == rhs.cols());

  constexpr int ROWS =
      detail::rows_v<LHS> == 1 || detail::rows_v<RHS> == 1 ? 1 : Dynamic;
  constexpr int COLS =
      detail::cols_v<LHS> == 1 || detail::cols_v<RHS> == 1 ? 1 : Dynamic;
  Matrix<Real<Scalar>, ROWS, COLS> result(detail::empty, lhs.rows(),
                                          lhs.cols());

  for (int row = 0; row < result.rows(); ++row) {
    for (int col = 0; col < result.cols(); ++col) {
      result[row, col] = lhs[row, col] - rhs[row, col];
    }
  }

  return result;
}

/// Binary subtraction operator.
///
/// @tparam LHS Operator left-hand side type.
/// @tparam RHS Operator right-hand side type.
/// @tparam Scalar Scalar type.
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return Result of subtraction.
template <typename LHS, typename RHS,
          typename Scalar = detail::complex_matrix_scalar_t<LHS>>
  requires detail::ComplexMatrixOperands<LHS, RHS, Scalar>
auto operator-(const LHS& lhs, const RHS& rhs) {
  slp_assert(lhs.rows() == rhs.rows() && lhs.cols() == rhs.cols());

  constexpr int ROWS =
      detail::rows_v<LHS> == 1 || detail::rows_v<RHS> == 1 ? 1 : Dynamic;
  constexpr int COLS =
      detail::cols_v<LHS> == 1 || detail::cols_v<RHS> == 1 ? 1 : Dynamic;
  Matrix<Complex<Scalar>, ROWS, COLS> result{detail::empty,
                                             static_cast<int>(lhs.rows()),
                                             static_cast<int>(lhs.cols())};

  for (int row = 0; row < result.rows(); ++row) {
    for (int col = 0; col < result.cols(); ++col) {
      result[row, col] =
          detail::entry(lhs, row, col) - detail::entry(rhs, row, col);
    }
  }

  return result;
}

/// Equality operator that returns equality constraints on the real and
/// imaginary parts of each entry of two matrices.
///
/// @tparam LHS Left-hand side type.
/// @tparam RHS Right-hand side type.
/// @tparam Scalar Scalar type.
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
template <typename LHS, typename RHS,
          typename Scalar = detail::complex_matrix_scalar_t<LHS>>
  requires detail::ComplexMatrixOperands<LHS, RHS, Scalar>
EqualityConstraints<Scalar> operator==(const LHS& lhs, const RHS& rhs) {
  slp_assert(lhs.rows() == rhs.rows() && lhs.cols() == rhs.cols());

  ComplexMatrix<Scalar> l{lhs};
  ComplexMatrix<Scalar> r{rhs};
  return EqualityConstraints<Scalar>{l.real() == r.real(),
                                     l.imag() == r.imag()};
}

/// Equality operator that returns equality constraints on the real and
/// imaginary parts of each entry of a matrix and a scalar.
///
/// @tparam LHS Left-hand side type.
/// @tparam RHS Right-hand side type.
/// @tparam Scalar Scalar type.
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
template <typename LHS, typename RHS,
          typename Scalar = detail::complex_matrix_scalar_t<LHS>>
  requires detail::ComplexMatrixScalarOperands<LHS, RHS, Scalar>
EqualityConstraints<Scalar> operator==(const LHS& lhs, const RHS& rhs) {
  ComplexMatrix<Scalar> l{lhs};
  Complex<Scalar> r{rhs};
  return EqualityConstraints<Scalar>{l.real() == r.real(),
                                     l.imag() == r.imag()};
}

/// Equality operator that returns equality constraints on the real and
/// imaginary parts of each entry of a scalar and a matrix.
///
/// @tparam LHS Left-hand side type.
/// @tparam RHS Right-hand side type.
/// @tparam Scalar Scalar type.
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
template <typename LHS, typename RHS,
          typename Scalar = detail::complex_matrix_scalar_t<RHS>>
  requires detail::ComplexMatrixScalarOperands<RHS, LHS, Scalar>
EqualityConstraints<Scalar> operator==(const LHS& lhs, const RHS& rhs) {
  return rhs == lhs;
}

/// Transforms two matrix operands coefficient-wise with a binary operator.
///
/// At least one operand is a matrix of autodiff expressions.
///
/// @tparam LHS Left-hand side operand type.
/// @tparam RHS Right-hand side operand type.
/// @tparam F Binary operator type.
/// @param lhs The left-hand side of the binary operator.
/// @param rhs The right-hand side of the binary operator.
/// @param binary_op The binary operator to use for the transform operation.
/// @return Result of the binary operator. Its element type is the operator's
///     return type.
template <typename LHS, typename RHS, typename F>
  requires(SleipnirType<LHS> || SleipnirType<RHS>) &&
          std::invocable<F&, detail::entry_t<LHS>, detail::entry_t<RHS>>
auto cwise_transform(const LHS& lhs, const RHS& rhs, F&& binary_op) {
  slp_assert(lhs.rows() == rhs.rows() && lhs.cols() == rhs.cols());

  constexpr int ROWS =
      detail::rows_v<LHS> == 1 || detail::rows_v<RHS> == 1 ? 1 : Dynamic;
  constexpr int COLS =
      detail::cols_v<LHS> == 1 || detail::cols_v<RHS> == 1 ? 1 : Dynamic;
  Matrix<
      detail::transform_result_t<F, detail::entry_t<LHS>, detail::entry_t<RHS>>,
      ROWS, COLS>
      result{detail::empty, static_cast<int>(lhs.rows()),
             static_cast<int>(lhs.cols())};

  for (int row = 0; row < result.rows(); ++row) {
    for (int col = 0; col < result.cols(); ++col) {
      result[row, col] = std::invoke(binary_op, detail::entry(lhs, row, col),
                                     detail::entry(rhs, row, col));
    }
  }

  return result;
}

namespace detail {

/// Assembles a matrix from a nested list of blocks.
///
/// @tparam Matrix Matrix type.
/// @tparam List Nested list type.
/// @param list The nested list of blocks.
/// @return The assembled matrix.
template <typename Matrix, typename List>
Matrix assemble_blocks(const List& list) {
  // Get row and column counts for destination matrix
  int rows = 0;
  int cols = -1;
  for (const auto& row : list) {
    if (row.size() > 0) {
      rows += row.begin()->rows();
    }

    // Get number of columns in this row
    int latest_cols = 0;
    for (const auto& elem : row) {
      // Assert the first and latest row have the same height
      slp_assert(row.begin()->rows() == elem.rows());

      latest_cols += elem.cols();
    }

    // If this is the first row, record the column count. Otherwise, assert the
    // first and latest column counts are the same.
    if (cols == -1) {
      cols = latest_cols;
    } else {
      slp_assert(cols == latest_cols);
    }
  }

  Matrix result{detail::empty, rows, cols};

  int row_offset = 0;
  for (const auto& row : list) {
    int col_offset = 0;
    for (const auto& elem : row) {
      result.block(row_offset, col_offset, elem.rows(), elem.cols()) = elem;
      col_offset += elem.cols();
    }
    if (row.size() > 0) {
      row_offset += row.begin()->rows();
    }
  }

  return result;
}

}  // namespace detail

/// Assembles a RealMatrix from a nested list of blocks.
///
/// Each row's blocks must have the same height, and the assembled block rows
/// must have the same width. For example, for the block matrix [[A, B], [C]] to
/// be constructible, the number of rows in A and B must match, and the number
/// of columns in [A, B] and [C] must match.
///
/// @tparam Scalar Scalar type.
/// @param list The nested list of blocks.
template <typename Scalar>
RealMatrix<Scalar> block(
    std::initializer_list<std::initializer_list<RealMatrix<Scalar>>> list) {
  return detail::assemble_blocks<RealMatrix<Scalar>>(list);
}

/// Assembles a RealMatrix from a nested list of blocks.
///
/// Each row's blocks must have the same height, and the assembled block rows
/// must have the same width. For example, for the block matrix [[A, B], [C]] to
/// be constructible, the number of rows in A and B must match, and the number
/// of columns in [A, B] and [C] must match.
///
/// This overload is for Python bindings only.
///
/// @tparam Scalar Scalar type.
/// @param list The nested list of blocks.
template <typename Scalar>
RealMatrix<Scalar> block(
    const std::vector<std::vector<RealMatrix<Scalar>>>& list) {
  return detail::assemble_blocks<RealMatrix<Scalar>>(list);
}

/// Assembles a ComplexMatrix from a nested list of blocks.
///
/// Each row's blocks must have the same height, and the assembled block rows
/// must have the same width. For example, for the block matrix [[A, B], [C]] to
/// be constructible, the number of rows in A and B must match, and the number
/// of columns in [A, B] and [C] must match.
///
/// @tparam Scalar Scalar type.
/// @param list The nested list of blocks.
template <std::floating_point Scalar>
ComplexMatrix<Scalar> block(
    std::initializer_list<std::initializer_list<ComplexMatrix<Scalar>>> list) {
  return detail::assemble_blocks<ComplexMatrix<Scalar>>(list);
}

/// Assembles a ComplexMatrix from a nested list of blocks.
///
/// Each row's blocks must have the same height, and the assembled block rows
/// must have the same width. For example, for the block matrix [[A, B], [C]] to
/// be constructible, the number of rows in A and B must match, and the number
/// of columns in [A, B] and [C] must match.
///
/// This overload is for Python bindings only.
///
/// @tparam Scalar Scalar type.
/// @param list The nested list of blocks.
template <std::floating_point Scalar>
ComplexMatrix<Scalar> block(
    const std::vector<std::vector<ComplexMatrix<Scalar>>>& list) {
  return detail::assemble_blocks<ComplexMatrix<Scalar>>(list);
}

namespace detail {

/// Solves the matrix equation AX = B for X with a closed-form inverse of A.
///
/// A must be square with 1 to 4 rows.
///
/// @tparam MatA Type of A.
/// @tparam MatB Type of B.
/// @param A The left-hand side.
/// @param B The right-hand side.
/// @return The solution X.
template <typename MatA, typename MatB>
MatB solve_closed_form(const MatA& A, const MatB& B) {
  if (A.rows() == 1 && A.cols() == 1) {
    return B / A[0, 0];
  } else if (A.rows() == 2 && A.cols() == 2) {
    //
    // [a  b]⁻¹  ___1___ [ d  −b]
    // [c  d]  = ad − bc [−c   a]

    const auto& a = A[0, 0];
    const auto& b = A[0, 1];
    const auto& c = A[1, 0];
    const auto& d = A[1, 1];

    MatA adj_A{{d, -b}, {-c, a}};
    auto det_A = a * d - b * c;
    return adj_A / det_A * B;
  } else if (A.rows() == 3 && A.cols() == 3) {
    //
    // [a  b  c]⁻¹
    // [d  e  f]
    // [g  h  i]
    //                        1                   [ei − fh  ch − bi  bf − ce]
    //     = ------------------------------------ [fg − di  ai − cg  cd − af]
    //       a(ei − fh) + b(fg − di) + c(dh − eg) [dh − eg  bg − ah  ae − bd]
    //
    // https://www.wolframalpha.com/input?i=inverse+%7B%7Ba%2C+b%2C+c%7D%2C+%7Bd%2C+e%2C+f%7D%2C+%7Bg%2C+h%2C+i%7D%7D

    const auto& a = A[0, 0];
    const auto& b = A[0, 1];
    const auto& c = A[0, 2];
    const auto& d = A[1, 0];
    const auto& e = A[1, 1];
    const auto& f = A[1, 2];
    const auto& g = A[2, 0];
    const auto& h = A[2, 1];
    const auto& i = A[2, 2];

    auto ae = a * e;
    auto af = a * f;
    auto ah = a * h;
    auto ai = a * i;
    auto bd = b * d;
    auto bf = b * f;
    auto bg = b * g;
    auto bi = b * i;
    auto cd = c * d;
    auto ce = c * e;
    auto cg = c * g;
    auto ch = c * h;
    auto dh = d * h;
    auto di = d * i;
    auto eg = e * g;
    auto ei = e * i;
    auto fg = f * g;
    auto fh = f * h;

    auto adj_A00 = ei - fh;
    auto adj_A10 = fg - di;
    auto adj_A20 = dh - eg;

    MatA adj_A{{adj_A00, ch - bi, bf - ce},
               {adj_A10, ai - cg, cd - af},
               {adj_A20, bg - ah, ae - bd}};
    auto det_A = a * adj_A00 + b * adj_A10 + c * adj_A20;
    return adj_A / det_A * B;
  } else {
    slp_assert(A.rows() == 4 && A.cols() == 4);

    //
    // [a  b  c  d]⁻¹
    // [e  f  g  h]
    // [i  j  k  l]
    // [m  n  o  p]
    //
    // https://www.wolframalpha.com/input?i=inverse+%7B%7Ba%2C+b%2C+c%2C+d%7D%2C+%7Be%2C+f%2C+g%2C+h%7D%2C+%7Bi%2C+j%2C+k%2C+l%7D%2C+%7Bm%2C+n%2C+o%2C+p%7D%7D

    const auto& a = A[0, 0];
    const auto& b = A[0, 1];
    const auto& c = A[0, 2];
    const auto& d = A[0, 3];
    const auto& e = A[1, 0];
    const auto& f = A[1, 1];
    const auto& g = A[1, 2];
    const auto& h = A[1, 3];
    const auto& i = A[2, 0];
    const auto& j = A[2, 1];
    const auto& k = A[2, 2];
    const auto& l = A[2, 3];
    const auto& m = A[3, 0];
    const auto& n = A[3, 1];
    const auto& o = A[3, 2];
    const auto& p = A[3, 3];

    auto afk = a * f * k;
    auto afl = a * f * l;
    auto afo = a * f * o;
    auto afp = a * f * p;
    auto agj = a * g * j;
    auto agl = a * g * l;
    auto agn = a * g * n;
    auto agp = a * g * p;
    auto ahj = a * h * j;
    auto ahk = a * h * k;
    auto ahn = a * h * n;
    auto aho = a * h * o;
    auto ajo = a * j * o;
    auto ajp = a * j * p;
    auto akn = a * k * n;
    auto akp = a * k * p;
    auto aln = a * l * n;
    auto alo = a * l * o;
    auto bek = b * e * k;
    auto bel = b * e * l;
    auto beo = b * e * o;
    auto bep = b * e * p;
    auto bgi = b * g * i;
    auto bgl = b * g * l;
    auto bgm = b * g * m;
    auto bgp = b * g * p;
    auto bhi = b * h * i;
    auto bhk = b * h * k;
    auto bhm = b * h * m;
    auto bho = b * h * o;
    auto bio = b * i * o;
    auto bip = b * i * p;
    auto bjp = b * j * p;
    auto bkm = b * k * m;
    auto bkp = b * k * p;
    auto blm = b * l * m;
    auto blo = b * l * o;
    auto cej = c * e * j;
    auto cel = c * e * l;
    auto cen = c * e * n;
    auto cep = c * e * p;
    auto cfi = c * f * i;
    auto cfl = c * f * l;
    auto cfm = c * f * m;
    auto cfp = c * f * p;
    auto chi = c * h * i;
    auto chj = c * h * j;
    auto chm = c * h * m;
    auto chn = c * h * n;
    auto cin = c * i * n;
    auto cip = c * i * p;
    auto cjm = c * j * m;
    auto cjp = c * j * p;
    auto clm = c * l * m;
    auto cln = c * l * n;
    auto dej = d * e * j;
    auto dek = d * e * k;
    auto den = d * e * n;
    auto deo = d * e * o;
    auto dfi = d * f * i;
    auto dfk = d * f * k;
    auto dfm = d * f * m;
    auto dfo = d * f * o;
    auto dgi = d * g * i;
    auto dgj = d * g * j;
    auto dgm = d * g * m;
    auto dgn = d * g * n;
    auto din = d * i * n;
    auto dio = d * i * o;
    auto djm = d * j * m;
    auto djo = d * j * o;
    auto dkm = d * k * m;
    auto dkn = d * k * n;
    auto ejo = e * j * o;
    auto ejp = e * j * p;
    auto ekn = e * k * n;
    auto ekp = e * k * p;
    auto eln = e * l * n;
    auto elo = e * l * o;
    auto fio = f * i * o;
    auto fip = f * i * p;
    auto fkm = f * k * m;
    auto fkp = f * k * p;
    auto flm = f * l * m;
    auto flo = f * l * o;
    auto gin = g * i * n;
    auto gip = g * i * p;
    auto gjm = g * j * m;
    auto gjp = g * j * p;
    auto glm = g * l * m;
    auto gln = g * l * n;
    auto hin = h * i * n;
    auto hio = h * i * o;
    auto hjm = h * j * m;
    auto hjo = h * j * o;
    auto hkm = h * k * m;
    auto hkn = h * k * n;

    auto adj_A00 = fkp - flo - gjp + gln + hjo - hkn;
    auto adj_A01 = -bkp + blo + cjp - cln - djo + dkn;
    auto adj_A02 = bgp - bho - cfp + chn + dfo - dgn;
    auto adj_A03 = -bgl + bhk + cfl - chj - dfk + dgj;
    auto adj_A10 = -ekp + elo + gip - glm - hio + hkm;
    auto adj_A11 = akp - alo - cip + clm + dio - dkm;
    auto adj_A12 = -agp + aho + cep - chm - deo + dgm;
    auto adj_A13 = agl - ahk - cel + chi + dek - dgi;
    auto adj_A20 = ejp - eln - fip + flm + hin - hjm;
    auto adj_A21 = -ajp + aln + bip - blm - din + djm;
    auto adj_A22 = afp - ahn - bep + bhm + den - dfm;
    auto adj_A23 = -afl + ahj + bel - bhi - dej + dfi;
    auto adj_A30 = -ejo + ekn + fio - fkm - gin + gjm;
    // NOLINTNEXTLINE(build/include_what_you_use)
    auto adj_A31 = ajo - akn - bio + bkm + cin - cjm;
    auto adj_A32 = -afo + agn + beo - bgm - cen + cfm;
    auto adj_A33 = afk - agj - bek + bgi + cej - cfi;

    MatA adj_A{{adj_A00, adj_A01, adj_A02, adj_A03},
               {adj_A10, adj_A11, adj_A12, adj_A13},
               {adj_A20, adj_A21, adj_A22, adj_A23},
               {adj_A30, adj_A31, adj_A32, adj_A33}};
    auto det_A = a * adj_A00 + b * adj_A10 + c * adj_A20 + d * adj_A30;
    return adj_A / det_A * B;
  }
}

/// Solves the matrix equation AX = B for X.
///
/// @tparam Element Element type.
/// @tparam RHS Type of B.
/// @param A The left-hand side.
/// @param B The right-hand side.
/// @return The solution X.
template <typename Element, typename RHS>
Matrix<Element, Dynamic, cols_v<RHS>> solve(const Matrix<Element>& A,
                                            const RHS& B) {
  using Result = Matrix<Element, Dynamic, cols_v<RHS>>;

  // m x n * n x p = m x p
  slp_assert(A.rows() == B.rows());

  const Result b{B};
  if (A.rows() == A.cols() && A.rows() >= 1 && A.rows() <= 4) {
    return solve_closed_form(A, b);
  } else if (A.rows() == A.cols()) {
    return Result{A.to_eigen().lu().solve(b.to_eigen())};
  } else {
    return Result{A.to_eigen().householderQr().solve(b.to_eigen())};
  }
}

}  // namespace detail

/// Solves the matrix equation AX = B for X.
///
/// @tparam Scalar Scalar type.
/// @tparam RHS Type of B.
/// @param A The left-hand side.
/// @param B The right-hand side.
/// @return The solution X.
template <typename Scalar, typename RHS>
  requires detail::RealMatrixOperand<RHS, Scalar>
Matrix<Real<Scalar>, Dynamic, detail::cols_v<RHS>> solve(
    const RealMatrix<Scalar>& A, const RHS& B) {
  return detail::solve(A, B);
}

/// Solves the matrix equation AX = B for X.
///
/// @tparam Scalar Scalar type.
/// @tparam RHS Type of B.
/// @param A The left-hand side.
/// @param B The right-hand side.
/// @return The solution X.
template <std::floating_point Scalar, typename RHS>
  requires detail::ComplexMatrixOperand<RHS, Scalar>
Matrix<Complex<Scalar>, Dynamic, detail::cols_v<RHS>> solve(
    const ComplexMatrix<Scalar>& A, const RHS& B) {
  return detail::solve(A, B);
}

namespace detail {

/// Returns the variable's gradient tree.
///
/// This function lazily allocates variables, so elements of the returned
/// RealMatrix will be empty if the corresponding element of wrt had no
/// adjoint. Ensure Real::expr isn't nullptr before calling member
/// functions.
///
/// @tparam Scalar Scalar type.
/// @param top_list Topologically sorted graph from parent to child.
/// @param wrt Variables with respect to which to compute the gradient.
/// @return The variable's gradient tree.
template <typename Scalar>
RealVector<Scalar> gradient_tree(const ExpressionGraph<Scalar>& top_list,
                                 const RealVector<Scalar>& wrt) {
  slp_assert(wrt.cols() == 1);

  // Read docs/algorithms.md#Reverse_accumulation_automatic_differentiation
  // for background on reverse accumulation automatic differentiation.

  if (top_list.empty()) {
    return RealVector<Scalar>{detail::empty, wrt.rows(), 1};
  }

  // Set root node's adjoint to 1 since df/df is 1
  top_list[0]->adj_expr = constant_ptr(Scalar(1));

  // df/dx = (df/dy)(dy/dx). The adjoint of x is equal to the adjoint of y
  // multiplied by dy/dx. If there are multiple "paths" from the root node to
  // variable; the variable's adjoint is the sum of each path's adjoint
  // contribution.
  for (auto& node : top_list) {
    // Leaf nodes have no children to propagate adjoints to, and a null (zero)
    // adjoint has nothing to contribute
    if (!node->is_leaf && node->adj_expr != nullptr) {
      node->accumulate_adjoints_expr();
    }
  }

  // Move gradient tree to return value
  RealVector<Scalar> grad{detail::empty, wrt.rows(), 1};
  for (int row = 0; row < grad.rows(); ++row) {
    grad[row] = Real{std::move(wrt[row].expr->adj_expr)};
  }

  // Unlink adjoints to avoid circular references between them and their
  // parent expressions. This ensures all expressions are returned to the free
  // list.
  for (auto& node : top_list) {
    node->adj_expr = nullptr;
  }

  return grad;
}

}  // namespace detail

// @cond Suppress Doxygen
extern template class EXPORT_TEMPLATE_DECLARE(SLEIPNIR_DLLEXPORT)
Matrix<Real<double>>;
extern template class EXPORT_TEMPLATE_DECLARE(SLEIPNIR_DLLEXPORT)
Matrix<Real<double>, Dynamic, 1>;
extern template class EXPORT_TEMPLATE_DECLARE(SLEIPNIR_DLLEXPORT)
Matrix<Real<double>, 1, Dynamic>;
extern template class EXPORT_TEMPLATE_DECLARE(SLEIPNIR_DLLEXPORT)
Matrix<Real<double>, 1, 1>;

extern template SLEIPNIR_DLLEXPORT RealMatrix<double> solve(
    const RealMatrix<double>& A, const RealMatrix<double>& B);
extern template SLEIPNIR_DLLEXPORT RealVector<double> solve(
    const RealMatrix<double>& A, const RealVector<double>& B);

extern template class EXPORT_TEMPLATE_DECLARE(SLEIPNIR_DLLEXPORT)
Matrix<Complex<double>>;
extern template class EXPORT_TEMPLATE_DECLARE(SLEIPNIR_DLLEXPORT)
Matrix<Complex<double>, Dynamic, 1>;
extern template class EXPORT_TEMPLATE_DECLARE(SLEIPNIR_DLLEXPORT)
Matrix<Complex<double>, 1, Dynamic>;
extern template class EXPORT_TEMPLATE_DECLARE(SLEIPNIR_DLLEXPORT)
Matrix<Complex<double>, 1, 1>;

extern template SLEIPNIR_DLLEXPORT ComplexMatrix<double> solve(
    const ComplexMatrix<double>& A, const ComplexMatrix<double>& B);
extern template SLEIPNIR_DLLEXPORT ComplexVector<double> solve(
    const ComplexMatrix<double>& A, const ComplexVector<double>& B);
// @endcond

}  // namespace slp
