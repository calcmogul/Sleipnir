// Copyright (c) Sleipnir contributors

#pragma once

#include <concepts>
#include <cstddef>
#include <functional>
#include <iterator>
#include <type_traits>
#include <utility>

#include <Eigen/Core>

#include "sleipnir/autodiff/matrix_fwd.hpp"
#include "sleipnir/autodiff/sleipnir_base.hpp"
#include "sleipnir/autodiff/slice.hpp"
#include "sleipnir/util/assert.hpp"
#include "sleipnir/util/concepts.hpp"
#include "sleipnir/util/empty.hpp"

namespace slp {

namespace detail {

/// The matrix element type cwise_transform() produces.
///
/// @tparam F Operator type.
/// @tparam Args Operator argument types.
template <typename F, typename... Args>
using transform_result_t =
    std::remove_cvref_t<std::invoke_result_t<F&, Args...>>;

/// Returns entry (row, col) of a matrix operand.
///
/// @tparam T Matrix operand type.
/// @param m The matrix operand.
/// @param row The entry's row.
/// @param col The entry's column.
/// @return The entry.
template <typename T>
decltype(auto) entry(const T& m, int row, int col) {
  if constexpr (EigenSparseMatrix<T>) {
    return m.coeff(row, col);
  } else {
    return m[row, col];
  }
}

/// The type of a matrix operand's entries as entry() returns them.
///
/// @tparam T Matrix operand type.
template <typename T>
using entry_t = decltype(entry(std::declval<const T&>(), 0, 0));

}  // namespace detail

/// A submatrix of autodiff expressions with reference semantics.
///
/// @tparam Mat The type of the matrix whose storage this class points to.
/// @tparam Rows Number of rows at compile time: 1 or Dynamic.
/// @tparam Cols Number of columns at compile time: 1 or Dynamic.
template <typename Mat, int Rows = Dynamic, int Cols = Dynamic>
  requires(Rows == 1 || Rows == Dynamic) && (Cols == 1 || Cols == Dynamic)
class Submatrix : public SleipnirBase {
 public:
  /// Element type alias.
  using Element = typename Mat::Element;

  /// Scalar type alias.
  using Scalar = typename Mat::Scalar;

  /// Type of an element's value.
  using ElementValue = typename Mat::ElementValue;

  /// Copy constructor.
  Submatrix(const Submatrix&) = default;

  /// Assigns a Submatrix to the block.
  ///
  /// @param values Submatrix of values.
  /// @pre values has the same dimensions as the submatrix.
  /// @return This submatrix.
  Submatrix& operator=(const Submatrix& values) {
    if (this == &values) {
      return *this;
    }

    if (m_mat == nullptr) {
      m_mat = values.m_mat;
      m_row_slice = values.m_row_slice;
      m_row_slice_length = values.m_row_slice_length;
      m_col_slice = values.m_col_slice;
      m_col_slice_length = values.m_col_slice_length;
    } else {
      slp_assert(rows() == values.rows() && cols() == values.cols());

      for (int row = 0; row < rows(); ++row) {
        for (int col = 0; col < cols(); ++col) {
          (*this)[row, col] = values[row, col];
        }
      }
    }

    return *this;
  }

  /// Move constructor.
  Submatrix(Submatrix&&) = default;

  /// Assigns a Submatrix to the block.
  ///
  /// @param values Submatrix of values.
  /// @pre values has the same dimensions as the submatrix.
  /// @return This submatrix.
  Submatrix& operator=(Submatrix&& values) {
    if (this == &values) {
      return *this;
    }

    if (m_mat == nullptr) {
      m_mat = values.m_mat;
      m_row_slice = values.m_row_slice;
      m_row_slice_length = values.m_row_slice_length;
      m_col_slice = values.m_col_slice;
      m_col_slice_length = values.m_col_slice_length;
    } else {
      slp_assert(rows() == values.rows() && cols() == values.cols());

      for (int row = 0; row < rows(); ++row) {
        for (int col = 0; col < cols(); ++col) {
          (*this)[row, col] = values[row, col];
        }
      }
    }

    return *this;
  }

  /// Constructs a Submatrix pointing to all of the given matrix.
  ///
  /// @param mat The matrix to which to point.
  // NOLINTNEXTLINE(google-explicit-constructor)
  Submatrix(Mat& mat) : Submatrix{mat, 0, 0, mat.rows(), mat.cols()} {}

  /// Constructs a Submatrix pointing to a subset of the given matrix.
  ///
  /// @param mat The matrix to which to point.
  /// @param row_offset The block's row offset.
  /// @param col_offset The block's column offset.
  /// @param block_rows The number of rows in the block.
  /// @param block_cols The number of columns in the block.
  Submatrix(Mat& mat, int row_offset, int col_offset, int block_rows,
            int block_cols)
      : m_mat{&mat},
        m_row_slice{row_offset, row_offset + block_rows, 1},
        m_row_slice_length{m_row_slice.adjust(mat.rows())},
        m_col_slice{col_offset, col_offset + block_cols, 1},
        m_col_slice_length{m_col_slice.adjust(mat.cols())} {}

  /// Constructs a Submatrix pointing to a subset of the given matrix.
  ///
  /// Note that the slices are taken as is rather than adjusted.
  ///
  /// @param mat The matrix to which to point.
  /// @param row_slice The block's row slice.
  /// @param row_slice_length The block's row length.
  /// @param col_slice The block's column slice.
  /// @param col_slice_length The block's column length.
  Submatrix(Mat& mat, Slice row_slice, int row_slice_length, Slice col_slice,
            int col_slice_length)
      : m_mat{&mat},
        m_row_slice{std::move(row_slice)},
        m_row_slice_length{row_slice_length},
        m_col_slice{std::move(col_slice)},
        m_col_slice_length{col_slice_length} {}

  /// Assigns a scalar to the block.
  ///
  /// @param value Value to assign.
  /// @pre The submatrix is 1x1.
  /// @return This submatrix.
  Submatrix& operator=(const detail::ElementOperand<Element> auto& value) {
    slp_assert(rows() == 1 && cols() == 1);

    (*this)[0, 0] = value;

    return *this;
  }

  /// Assigns a scalar to the block.
  ///
  /// @param value Value to assign.
  /// @pre The submatrix is 1x1.
  void set_value(ElementValue value) {
    slp_assert(rows() == 1 && cols() == 1);

    (*this)[0, 0].set_value(value);
  }

  /// Assigns an Eigen matrix to the block.
  ///
  /// @tparam Derived Eigen matrix type.
  /// @param values Eigen matrix of values to assign.
  /// @pre values has the same dimensions as the submatrix.
  /// @return This submatrix.
  template <typename Derived>
    requires std::constructible_from<std::remove_cv_t<Mat>, const Derived&>
  Submatrix& operator=(const Eigen::MatrixBase<Derived>& values) {
    slp_assert(rows() == values.rows() && cols() == values.cols());

    for (int row = 0; row < rows(); ++row) {
      for (int col = 0; col < cols(); ++col) {
        (*this)[row, col] = values[row, col];
      }
    }

    return *this;
  }

  /// Sets the block's internal values.
  ///
  /// @tparam Derived Eigen matrix type.
  /// @param values Eigen matrix of values.
  /// @pre values has the same dimensions as the submatrix.
  template <typename Derived>
    requires std::same_as<typename Derived::Scalar, Scalar> ||
             std::same_as<typename Derived::Scalar, ElementValue>
  void set_value(const Eigen::MatrixBase<Derived>& values) {
    slp_assert(rows() == values.rows() && cols() == values.cols());

    for (int row = 0; row < rows(); ++row) {
      for (int col = 0; col < cols(); ++col) {
        (*this)[row, col].set_value(ElementValue(values[row, col]));
      }
    }
  }

  /// Assigns a matrix to the block.
  ///
  /// @param values Matrix of values.
  /// @pre values has the same dimensions as the submatrix.
  /// @return This submatrix.
  Submatrix& operator=(const Mat& values) {
    slp_assert(rows() == values.rows() && cols() == values.cols());

    for (int row = 0; row < rows(); ++row) {
      for (int col = 0; col < cols(); ++col) {
        (*this)[row, col] = values[row, col];
      }
    }
    return *this;
  }

  /// Assigns a matrix to the block.
  ///
  /// @param values Matrix of values.
  /// @pre values has the same dimensions as the submatrix.
  /// @return This submatrix.
  Submatrix& operator=(Mat&& values) {
    slp_assert(rows() == values.rows() && cols() == values.cols());

    for (int row = 0; row < rows(); ++row) {
      for (int col = 0; col < cols(); ++col) {
        (*this)[row, col] = std::move(values[row, col]);
      }
    }
    return *this;
  }

  /// Returns the element at the given row and column.
  ///
  /// @param row The row.
  /// @param col The column.
  /// @pre 0 ≤ row < rows().
  /// @pre 0 ≤ col < cols().
  /// @return The element at the given row and column.
  Element& operator[](int row, int col)
    requires(!std::is_const_v<Mat>)
  {
    slp_assert(row >= 0 && row < rows());
    slp_assert(col >= 0 && col < cols());
    return (*m_mat)[m_row_slice.start + row * m_row_slice.step,
                    m_col_slice.start + col * m_col_slice.step];
  }

  /// Returns the element at the given row and column.
  ///
  /// @param row The row.
  /// @param col The column.
  /// @pre 0 ≤ row < rows().
  /// @pre 0 ≤ col < cols().
  /// @return The element at the given row and column.
  const Element& operator[](int row, int col) const {
    slp_assert(row >= 0 && row < rows());
    slp_assert(col >= 0 && col < cols());
    return (*m_mat)[m_row_slice.start + row * m_row_slice.step,
                    m_col_slice.start + col * m_col_slice.step];
  }

  /// Returns the element at the given index.
  ///
  /// @param index The index.
  /// @pre 0 ≤ index < rows() · cols().
  /// @return The element at the given index.
  Element& operator[](int index)
    requires(!std::is_const_v<Mat>)
  {
    slp_assert(index >= 0 && index < rows() * cols());
    return (*this)[index / cols(), index % cols()];
  }

  /// Returns the element at the given index.
  ///
  /// @param index The index.
  /// @pre 0 ≤ index < rows() · cols().
  /// @return The element at the given index.
  const Element& operator[](int index) const {
    slp_assert(index >= 0 && index < rows() * cols());
    return (*this)[index / cols(), index % cols()];
  }

  /// Returns a block of the submatrix.
  ///
  /// @param row_offset The row offset of the block selection.
  /// @param col_offset The column offset of the block selection.
  /// @param block_rows The number of rows in the block selection.
  /// @param block_cols The number of columns in the block selection.
  /// @pre 0 ≤ row_offset ≤ rows().
  /// @pre 0 ≤ col_offset ≤ cols().
  /// @pre 0 ≤ block_rows ≤ rows() − row_offset.
  /// @pre 0 ≤ block_cols ≤ cols() − col_offset.
  /// @return A block of the submatrix.
  Submatrix<Mat> block(int row_offset, int col_offset, int block_rows,
                       int block_cols) {
    slp_assert(row_offset >= 0 && row_offset <= rows());
    slp_assert(col_offset >= 0 && col_offset <= cols());
    slp_assert(block_rows >= 0 && block_rows <= rows() - row_offset);
    slp_assert(block_cols >= 0 && block_cols <= cols() - col_offset);
    return (*this)[Slice{row_offset, row_offset + block_rows, 1},
                   Slice{col_offset, col_offset + block_cols, 1}];
  }

  /// Returns a block of the submatrix.
  ///
  /// @param row_offset The row offset of the block selection.
  /// @param col_offset The column offset of the block selection.
  /// @param block_rows The number of rows in the block selection.
  /// @param block_cols The number of columns in the block selection.
  /// @pre 0 ≤ row_offset ≤ rows().
  /// @pre 0 ≤ col_offset ≤ cols().
  /// @pre 0 ≤ block_rows ≤ rows() − row_offset.
  /// @pre 0 ≤ block_cols ≤ cols() − col_offset.
  /// @return A block of the submatrix.
  const Submatrix<const Mat> block(int row_offset, int col_offset,
                                   int block_rows, int block_cols) const {
    slp_assert(row_offset >= 0 && row_offset <= rows());
    slp_assert(col_offset >= 0 && col_offset <= cols());
    slp_assert(block_rows >= 0 && block_rows <= rows() - row_offset);
    slp_assert(block_cols >= 0 && block_cols <= cols() - col_offset);
    return (*this)[Slice{row_offset, row_offset + block_rows, 1},
                   Slice{col_offset, col_offset + block_cols, 1}];
  }

  /// Returns a slice of the submatrix.
  ///
  /// @param row_slice The row slice.
  /// @param col_slice The column slice.
  /// @return A slice of the submatrix.
  Submatrix<Mat> operator[](Slice row_slice, Slice col_slice) {
    int row_slice_length = row_slice.adjust(m_row_slice_length);
    int col_slice_length = col_slice.adjust(m_col_slice_length);
    return (*this)[row_slice, row_slice_length, col_slice, col_slice_length];
  }

  /// Returns a slice of the submatrix.
  ///
  /// @param row_slice The row slice.
  /// @param col_slice The column slice.
  /// @return A slice of the submatrix.
  const Submatrix<const Mat> operator[](Slice row_slice,
                                        Slice col_slice) const {
    int row_slice_length = row_slice.adjust(m_row_slice_length);
    int col_slice_length = col_slice.adjust(m_col_slice_length);
    return (*this)[row_slice, row_slice_length, col_slice, col_slice_length];
  }

  /// Returns a slice of the submatrix.
  ///
  /// The given slices aren't adjusted. This overload is for Python bindings
  /// only.
  ///
  /// @param row_slice The row slice.
  /// @param row_slice_length The row slice length.
  /// @param col_slice The column slice.
  /// @param col_slice_length The column slice length.
  /// @return A slice of the submatrix.
  Submatrix<Mat> operator[](Slice row_slice, int row_slice_length,
                            Slice col_slice, int col_slice_length) {
    return Submatrix{*m_mat, m_row_slice.compose(row_slice), row_slice_length,
                     m_col_slice.compose(col_slice), col_slice_length};
  }

  /// Returns a slice of the submatrix.
  ///
  /// The given slices aren't adjusted. This overload is for Python bindings
  /// only.
  ///
  /// @param row_slice The row slice.
  /// @param row_slice_length The row slice length.
  /// @param col_slice The column slice.
  /// @param col_slice_length The column slice length.
  /// @return A slice of the submatrix.
  const Submatrix<const Mat> operator[](Slice row_slice, int row_slice_length,
                                        Slice col_slice,
                                        int col_slice_length) const {
    return Submatrix<const Mat>{
        *m_mat, m_row_slice.compose(row_slice), row_slice_length,
        m_col_slice.compose(col_slice), col_slice_length};
  }

  /// Returns a segment of the submatrix.
  ///
  /// @param offset The offset of the segment.
  /// @param length The length of the segment.
  /// @pre The submatrix is a column vector.
  /// @pre 0 ≤ offset < rows().
  /// @pre 0 ≤ length ≤ rows() − offset.
  /// @return A segment of the submatrix.
  Submatrix<Mat, Dynamic, 1> segment(int offset, int length) {
    slp_assert(cols() == 1);
    slp_assert(offset >= 0 && offset < rows());
    slp_assert(length >= 0 && length <= rows() - offset);
    return view<Dynamic, 1>(offset, 0, length, 1);
  }

  /// Returns a segment of the submatrix.
  ///
  /// @param offset The offset of the segment.
  /// @param length The length of the segment.
  /// @pre The submatrix is a column vector.
  /// @pre 0 ≤ offset < rows().
  /// @pre 0 ≤ length ≤ rows() − offset.
  /// @return A segment of the submatrix.
  const Submatrix<const Mat, Dynamic, 1> segment(int offset, int length) const {
    slp_assert(cols() == 1);
    slp_assert(offset >= 0 && offset < rows());
    slp_assert(length >= 0 && length <= rows() - offset);
    return view<Dynamic, 1>(offset, 0, length, 1);
  }

  /// Returns a row slice of the submatrix.
  ///
  /// @param row The row to slice.
  /// @pre 0 ≤ row < rows().
  /// @return A row slice of the submatrix.
  Submatrix<Mat, 1, Cols> row(int row) {
    slp_assert(row >= 0 && row < rows());
    return view<1, Cols>(row, 0, 1, cols());
  }

  /// Returns a row slice of the submatrix.
  ///
  /// @param row The row to slice.
  /// @pre 0 ≤ row < rows().
  /// @return A row slice of the submatrix.
  Submatrix<const Mat, 1, Cols> row(int row) const {
    slp_assert(row >= 0 && row < rows());
    return view<1, Cols>(row, 0, 1, cols());
  }

  /// Returns a column slice of the submatrix.
  ///
  /// @param col The column to slice.
  /// @pre 0 ≤ col < cols().
  /// @return A column slice of the submatrix.
  Submatrix<Mat, Rows, 1> col(int col) {
    slp_assert(col >= 0 && col < cols());
    return view<Rows, 1>(0, col, rows(), 1);
  }

  /// Returns a column slice of the submatrix.
  ///
  /// @param col The column to slice.
  /// @pre 0 ≤ col < cols().
  /// @return A column slice of the submatrix.
  Submatrix<const Mat, Rows, 1> col(int col) const {
    slp_assert(col >= 0 && col < cols());
    return view<Rows, 1>(0, col, rows(), 1);
  }

  /// Compound matrix multiplication-assignment operator.
  ///
  /// @param rhs Operand to multiply.
  /// @pre rhs is square with as many rows as the submatrix has columns.
  /// @return Result of multiplication.
  Submatrix& operator*=(const detail::MatrixOperand<Element> auto& rhs) {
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

  /// Compound matrix multiplication-assignment operator.
  ///
  /// @param rhs Operand to multiply.
  /// @return Result of multiplication.
  Submatrix& operator*=(const detail::ElementOperand<Element> auto& rhs) {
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
  Submatrix& operator/=(const detail::ElementOperand<Element> auto& rhs) {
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
  /// @pre rhs has the same dimensions as the submatrix.
  /// @return Result of addition.
  Submatrix& operator+=(const detail::MatrixOperand<Element> auto& rhs) {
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
  /// @pre The submatrix is 1x1.
  /// @return Result of addition.
  Submatrix& operator+=(const detail::ElementOperand<Element> auto& rhs) {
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
  /// @pre rhs has the same dimensions as the submatrix.
  /// @return Result of subtraction.
  Submatrix& operator-=(const detail::MatrixOperand<Element> auto& rhs) {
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
  /// @pre The submatrix is 1x1.
  /// @return Result of subtraction.
  Submatrix& operator-=(const detail::ElementOperand<Element> auto& rhs) {
    slp_assert(rows() == 1 && cols() == 1);

    for (int row = 0; row < rows(); ++row) {
      for (int col = 0; col < cols(); ++col) {
        (*this)[row, col] -= rhs;
      }
    }

    return *this;
  }

  /// Implicit conversion operator from a submatrix whose type is 1x1 to its
  /// element.
  // NOLINTNEXTLINE(google-explicit-constructor)
  operator Element() const
    requires(Rows == 1 && Cols == 1)
  {
    return (*this)[0, 0];
  }

  /// Explicit conversion operator from a 1x1 submatrix to its element.
  ///
  /// @pre The submatrix is 1x1.
  explicit operator Element() const
    requires(Rows != 1 || Cols != 1)
  {
    slp_assert(rows() == 1 && cols() == 1);
    return (*this)[0, 0];
  }

  /// Returns the transpose of the submatrix.
  ///
  /// @return The transpose of the submatrix.
  Matrix<Element, Cols, Rows> T() const {
    Matrix<Element, Cols, Rows> result{detail::empty, cols(), rows()};

    for (int row = 0; row < rows(); ++row) {
      for (int col = 0; col < cols(); ++col) {
        result[col, row] = (*this)[row, col];
      }
    }

    return result;
  }

  /// Returns the trace of the submatrix, the sum of its diagonal.
  ///
  /// @pre The submatrix is square.
  /// @return The trace of the submatrix.
  Element trace() const {
    slp_assert(rows() == cols());

    Element result{Scalar(0)};

    for (int row = 0; row < rows(); ++row) {
      result += (*this)[row, row];
    }

    return result;
  }

  /// Returns the coefficient-wise complex conjugate of the submatrix.
  ///
  /// @return The coefficient-wise complex conjugate of the submatrix.
  Matrix<Element, Rows, Cols> conj() const
    requires detail::is_complex<Element>
  {
    return Matrix<Element, Rows, Cols>{*this}.conj();
  }

  /// Returns the conjugate transpose of the submatrix.
  ///
  /// @return The conjugate transpose of the submatrix.
  Matrix<Element, Cols, Rows> H() const
    requires detail::is_complex<Element>
  {
    return Matrix<Element, Rows, Cols>{*this}.H();
  }

  /// Returns the real part of each element.
  ///
  /// @return The real part of each element.
  Matrix<Real<Scalar>, Rows, Cols> real() const
    requires detail::is_complex<Element>
  {
    return Matrix<Element, Rows, Cols>{*this}.real();
  }

  /// Returns the imaginary part of each element.
  ///
  /// @return The imaginary part of each element.
  Matrix<Real<Scalar>, Rows, Cols> imag() const
    requires detail::is_complex<Element>
  {
    return Matrix<Element, Rows, Cols>{*this}.imag();
  }

  /// Returns the number of rows in the matrix.
  ///
  /// @return The number of rows in the matrix.
  int rows() const { return m_row_slice_length; }

  /// Returns the number of columns in the matrix.
  ///
  /// @return The number of columns in the matrix.
  int cols() const { return m_col_slice_length; }

  /// Returns an element of the submatrix.
  ///
  /// @param row The row of the element to return.
  /// @param col The column of the element to return.
  /// @return An element of the submatrix.
  ElementValue value(int row, int col) { return (*this)[row, col].value(); }

  /// Returns an element of the submatrix.
  ///
  /// @param index The index of the element to return.
  /// @pre 0 ≤ index < rows() · cols().
  /// @return An element of the submatrix.
  ElementValue value(int index) {
    slp_assert(index >= 0 && index < rows() * cols());
    return value(index / cols(), index % cols());
  }

  /// Returns the contents of the submatrix.
  ///
  /// @return The contents of the submatrix.
  Eigen::MatrixX<ElementValue> value() {
    Eigen::MatrixX<ElementValue> result{rows(), cols()};

    for (int row = 0; row < rows(); ++row) {
      for (int col = 0; col < cols(); ++col) {
        result[row, col] = value(row, col);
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

    for (int row = 0; row < rows(); ++row) {
      for (int col = 0; col < cols(); ++col) {
        result[row, col] = std::invoke(unary_op, (*this)[row, col]);
      }
    }

    return result;
  }

  /// Returns the matrix exponential.
  ///
  /// @return The matrix exponential.
  Matrix<Element, Rows, Cols> exp() const {
    return Matrix<Element, Rows, Cols>{*this}.exp();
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

    constexpr iterator(Submatrix* mat, int index) noexcept
        : m_mat{mat}, m_index{index} {}

    constexpr iterator& operator++() noexcept {
      ++m_index;
      return *this;
    }

    constexpr iterator operator++(int) noexcept {
      iterator retval = *this;
      ++(*this);
      return retval;
    }

    constexpr iterator& operator--() noexcept {
      --m_index;
      return *this;
    }

    constexpr iterator operator--(int) noexcept {
      iterator retval = *this;
      --(*this);
      return retval;
    }

    constexpr bool operator==(const iterator&) const noexcept = default;

    constexpr reference operator*() const noexcept { return (*m_mat)[m_index]; }

   private:
    Submatrix* m_mat = nullptr;
    int m_index = 0;
  };

  class const_iterator {
   public:
    using iterator_category = std::bidirectional_iterator_tag;
    using value_type = Element;
    using difference_type = std::ptrdiff_t;
    using pointer = Element*;
    using const_reference = const Element&;

    constexpr const_iterator() noexcept = default;

    constexpr const_iterator(const Submatrix* mat, int index) noexcept
        : m_mat{mat}, m_index{index} {}

    constexpr const_iterator& operator++() noexcept {
      ++m_index;
      return *this;
    }

    constexpr const_iterator operator++(int) noexcept {
      const_iterator retval = *this;
      ++(*this);
      return retval;
    }

    constexpr const_iterator& operator--() noexcept {
      --m_index;
      return *this;
    }

    constexpr const_iterator operator--(int) noexcept {
      const_iterator retval = *this;
      --(*this);
      return retval;
    }

    constexpr bool operator==(const const_iterator&) const noexcept = default;

    constexpr const_reference operator*() const noexcept {
      return (*m_mat)[m_index];
    }

   private:
    const Submatrix* m_mat = nullptr;
    int m_index = 0;
  };

  using reverse_iterator = std::reverse_iterator<iterator>;
  using const_reverse_iterator = std::reverse_iterator<const_iterator>;

#endif  // DOXYGEN_SHOULD_SKIP_THIS

  /// Returns begin iterator.
  ///
  /// @return Begin iterator.
  iterator begin() { return iterator(this, 0); }

  /// Returns end iterator.
  ///
  /// @return End iterator.
  iterator end() { return iterator(this, rows() * cols()); }

  /// Returns begin iterator.
  ///
  /// @return Begin iterator.
  const_iterator begin() const { return const_iterator(this, 0); }

  /// Returns end iterator.
  ///
  /// @return End iterator.
  const_iterator end() const { return const_iterator(this, rows() * cols()); }

  /// Returns const begin iterator.
  ///
  /// @return Const begin iterator.
  const_iterator cbegin() const { return const_iterator(this, 0); }

  /// Returns const end iterator.
  ///
  /// @return Const end iterator.
  const_iterator cend() const { return const_iterator(this, rows() * cols()); }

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
  size_t size() const { return rows() * cols(); }

 private:
  Mat* m_mat = nullptr;

  Slice m_row_slice;
  int m_row_slice_length = 0;

  Slice m_col_slice;
  int m_col_slice_length = 0;

  /// Returns a block of the submatrix with the given compile-time shape.
  ///
  /// @tparam R Number of block rows at compile time.
  /// @tparam C Number of block columns at compile time.
  /// @param row_offset The row offset of the block selection.
  /// @param col_offset The column offset of the block selection.
  /// @param block_rows The number of rows in the block selection.
  /// @param block_cols The number of columns in the block selection.
  /// @return A block of the submatrix.
  template <int R, int C>
  Submatrix<Mat, R, C> view(int row_offset, int col_offset, int block_rows,
                            int block_cols) {
    return {*m_mat,
            m_row_slice.compose(Slice{row_offset, row_offset + block_rows, 1}),
            block_rows,
            m_col_slice.compose(Slice{col_offset, col_offset + block_cols, 1}),
            block_cols};
  }

  /// Returns a block of the submatrix with the given compile-time shape.
  ///
  /// @tparam R Number of block rows at compile time.
  /// @tparam C Number of block columns at compile time.
  /// @param row_offset The row offset of the block selection.
  /// @param col_offset The column offset of the block selection.
  /// @param block_rows The number of rows in the block selection.
  /// @param block_cols The number of columns in the block selection.
  /// @return A block of the submatrix.
  template <int R, int C>
  Submatrix<const Mat, R, C> view(int row_offset, int col_offset,
                                  int block_rows, int block_cols) const {
    return {*m_mat,
            m_row_slice.compose(Slice{row_offset, row_offset + block_rows, 1}),
            block_rows,
            m_col_slice.compose(Slice{col_offset, col_offset + block_cols, 1}),
            block_cols};
  }
};

}  // namespace slp
