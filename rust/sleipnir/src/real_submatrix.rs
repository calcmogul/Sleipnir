// Copyright (c) Sleipnir contributors

//! Borrowed views into a [`RealMatrix`].

use std::fmt;
use std::ops::{
    Bound, Index, IndexMut, Neg, Range, RangeBounds, RangeFrom, RangeFull, RangeInclusive, RangeTo,
    RangeToInclusive,
};

use crate::{Real, RealMatrix, Scalar};

/// Strided selection of rows or columns, like `start..end` with a stride.
///
/// A positive stride selects every `stride`th index from the start of the
/// range. A negative stride selects every `|stride|`th index from the end of the
/// range, in reverse.
///
/// ```
/// use sleipnir::{Slice, RealMatrix};
///
/// let m = RealMatrix::<f64>::from([[0.0, 1.0, 2.0, 3.0, 4.0]]);
/// assert_eq!(m.view(0, Slice::new(..).stride(2)).values(), [0.0, 2.0, 4.0]);
/// assert_eq!(m.view(0, Slice::new(1..).stride(-2)).values(), [4.0, 2.0]);
/// assert_eq!(m.view(0, Slice::new(..).stride(-1)).values(), [4.0, 3.0, 2.0, 1.0, 0.0]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slice {
    start: Bound<usize>,
    end: Bound<usize>,
    stride: isize,
}

impl Slice {
    /// Selects every index in `range`.
    pub fn new(range: impl RangeBounds<usize>) -> Self {
        Self {
            start: range.start_bound().cloned(),
            end: range.end_bound().cloned(),
            stride: 1,
        }
    }

    /// Sets the stride, the distance between selected indices.
    ///
    /// # Panics
    ///
    /// Panics if `stride` is zero.
    #[track_caller]
    pub fn stride(self, stride: isize) -> Self {
        assert!(stride != 0, "slice stride can't be zero");
        Self { stride, ..self }
    }
}

/// Indices of a dimension selected by a view: `first + i * stride` for `i` in
/// `0..len`.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Selection {
    first: usize,
    len: usize,
    stride: isize,
}

impl Selection {
    fn all(len: usize) -> Self {
        Self {
            first: 0,
            len,
            stride: 1,
        }
    }

    fn index(&self, i: usize) -> usize {
        (self.first as isize + i as isize * self.stride) as usize
    }

    /// Selects `inner`, which indexes this selection, from the underlying
    /// dimension.
    fn compose(&self, inner: Self) -> Self {
        Self {
            first: if inner.len == 0 {
                0
            } else {
                self.index(inner.first)
            },
            len: inner.len,
            stride: self.stride * inner.stride,
        }
    }
}

/// Row or column selection for [`RealMatrix::view`]: a `usize`, any
/// `std` range of `usize`, or a [`Slice`].
pub trait ViewRange {
    #[doc(hidden)]
    fn __select(self, dim: usize, axis: &str) -> Selection;
}

impl ViewRange for usize {
    #[track_caller]
    fn __select(self, dim: usize, axis: &str) -> Selection {
        assert!(self < dim, "{axis} {self} out of bounds for {dim} {axis}s");
        Selection {
            first: self,
            len: 1,
            stride: 1,
        }
    }
}

impl ViewRange for Slice {
    #[track_caller]
    fn __select(self, dim: usize, axis: &str) -> Selection {
        let start = match self.start {
            Bound::Included(start) => start,
            Bound::Excluded(start) => start + 1,
            Bound::Unbounded => 0,
        };
        let end = match self.end {
            Bound::Included(end) => end + 1,
            Bound::Excluded(end) => end,
            Bound::Unbounded => dim,
        };
        assert!(
            start <= end && end <= dim,
            "{axis} range {start}..{end} out of bounds for {dim} {axis}s"
        );
        let len = (end - start).div_ceil(self.stride.unsigned_abs());
        let first = if self.stride > 0 || len == 0 {
            start
        } else {
            end - 1
        };
        Selection {
            first,
            len,
            stride: self.stride,
        }
    }
}

macro_rules! range_view_range {
    ($($Range:ty),*) => {$(
        impl ViewRange for $Range {
            #[track_caller]
            fn __select(self, dim: usize, axis: &str) -> Selection {
                Slice::new(self).__select(dim, axis)
            }
        }
    )*};
}

range_view_range!(
    Range<usize>,
    RangeInclusive<usize>,
    RangeFrom<usize>,
    RangeTo<usize>,
    RangeToInclusive<usize>,
    RangeFull
);

/// Borrowed view of selected rows and columns of a [`RealMatrix`].
///
/// Views can be used anywhere a `RealMatrix` operand can. Methods that
/// compute new matrices return owned [`RealMatrix`]es.
#[derive(Clone, Copy)]
pub struct RealSubmatrix<'a, 'p, S: Scalar> {
    matrix: &'a RealMatrix<'p, S>,
    rows: Selection,
    cols: Selection,
}

/// Mutable view of selected rows and columns of a [`RealMatrix`].
pub struct RealSubmatrixMut<'a, 'p, S: Scalar> {
    matrix: &'a mut RealMatrix<'p, S>,
    rows: Selection,
    cols: Selection,
}

impl<'p, S: Scalar> RealMatrix<'p, S> {
    /// View of the selected rows and columns.
    ///
    /// ```
    /// use sleipnir::RealMatrix;
    ///
    /// let m = RealMatrix::<f64>::from([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
    /// assert_eq!(m.view(.., 1..).values(), [2.0, 3.0, 5.0, 6.0]);
    /// assert_eq!(m.view(1, ..=1).values(), [4.0, 5.0]);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if a selection is out of bounds.
    #[track_caller]
    pub fn view(&self, rows: impl ViewRange, cols: impl ViewRange) -> RealSubmatrix<'_, 'p, S> {
        RealSubmatrix {
            rows: rows.__select(self.rows(), "row"),
            cols: cols.__select(self.cols(), "column"),
            matrix: self,
        }
    }

    /// Mutable view of the selected rows and columns.
    ///
    /// # Panics
    ///
    /// Panics if a selection is out of bounds.
    #[track_caller]
    pub fn view_mut(
        &mut self,
        rows: impl ViewRange,
        cols: impl ViewRange,
    ) -> RealSubmatrixMut<'_, 'p, S> {
        RealSubmatrixMut {
            rows: rows.__select(self.rows(), "row"),
            cols: cols.__select(self.cols(), "column"),
            matrix: self,
        }
    }

    /// View of row `row`.
    #[track_caller]
    pub fn row(&self, row: usize) -> RealSubmatrix<'_, 'p, S> {
        self.view(row, ..)
    }

    /// Mutable view of row `row`.
    #[track_caller]
    pub fn row_mut(&mut self, row: usize) -> RealSubmatrixMut<'_, 'p, S> {
        self.view_mut(row, ..)
    }

    /// View of column `col`.
    #[track_caller]
    pub fn column(&self, col: usize) -> RealSubmatrix<'_, 'p, S> {
        self.view(.., col)
    }

    /// Mutable view of column `col`.
    #[track_caller]
    pub fn column_mut(&mut self, col: usize) -> RealSubmatrixMut<'_, 'p, S> {
        self.view_mut(.., col)
    }

    /// View of the whole matrix.
    pub fn as_view(&self) -> RealSubmatrix<'_, 'p, S> {
        RealSubmatrix {
            rows: Selection::all(self.rows()),
            cols: Selection::all(self.cols()),
            matrix: self,
        }
    }
}

impl<'a, 'p, S: Scalar> RealSubmatrix<'a, 'p, S> {
    /// Number of rows.
    pub fn rows(&self) -> usize {
        self.rows.len
    }

    /// Number of columns.
    pub fn cols(&self) -> usize {
        self.cols.len
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.rows.len * self.cols.len
    }

    /// Returns true if the view has no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Iterates over elements in row-major order.
    pub fn iter(&self) -> impl Iterator<Item = &'a Real<'p, S>> + use<'a, 'p, S> {
        let (matrix, rows, cols) = (self.matrix, self.rows, self.cols);
        (0..rows.len).flat_map(move |row| {
            (0..cols.len).map(move |col| &matrix[(rows.index(row), cols.index(col))])
        })
    }

    /// Returns the elements' values in row-major order.
    pub fn values(&self) -> Vec<S> {
        self.iter().map(Real::value).collect()
    }

    /// Copies the view into a new matrix.
    pub fn to_matrix(&self) -> RealMatrix<'p, S> {
        RealMatrix::from_fn(self.rows(), self.cols(), |row, col| self[(row, col)])
    }

    /// Transpose.
    pub fn transpose(&self) -> RealMatrix<'p, S> {
        RealMatrix::from_fn(self.cols(), self.rows(), |row, col| self[(col, row)])
    }

    /// Sum of the elements.
    pub fn sum(&self) -> Real<'p, S> {
        self.iter().sum()
    }

    /// Sum of the squared elements.
    pub fn squared_norm(&self) -> Real<'p, S> {
        self.to_matrix().squared_norm()
    }

    /// 2-norm of a vector or Frobenius norm of a matrix.
    ///
    /// The norm isn't differentiable at zero. For constraints and costs that
    /// can reach zero norm, use `squared_norm()`.
    pub fn norm(&self) -> Real<'p, S> {
        self.to_matrix().norm()
    }

    /// Dot product with another row or column vector.
    ///
    /// # Panics
    ///
    /// Panics if either operand isn't a vector or their lengths differ.
    #[track_caller]
    pub fn dot(&self, rhs: impl Into<RealMatrix<'p, S>>) -> Real<'p, S> {
        self.to_matrix().dot(rhs)
    }

    /// Applies `f` to each element.
    pub fn map(&self, mut f: impl FnMut(Real<'p, S>) -> Real<'p, S>) -> RealMatrix<'p, S> {
        RealMatrix::from_fn(self.rows(), self.cols(), |row, col| f(self[(row, col)]))
    }

    /// View of the selected rows and columns of this view.
    ///
    /// # Panics
    ///
    /// Panics if a selection is out of bounds.
    #[track_caller]
    pub fn view(&self, rows: impl ViewRange, cols: impl ViewRange) -> RealSubmatrix<'a, 'p, S> {
        RealSubmatrix {
            matrix: self.matrix,
            rows: self.rows.compose(rows.__select(self.rows(), "row")),
            cols: self.cols.compose(cols.__select(self.cols(), "column")),
        }
    }

    /// View of row `row`.
    #[track_caller]
    pub fn row(&self, row: usize) -> RealSubmatrix<'a, 'p, S> {
        self.view(row, ..)
    }

    /// View of column `col`.
    #[track_caller]
    pub fn column(&self, col: usize) -> RealSubmatrix<'a, 'p, S> {
        self.view(.., col)
    }
}

impl<'p, S: Scalar> RealSubmatrixMut<'_, 'p, S> {
    /// Number of rows.
    pub fn rows(&self) -> usize {
        self.rows.len
    }

    /// Number of columns.
    pub fn cols(&self) -> usize {
        self.cols.len
    }

    /// Read-only view of the same elements.
    pub fn as_view(&self) -> RealSubmatrix<'_, 'p, S> {
        RealSubmatrix {
            matrix: self.matrix,
            rows: self.rows,
            cols: self.cols,
        }
    }

    /// Returns the elements' values in row-major order.
    pub fn values(&self) -> Vec<S> {
        self.as_view().values()
    }

    /// Copies the view into a new matrix.
    pub fn to_matrix(&self) -> RealMatrix<'p, S> {
        self.as_view().to_matrix()
    }

    /// Mutable view of the selected rows and columns of this view.
    ///
    /// # Panics
    ///
    /// Panics if a selection is out of bounds.
    #[track_caller]
    pub fn view_mut(
        &mut self,
        rows: impl ViewRange,
        cols: impl ViewRange,
    ) -> RealSubmatrixMut<'_, 'p, S> {
        RealSubmatrixMut {
            rows: self.rows.compose(rows.__select(self.rows(), "row")),
            cols: self.cols.compose(cols.__select(self.cols(), "column")),
            matrix: self.matrix,
        }
    }

    /// Overwrites the viewed elements with `values`, e.g., a matrix, view,
    /// nested array, or nalgebra matrix.
    ///
    /// ```
    /// use sleipnir::RealMatrix;
    ///
    /// let mut m = RealMatrix::<f64>::zeros(2, 3);
    /// m.column_mut(1).copy_from([[1.0], [2.0]]);
    /// assert_eq!(m.values(), [0.0, 1.0, 0.0, 0.0, 2.0, 0.0]);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if the shapes differ.
    #[track_caller]
    pub fn copy_from(&mut self, values: impl Into<RealMatrix<'p, S>>) {
        let values = values.into();
        assert!(
            (self.rows(), self.cols()) == (values.rows(), values.cols()),
            "matrix shape mismatch: {}×{} vs {}×{}",
            self.rows(),
            self.cols(),
            values.rows(),
            values.cols()
        );
        for row in 0..self.rows() {
            for col in 0..self.cols() {
                self[(row, col)] = values[(row, col)];
            }
        }
    }

    /// Sets every viewed element to `value`.
    pub fn fill(&mut self, value: impl Into<Real<'p, S>>) {
        let value = value.into();
        for row in 0..self.rows() {
            for col in 0..self.cols() {
                self[(row, col)] = value;
            }
        }
    }
}

impl<'a, 'p, S: Scalar> Index<(usize, usize)> for RealSubmatrix<'a, 'p, S> {
    type Output = Real<'p, S>;

    #[track_caller]
    fn index(&self, (row, col): (usize, usize)) -> &Self::Output {
        assert!(
            row < self.rows() && col < self.cols(),
            "index out of bounds"
        );
        &self.matrix[(self.rows.index(row), self.cols.index(col))]
    }
}

impl<'a, 'p, S: Scalar> Index<usize> for RealSubmatrix<'a, 'p, S> {
    type Output = Real<'p, S>;

    /// Element `index` in row-major order.
    #[track_caller]
    fn index(&self, index: usize) -> &Self::Output {
        assert!(index < self.len(), "index out of bounds");
        &self[(index / self.cols(), index % self.cols())]
    }
}

impl<'p, S: Scalar> Index<(usize, usize)> for RealSubmatrixMut<'_, 'p, S> {
    type Output = Real<'p, S>;

    #[track_caller]
    fn index(&self, (row, col): (usize, usize)) -> &Self::Output {
        assert!(
            row < self.rows() && col < self.cols(),
            "index out of bounds"
        );
        &self.matrix[(self.rows.index(row), self.cols.index(col))]
    }
}

impl<S: Scalar> IndexMut<(usize, usize)> for RealSubmatrixMut<'_, '_, S> {
    #[track_caller]
    fn index_mut(&mut self, (row, col): (usize, usize)) -> &mut Self::Output {
        assert!(
            row < self.rows() && col < self.cols(),
            "index out of bounds"
        );
        let (row, col) = (self.rows.index(row), self.cols.index(col));
        &mut self.matrix[(row, col)]
    }
}

impl<'p, S: Scalar> Index<usize> for RealSubmatrixMut<'_, 'p, S> {
    type Output = Real<'p, S>;

    /// Element `index` in row-major order.
    #[track_caller]
    fn index(&self, index: usize) -> &Self::Output {
        assert!(index < self.rows() * self.cols(), "index out of bounds");
        &self[(index / self.cols(), index % self.cols())]
    }
}

impl<S: Scalar> IndexMut<usize> for RealSubmatrixMut<'_, '_, S> {
    #[track_caller]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        assert!(index < self.rows() * self.cols(), "index out of bounds");
        let cols = self.cols();
        &mut self[(index / cols, index % cols)]
    }
}

impl<'p, S: Scalar> From<RealSubmatrix<'_, 'p, S>> for RealMatrix<'p, S> {
    fn from(view: RealSubmatrix<'_, 'p, S>) -> Self {
        view.to_matrix()
    }
}

impl<'p, S: Scalar> From<&RealSubmatrix<'_, 'p, S>> for RealMatrix<'p, S> {
    fn from(view: &RealSubmatrix<'_, 'p, S>) -> Self {
        view.to_matrix()
    }
}

impl<'p, S: Scalar> From<&RealMatrix<'p, S>> for RealMatrix<'p, S> {
    fn from(matrix: &RealMatrix<'p, S>) -> Self {
        matrix.clone()
    }
}

impl<'p, S: Scalar> Neg for RealSubmatrix<'_, 'p, S> {
    type Output = RealMatrix<'p, S>;

    fn neg(self) -> RealMatrix<'p, S> {
        self.map(|x| -x)
    }
}

impl<'p, S: Scalar> Neg for &RealSubmatrix<'_, 'p, S> {
    type Output = RealMatrix<'p, S>;

    fn neg(self) -> RealMatrix<'p, S> {
        self.map(|x| -x)
    }
}

impl<S: Scalar> fmt::Debug for RealSubmatrix<'_, '_, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RealSubmatrix")
            .field("rows", &self.rows())
            .field("cols", &self.cols())
            .field("elements", &self.iter().collect::<Vec<_>>())
            .finish()
    }
}

impl<S: Scalar> fmt::Debug for RealSubmatrixMut<'_, '_, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RealSubmatrixMut")
            .field("rows", &self.rows())
            .field("cols", &self.cols())
            .field("elements", &self.as_view().iter().collect::<Vec<_>>())
            .finish()
    }
}
