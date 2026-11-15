// Copyright (c) Sleipnir contributors

use std::ops::{
    Add, AddAssign, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Sub, SubAssign,
};

use crate::{Complex, EqualityConstraints, Equals, Real, RealMatrix, Scalar, ViewRange};

/// Row-major matrix of [`Complex`]es.
///
/// Decision variables and parameters are created by
/// [`Problem::complex_decision_variable_matrix`](crate::Problem::complex_decision_variable_matrix)
/// and
/// [`Problem::complex_parameter_matrix`](crate::Problem::complex_parameter_matrix).
///
/// `+`, `-`, and `*` accept other complex matrices, [`RealMatrix`]es, nested
/// arrays, and references to nalgebra matrices. `*` between matrices is the matrix
/// product.
#[derive(Clone, Debug)]
pub struct ComplexMatrix<'p, S: Scalar> {
    rows: usize,
    cols: usize,
    data: Vec<Complex<'p, S>>,
}

impl<'p, S: Scalar> ComplexMatrix<'p, S> {
    /// Builds a matrix whose element (row, col) is `f(row, col)`.
    pub fn from_fn(
        rows: usize,
        cols: usize,
        mut f: impl FnMut(usize, usize) -> Complex<'p, S>,
    ) -> Self {
        let data = (0..rows)
            .flat_map(|row| (0..cols).map(move |col| (row, col)))
            .map(|(row, col)| f(row, col))
            .collect();
        Self { rows, cols, data }
    }

    /// Builds a matrix from its real and imaginary parts.
    ///
    /// # Panics
    ///
    /// Panics if the parts' shapes differ.
    #[track_caller]
    pub fn from_parts(real: &RealMatrix<'p, S>, imag: &RealMatrix<'p, S>) -> Self {
        assert!(
            (real.rows(), real.cols()) == (imag.rows(), imag.cols()),
            "matrix shape mismatch: {}×{} vs {}×{}",
            real.rows(),
            real.cols(),
            imag.rows(),
            imag.cols()
        );
        Self {
            rows: real.rows(),
            cols: real.cols(),
            data: real
                .iter()
                .zip(imag)
                .map(|(&re, &im)| Complex::new(re, im))
                .collect(),
        }
    }

    /// Builds a matrix with every element equal to `value`.
    pub fn from_element(rows: usize, cols: usize, value: impl Into<Complex<'p, S>>) -> Self {
        let value = value.into();
        Self::from_fn(rows, cols, |_, _| value)
    }

    /// Builds a matrix of zeros.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self::from_element(rows, cols, S::ZERO)
    }

    /// Builds a matrix of ones.
    pub fn ones(rows: usize, cols: usize) -> Self {
        Self::from_element(rows, cols, S::ONE)
    }

    /// Builds an n×n identity matrix.
    pub fn identity(n: usize) -> Self {
        (&RealMatrix::identity(n)).into()
    }

    /// Concatenates blocks into one matrix. Blocks in a row must have the
    /// same number of rows, and block rows must have the same number of
    /// columns.
    ///
    /// # Panics
    ///
    /// Panics if the block shapes don't line up.
    #[track_caller]
    pub fn block(blocks: &[&[&Self]]) -> Self {
        let part = |f: fn(&Self) -> RealMatrix<'p, S>| {
            let parts: Vec<Vec<_>> = blocks
                .iter()
                .map(|row| row.iter().map(|block| f(block)).collect())
                .collect();
            let refs: Vec<Vec<_>> = parts.iter().map(|row| row.iter().collect()).collect();
            let rows: Vec<_> = refs.iter().map(Vec::as_slice).collect();
            RealMatrix::block(&rows)
        };
        Self::from_parts(&part(Self::real), &part(Self::imag))
    }

    /// Assembles a block diagonal matrix. The blocks go along the diagonal in
    /// order, and every element outside them is zero. They don't have to be
    /// square.
    pub fn block_diag(blocks: &[&Self]) -> Self {
        let part = |f: fn(&Self) -> RealMatrix<'p, S>| {
            let parts: Vec<_> = blocks.iter().map(|block| f(block)).collect();
            RealMatrix::block_diag(&parts.iter().collect::<Vec<_>>())
        };
        Self::from_parts(&part(Self::real), &part(Self::imag))
    }

    /// Number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Elements in row-major order.
    pub fn as_slice(&self) -> &[Complex<'p, S>] {
        &self.data
    }

    /// Iterates over elements in row-major order.
    pub fn iter(&self) -> std::slice::Iter<'_, Complex<'p, S>> {
        self.data.iter()
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns true if the matrix has no elements.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Returns the element values as an nalgebra matrix.
    pub fn value_matrix(&self) -> nalgebra::DMatrix<nalgebra::Complex<S>> {
        nalgebra::DMatrix::from_fn(self.rows, self.cols, |row, col| self[(row, col)].value())
    }

    /// Sets the values of a matrix of decision variables or parameters.
    ///
    /// # Panics
    ///
    /// Panics if the shapes differ, or an element isn't a decision variable or
    /// parameter.
    #[track_caller]
    pub fn set_value(&self, values: &nalgebra::DMatrix<nalgebra::Complex<S>>) {
        assert!(
            (self.rows, self.cols) == values.shape(),
            "matrix shape mismatch: {}×{} vs {}×{}",
            self.rows,
            self.cols,
            values.nrows(),
            values.ncols()
        );
        for (i, x) in self.data.iter().enumerate() {
            x.set_value(values[(i / self.cols, i % self.cols)]);
        }
    }

    /// Real parts of the elements.
    pub fn real(&self) -> RealMatrix<'p, S> {
        RealMatrix::from_fn(self.rows, self.cols, |row, col| self[(row, col)].re())
    }

    /// Imaginary parts of the elements.
    pub fn imag(&self) -> RealMatrix<'p, S> {
        RealMatrix::from_fn(self.rows, self.cols, |row, col| self[(row, col)].im())
    }

    /// Returns a copy of part of the matrix. Each range is a [`ViewRange`].
    ///
    /// # Panics
    ///
    /// Panics if a range is out of bounds.
    #[track_caller]
    pub fn submatrix(&self, rows: impl ViewRange + Clone, cols: impl ViewRange + Clone) -> Self {
        Self::from_parts(
            &self.real().view(rows.clone(), cols.clone()).to_matrix(),
            &self.imag().view(rows, cols).to_matrix(),
        )
    }

    /// Transpose, without conjugating the elements.
    pub fn transpose(&self) -> Self {
        Self::from_fn(self.cols, self.rows, |row, col| self[(col, row)])
    }

    /// Conjugates each element.
    pub fn conj(&self) -> Self {
        self.map(Complex::conj)
    }

    /// Conjugate transpose.
    pub fn adjoint(&self) -> Self {
        self.conj().transpose()
    }

    /// Sum of the elements.
    pub fn sum(&self) -> Complex<'p, S> {
        self.iter().copied().sum()
    }

    /// Sum of the diagonal elements.
    ///
    /// # Panics
    ///
    /// Panics if the matrix isn't square.
    #[track_caller]
    pub fn trace(&self) -> Complex<'p, S> {
        Complex::new(self.real().trace(), self.imag().trace())
    }

    /// Sum of the elements' squared magnitudes.
    pub fn squared_norm(&self) -> Real<'p, S> {
        self.real().squared_norm() + self.imag().squared_norm()
    }

    /// 2-norm of a vector or Frobenius norm of a matrix.
    ///
    /// The norm isn't differentiable at zero. For constraints and costs that
    /// can reach zero norm, use `squared_norm()`.
    pub fn norm(&self) -> Real<'p, S> {
        match self.data[..] {
            [x] => x.abs(),
            _ => self.squared_norm().sqrt(),
        }
    }

    /// Dot product with another row or column vector, which conjugates this
    /// one's elements.
    ///
    /// # Panics
    ///
    /// Panics if either operand isn't a vector or their lengths differ.
    #[track_caller]
    pub fn dot(&self, rhs: impl Into<Self>) -> Complex<'p, S> {
        // (a − bi)(c + di) = (ac + bd) + (ad − bc)i
        let rhs = rhs.into();
        let (a, b) = (self.real(), self.imag());
        let (c, d) = (rhs.real(), rhs.imag());
        Complex::new(a.dot(c.clone()) + b.dot(d.clone()), a.dot(d) - b.dot(c))
    }

    /// Applies `f` to each element.
    pub fn map(&self, mut f: impl FnMut(Complex<'p, S>) -> Complex<'p, S>) -> Self {
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|&x| f(x)).collect(),
        }
    }

    /// Applies `f` to each pair of corresponding elements.
    ///
    /// # Panics
    ///
    /// Panics if the shapes differ.
    #[track_caller]
    pub fn zip_map(
        &self,
        rhs: &Self,
        mut f: impl FnMut(Complex<'p, S>, Complex<'p, S>) -> Complex<'p, S>,
    ) -> Self {
        assert!(
            (self.rows, self.cols) == (rhs.rows, rhs.cols),
            "matrix shape mismatch: {}×{} vs {}×{}",
            self.rows,
            self.cols,
            rhs.rows,
            rhs.cols
        );
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self
                .data
                .iter()
                .zip(&rhs.data)
                .map(|(&a, &b)| f(a, b))
                .collect(),
        }
    }

    /// Elementwise product.
    ///
    /// # Panics
    ///
    /// Panics if the shapes differ.
    #[track_caller]
    pub fn component_mul(&self, rhs: &Self) -> Self {
        self.zip_map(rhs, |a, b| a * b)
    }

    /// Elementwise quotient.
    ///
    /// # Panics
    ///
    /// Panics if the shapes differ.
    #[track_caller]
    pub fn component_div(&self, rhs: &Self) -> Self {
        self.zip_map(rhs, |a, b| a / b)
    }

    /// Solves AX = B for X, where A is `self`.
    ///
    /// Matrices with more rows than columns give the least-squares solution.
    ///
    /// The recorded expressions keep pivoting choices made from the values when
    /// `solve()` is called, so they can lose accuracy if the values later change.
    ///
    /// # Panics
    ///
    /// Panics if A and B have different row counts, or A has fewer rows than
    /// columns.
    #[track_caller]
    pub fn solve(&self, b: impl Into<Self>) -> Self {
        // (Aᵣ + iAᵢ)(Xᵣ + iXᵢ) = Bᵣ + iBᵢ is the real system
        //
        //   [Aᵣ  −Aᵢ][Xᵣ] = [Bᵣ]
        //   [Aᵢ   Aᵣ][Xᵢ]   [Bᵢ]
        //
        // whose residual has the same norm as the complex one's
        let b = b.into();
        let x = self
            .real_form()
            .solve(RealMatrix::block(&[&[&b.real()], &[&b.imag()]]));
        Self::from_parts(
            &x.view(..self.cols, ..).to_matrix(),
            &x.view(self.cols.., ..).to_matrix(),
        )
    }

    /// Matrix exponential.
    ///
    /// It uses a (13, 13) Padé approximant without scaling, so it's meant for
    /// matrices with small norms, like continuous dynamics times a short timestep.
    ///
    /// # Panics
    ///
    /// Panics if the matrix isn't square.
    #[track_caller]
    pub fn exp(&self) -> Self {
        let exp = self.real_form().exp();
        Self::from_parts(
            &exp.view(..self.rows, ..self.cols).to_matrix(),
            &exp.view(self.rows.., ..self.cols).to_matrix(),
        )
    }

    /// Returns the real matrix \[Aᵣ, −Aᵢ; Aᵢ, Aᵣ\]. Its sums, products, and
    /// inverses are the real forms of the complex matrices' ones.
    fn real_form(&self) -> RealMatrix<'p, S> {
        let (re, im) = (self.real(), self.imag());
        RealMatrix::block(&[&[&re, &-&im], &[&im, &re]])
    }

    #[track_caller]
    fn matmul(&self, rhs: &Self) -> Self {
        let (a, b) = (self.real(), self.imag());
        let (c, d) = (rhs.real(), rhs.imag());
        Self::from_parts(&(&a * &c - &b * &d), &(&a * &d + &b * &c))
    }

    #[track_caller]
    fn elementwise(
        &self,
        rhs: &Self,
        f: impl Fn(&RealMatrix<'p, S>, &RealMatrix<'p, S>) -> RealMatrix<'p, S>,
    ) -> Self {
        Self::from_parts(&f(&self.real(), &rhs.real()), &f(&self.imag(), &rhs.imag()))
    }
}

impl<'a, 'p, S: Scalar> IntoIterator for &'a ComplexMatrix<'p, S> {
    type Item = &'a Complex<'p, S>;
    type IntoIter = std::slice::Iter<'a, Complex<'p, S>>;

    fn into_iter(self) -> Self::IntoIter {
        self.data.iter()
    }
}

impl<'p, S: Scalar> IntoIterator for ComplexMatrix<'p, S> {
    type Item = Complex<'p, S>;
    type IntoIter = std::vec::IntoIter<Complex<'p, S>>;

    fn into_iter(self) -> Self::IntoIter {
        self.data.into_iter()
    }
}

impl<'p, S: Scalar, T: Into<Complex<'p, S>>> FromIterator<T> for ComplexMatrix<'p, S> {
    /// Builds a column vector.
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let data: Vec<_> = iter.into_iter().map(Into::into).collect();
        Self {
            rows: data.len(),
            cols: 1,
            data,
        }
    }
}

impl<'p, S: Scalar> Index<usize> for ComplexMatrix<'p, S> {
    type Output = Complex<'p, S>;

    fn index(&self, index: usize) -> &Self::Output {
        &self.data[index]
    }
}

impl<S: Scalar> IndexMut<usize> for ComplexMatrix<'_, S> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.data[index]
    }
}

impl<'p, S: Scalar> Index<(usize, usize)> for ComplexMatrix<'p, S> {
    type Output = Complex<'p, S>;

    fn index(&self, (row, col): (usize, usize)) -> &Self::Output {
        assert!(row < self.rows && col < self.cols, "index out of bounds");
        &self.data[row * self.cols + col]
    }
}

impl<S: Scalar> IndexMut<(usize, usize)> for ComplexMatrix<'_, S> {
    fn index_mut(&mut self, (row, col): (usize, usize)) -> &mut Self::Output {
        assert!(row < self.rows && col < self.cols, "index out of bounds");
        &mut self.data[row * self.cols + col]
    }
}

impl<'p, S: Scalar, T: Into<Complex<'p, S>>, const R: usize, const C: usize> From<[[T; C]; R]>
    for ComplexMatrix<'p, S>
{
    /// Builds a matrix from rows.
    fn from(rows: [[T; C]; R]) -> Self {
        Self {
            rows: R,
            cols: C,
            data: rows.into_iter().flatten().map(Into::into).collect(),
        }
    }
}

impl<'p, S: Scalar> From<&RealMatrix<'p, S>> for ComplexMatrix<'p, S> {
    fn from(matrix: &RealMatrix<'p, S>) -> Self {
        Self::from_parts(matrix, &RealMatrix::zeros(matrix.rows(), matrix.cols()))
    }
}

impl<'p, S: Scalar> From<RealMatrix<'p, S>> for ComplexMatrix<'p, S> {
    fn from(matrix: RealMatrix<'p, S>) -> Self {
        (&matrix).into()
    }
}

impl<S, R, C, St> From<&nalgebra::Matrix<nalgebra::Complex<S>, R, C, St>> for ComplexMatrix<'_, S>
where
    S: Scalar,
    R: nalgebra::Dim,
    C: nalgebra::Dim,
    St: nalgebra::RawStorage<nalgebra::Complex<S>, R, C>,
{
    fn from(matrix: &nalgebra::Matrix<nalgebra::Complex<S>, R, C, St>) -> Self {
        Self::from_fn(matrix.nrows(), matrix.ncols(), |row, col| {
            matrix[(row, col)].into()
        })
    }
}

impl<'p, S: Scalar> Neg for &ComplexMatrix<'p, S> {
    type Output = ComplexMatrix<'p, S>;

    fn neg(self) -> ComplexMatrix<'p, S> {
        self.map(|x| -x)
    }
}

impl<'p, S: Scalar> Neg for ComplexMatrix<'p, S> {
    type Output = Self;

    fn neg(self) -> Self {
        -&self
    }
}

/// Implements `+`, `-`, and `*` between matrices by converting the operands to
/// `ComplexMatrix`. Each pair comes with its extra impl generics and where-clause
/// bounds.
macro_rules! matrix_ops {
    ($([$($g:tt)*] [$($b:tt)*] $Lhs:ty, $Rhs:ty;)*) => {$(
        impl<'p, S: Scalar, $($g)*> Add<$Rhs> for $Lhs where $($b)* {
            type Output = ComplexMatrix<'p, S>;

            #[track_caller]
            fn add(self, rhs: $Rhs) -> ComplexMatrix<'p, S> {
                ComplexMatrix::from(self).elementwise(&rhs.into(), |a, b| a + b)
            }
        }

        impl<'p, S: Scalar, $($g)*> Sub<$Rhs> for $Lhs where $($b)* {
            type Output = ComplexMatrix<'p, S>;

            #[track_caller]
            fn sub(self, rhs: $Rhs) -> ComplexMatrix<'p, S> {
                ComplexMatrix::from(self).elementwise(&rhs.into(), |a, b| a - b)
            }
        }

        impl<'p, S: Scalar, $($g)*> Mul<$Rhs> for $Lhs where $($b)* {
            type Output = ComplexMatrix<'p, S>;

            /// Matrix product.
            #[track_caller]
            fn mul(self, rhs: $Rhs) -> ComplexMatrix<'p, S> {
                ComplexMatrix::from(self).matmul(&rhs.into())
            }
        }
    )*};
}

impl<'p, S: Scalar> From<&ComplexMatrix<'p, S>> for ComplexMatrix<'p, S> {
    fn from(matrix: &ComplexMatrix<'p, S>) -> Self {
        matrix.clone()
    }
}

matrix_ops!(
    [] [] ComplexMatrix<'p, S>, ComplexMatrix<'p, S>;
    [] [] ComplexMatrix<'p, S>, &ComplexMatrix<'p, S>;
    [] [] &ComplexMatrix<'p, S>, ComplexMatrix<'p, S>;
    [] [] &ComplexMatrix<'p, S>, &ComplexMatrix<'p, S>;
    [] [] ComplexMatrix<'p, S>, RealMatrix<'p, S>;
    [] [] ComplexMatrix<'p, S>, &RealMatrix<'p, S>;
    [] [] &ComplexMatrix<'p, S>, RealMatrix<'p, S>;
    [] [] &ComplexMatrix<'p, S>, &RealMatrix<'p, S>;
    [] [] RealMatrix<'p, S>, ComplexMatrix<'p, S>;
    [] [] RealMatrix<'p, S>, &ComplexMatrix<'p, S>;
    [] [] &RealMatrix<'p, S>, ComplexMatrix<'p, S>;
    [] [] &RealMatrix<'p, S>, &ComplexMatrix<'p, S>;
);

matrix_ops!(
    [T, const R: usize, const C: usize] [T: Into<Complex<'p, S>>]
        ComplexMatrix<'p, S>, [[T; C]; R];
    [T, const R: usize, const C: usize] [T: Into<Complex<'p, S>>]
        &ComplexMatrix<'p, S>, [[T; C]; R];
    [T, const R: usize, const C: usize] [T: Into<Complex<'p, S>>]
        [[T; C]; R], ComplexMatrix<'p, S>;
    [T, const R: usize, const C: usize] [T: Into<Complex<'p, S>>]
        [[T; C]; R], &ComplexMatrix<'p, S>;
);

mod nalgebra_ops {
    use super::*;
    use nalgebra::{Dim, Matrix, RawStorage};

    matrix_ops!(
        [R: Dim, C: Dim, St: RawStorage<nalgebra::Complex<S>, R, C>] []
            ComplexMatrix<'p, S>, &Matrix<nalgebra::Complex<S>, R, C, St>;
        [R: Dim, C: Dim, St: RawStorage<nalgebra::Complex<S>, R, C>] []
            &ComplexMatrix<'p, S>, &Matrix<nalgebra::Complex<S>, R, C, St>;
        [R: Dim, C: Dim, St: RawStorage<nalgebra::Complex<S>, R, C>] []
            &Matrix<nalgebra::Complex<S>, R, C, St>, ComplexMatrix<'p, S>;
        [R: Dim, C: Dim, St: RawStorage<nalgebra::Complex<S>, R, C>] []
            &Matrix<nalgebra::Complex<S>, R, C, St>, &ComplexMatrix<'p, S>;
    );
}

/// Implements matrix-scalar and scalar-matrix `*` and matrix-scalar `/`.
macro_rules! scalar_ops {
    ($($Scalar:ty),*) => {$(
        scalar_ops!(@impl ComplexMatrix<'p, S>, $Scalar);
        scalar_ops!(@impl &ComplexMatrix<'p, S>, $Scalar);
    )*};
    (@impl $Matrix:ty, $Scalar:ty) => {
        impl<'p, S: Scalar> Mul<$Scalar> for $Matrix {
            type Output = ComplexMatrix<'p, S>;

            #[track_caller]
            fn mul(self, rhs: $Scalar) -> ComplexMatrix<'p, S> {
                self.map(|x| x * rhs)
            }
        }

        impl<'p, S: Scalar> Div<$Scalar> for $Matrix {
            type Output = ComplexMatrix<'p, S>;

            #[track_caller]
            fn div(self, rhs: $Scalar) -> ComplexMatrix<'p, S> {
                self.map(|x| x / rhs)
            }
        }
    };
}

scalar_ops!(Complex<'p, S>, Real<'p, S>, S, nalgebra::Complex<S>);

macro_rules! scalar_lhs_ops {
    ($($g:tt $S:ty: $($Scalar:ty),*;)*) => {
        $(scalar_lhs_ops!(@row $g $S: $($Scalar),*);)*
    };
    (@row $g:tt $S:ty: $($Scalar:ty),*) => {
        $(scalar_lhs_ops!(@impl $g $S, $Scalar);)*
    };
    (@impl [$($g:tt)*] $S:ty, $Scalar:ty) => {
        impl<'p, $($g)*> Mul<ComplexMatrix<'p, $S>> for $Scalar {
            type Output = ComplexMatrix<'p, $S>;

            #[track_caller]
            fn mul(self, rhs: ComplexMatrix<'p, $S>) -> ComplexMatrix<'p, $S> {
                rhs * self
            }
        }

        impl<'p, $($g)*> Mul<&ComplexMatrix<'p, $S>> for $Scalar {
            type Output = ComplexMatrix<'p, $S>;

            #[track_caller]
            fn mul(self, rhs: &ComplexMatrix<'p, $S>) -> ComplexMatrix<'p, $S> {
                rhs * self
            }
        }
    };
}

scalar_lhs_ops!(
    [S: Scalar] S: Complex<'p, S>, Real<'p, S>, nalgebra::Complex<S>;
    [] f32: f32;
    [] f64: f64;
);

macro_rules! assign_ops {
    ($($OpAssign:ident $op_assign:ident $Op:ident $op:ident),*) => {$(
        impl<'p, S: Scalar, R> $OpAssign<R> for ComplexMatrix<'p, S>
        where
            Self: $Op<R, Output = Self>,
        {
            #[track_caller]
            fn $op_assign(&mut self, rhs: R) {
                *self = $Op::$op(self.clone(), rhs);
            }
        }
    )*};
}

assign_ops!(
    AddAssign add_assign Add add,
    SubAssign sub_assign Sub sub,
    MulAssign mul_assign Mul mul,
    DivAssign div_assign Div div
);

/// Implements [`Equals`] per scalar type because generic impls could overlap with
/// a downstream crate's [`ConstraintOperand`](crate::ConstraintOperand) impls.
macro_rules! equals {
    ($($S:ty),*) => {$(
        equals!(@matrices $S:
            ComplexMatrix<'p, $S>, ComplexMatrix<'p, $S>;
            ComplexMatrix<'p, $S>, RealMatrix<'p, $S>;
            RealMatrix<'p, $S>, ComplexMatrix<'p, $S>;
            ComplexMatrix<'p, $S>, nalgebra::DMatrix<nalgebra::Complex<$S>>;
            nalgebra::DMatrix<nalgebra::Complex<$S>>, ComplexMatrix<'p, $S>;
        );
        equals!(@scalars $S:
            $S,
            Real<'p, $S>,
            Complex<'p, $S>,
            nalgebra::Complex<$S>
        );

        /// Constrains two matrices to be equal elementwise.
        impl<'p, T, const R: usize, const C: usize> Equals<'p, $S, [[T; C]; R]>
            for ComplexMatrix<'p, $S>
        where
            T: Copy + Into<Complex<'p, $S>>,
        {
            #[track_caller]
            fn equals(&self, rhs: &[[T; C]; R]) -> EqualityConstraints<'p, $S> {
                self.equals(&Self::from(*rhs))
            }
        }
    )*};
    (@matrices $S:ty: $($Lhs:ty, $Rhs:ty;)*) => {$(
        /// Constrains two matrices to be equal elementwise.
        impl<'p> Equals<'p, $S, $Rhs> for $Lhs {
            #[track_caller]
            fn equals(&self, rhs: &$Rhs) -> EqualityConstraints<'p, $S> {
                let difference = ComplexMatrix::from(self) - ComplexMatrix::from(rhs);
                EqualityConstraints::new(
                    difference.iter().flat_map(|x| [x.re(), x.im()]).collect(),
                )
            }
        }
    )*};
    (@scalars $S:ty: $($Scalar:ty),*) => {$(
        /// Constrains every element of a matrix to equal a scalar.
        impl<'p> Equals<'p, $S, $Scalar> for ComplexMatrix<'p, $S> {
            #[track_caller]
            fn equals(&self, rhs: &$Scalar) -> EqualityConstraints<'p, $S> {
                self.equals(&Self::from_element(self.rows, self.cols, *rhs))
            }
        }

        /// Constrains every element of a matrix to equal a scalar.
        impl<'p> Equals<'p, $S, ComplexMatrix<'p, $S>> for $Scalar {
            #[track_caller]
            fn equals(&self, rhs: &ComplexMatrix<'p, $S>) -> EqualityConstraints<'p, $S> {
                rhs.equals(self)
            }
        }
    )*};
}

equals!(f32, f64);
