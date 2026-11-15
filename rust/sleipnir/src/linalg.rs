// Copyright (c) Sleipnir contributors

use crate::{Real, RealMatrix, Scalar};

impl<'p, S: Scalar> RealMatrix<'p, S> {
    /// Solves AX = B for X, where A is `self`.
    ///
    /// Square matrices up to 4×4 use the closed-form inverse adj(A)/det(A).
    /// Larger square matrices use LU with partial pivoting, and matrices with
    /// more rows than columns use Householder QR, which gives the least-squares
    /// solution.
    ///
    /// LU chooses its pivots and QR its reflections' signs from the values when
    /// `solve()` is called. The recorded expressions keep those choices, so
    /// they can lose accuracy if the values later change.
    ///
    /// ```
    /// use sleipnir::RealMatrix;
    ///
    /// let a = RealMatrix::<f64>::from([[2.0, 1.0], [1.0, 3.0]]);
    /// let x = a.solve([[3.0], [5.0]]);
    /// for (x, expected) in x.values().into_iter().zip([0.8, 1.4]) {
    ///     assert!((x - expected).abs() < 1e-12);
    /// }
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if A and B have different row counts, or A has fewer rows than
    /// columns.
    #[track_caller]
    pub fn solve(&self, b: impl Into<RealMatrix<'p, S>>) -> RealMatrix<'p, S> {
        let b = b.into();
        let (m, n) = (self.rows(), self.cols());
        assert!(
            m == b.rows(),
            "solve needs A and B to have the same number of rows, got {m}×{n} and {}×{}",
            b.rows(),
            b.cols()
        );
        assert!(
            m >= n,
            "solve needs A to have at least as many rows as columns, got {m}×{n}"
        );

        match n {
            0 => RealMatrix::zeros(0, b.cols()),
            1 if m == 1 => b.map(|x| x / self[0]),
            2..=4 if m == n => {
                let adj = adjugate(self);
                let det: Real<'p, S> = (0..n).map(|j| self[(0, j)] * adj[(j, 0)]).sum();
                &(&adj / det) * &b
            }
            _ if m == n => lu_solve(self, &b),
            _ => householder_solve(self, &b),
        }
    }

    /// Matrix exponential.
    ///
    /// It uses a (13, 13) Padé approximant without scaling, so it's meant for
    /// matrices with small norms, like continuous dynamics times a short timestep.
    ///
    /// ```
    /// use sleipnir::RealMatrix;
    ///
    /// // exp([0, 1; 0, 0]) = [1, 1; 0, 1]
    /// let a = RealMatrix::<f64>::from([[0.0, 1.0], [0.0, 0.0]]);
    /// for (x, expected) in a.exp().values().into_iter().zip([1.0, 1.0, 0.0, 1.0]) {
    ///     assert!((x - expected).abs() < 1e-12);
    /// }
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if the matrix isn't square.
    #[track_caller]
    pub fn exp(&self) -> Self {
        let n = self.rows();
        assert!(
            n == self.cols(),
            "exp needs a square matrix, got {n}×{}",
            self.cols()
        );

        // The numerator P and denominator Q have the coefficients
        //
        //   pₖ = (26 − k)! 13!/(26! k! (13 − k)!)
        //   qₖ = (−1)ᵏpₖ
        //
        // The even and odd terms E and O of P give P = E + O and Q = E − O.
        let mut even = Self::identity(n);
        let mut odd = Self::zeros(n, n);
        let mut power = Self::identity(n);
        let mut coeff = 1.0;
        for k in 1..=13 {
            power = if k == 1 { self.clone() } else { power * self };
            coeff *= (14 - k) as f64 / ((27 - k) * k) as f64;
            let term = &power * S::from_f64(coeff);
            if k % 2 == 0 {
                even += term;
            } else {
                odd += term;
            }
        }
        (&even - &odd).solve(&even + &odd)
    }
}

type Rows<'p, S> = Vec<Vec<Real<'p, S>>>;

fn to_rows<'p, S: Scalar>(m: &RealMatrix<'p, S>) -> Rows<'p, S> {
    (0..m.rows())
        .map(|row| (0..m.cols()).map(|col| m[(row, col)]).collect())
        .collect()
}

/// Determinant by Laplace expansion along the first row.
fn determinant<'p, S: Scalar>(a: &Rows<'p, S>) -> Real<'p, S> {
    match a.len() {
        1 => a[0][0],
        2 => a[0][0] * a[1][1] - a[0][1] * a[1][0],
        n => (0..n)
            .map(|j| {
                let term = a[0][j] * determinant(&minor(a, 0, j));
                if j % 2 == 0 { term } else { -term }
            })
            .sum(),
    }
}

/// Matrix without row `row` and column `col`.
fn minor<'p, S: Scalar>(a: &Rows<'p, S>, row: usize, col: usize) -> Rows<'p, S> {
    a.iter()
        .enumerate()
        .filter(|&(i, _)| i != row)
        .map(|(_, r)| {
            r.iter()
                .enumerate()
                .filter(|&(j, _)| j != col)
                .map(|(_, &x)| x)
                .collect()
        })
        .collect()
}

/// Adjugate (transposed cofactor matrix) of a square matrix.
fn adjugate<'p, S: Scalar>(a: &RealMatrix<'p, S>) -> RealMatrix<'p, S> {
    let rows = to_rows(a);
    RealMatrix::from_fn(a.rows(), a.cols(), |row, col| {
        let cofactor = determinant(&minor(&rows, col, row));
        if (row + col) % 2 == 0 {
            cofactor
        } else {
            -cofactor
        }
    })
}

/// Solves AX = B in the least-squares sense with Householder QR.
fn householder_solve<'p, S: Scalar>(
    a: &RealMatrix<'p, S>,
    b: &RealMatrix<'p, S>,
) -> RealMatrix<'p, S> {
    let (m, n, p) = (a.rows(), a.cols(), b.cols());
    let mut r = to_rows(a);
    let mut qtb = to_rows(b);

    for k in 0..n {
        // Reflect x = R[k.., k] onto αe₁ with v = x − αe₁, choosing the sign
        // of α opposite x₀ to avoid cancellation
        let norm = (k..m)
            .map(|i| r[i][k] * r[i][k])
            .sum::<Real<'p, S>>()
            .sqrt();
        let x0 = r[k][k];
        let alpha = if x0.value() >= S::ZERO { -norm } else { norm };
        let mut v: Vec<_> = (k..m).map(|i| r[i][k]).collect();
        v[0] = x0 - alpha;
        let vtv: Real<'p, S> = v.iter().map(|&vi| vi * vi).sum();
        if vtv.value() == S::ZERO {
            // The column below the diagonal is already zero
            continue;
        }

        // Apply H = I − 2vvᵀ/(vᵀv) to the remaining columns of R and to QᵀB
        let two = S::ONE + S::ONE;
        let reflect = |column: &mut [Real<'p, S>]| {
            let dot: Real<'p, S> = v.iter().zip(&*column).map(|(&vi, &xi)| vi * xi).sum();
            let scale = dot * two / vtv;
            for (x, &vi) in column.iter_mut().zip(&v) {
                *x -= scale * vi;
            }
        };
        for j in k + 1..n {
            let mut column: Vec<_> = (k..m).map(|i| r[i][j]).collect();
            reflect(&mut column);
            for (i, x) in (k..m).zip(column) {
                r[i][j] = x;
            }
        }
        for j in 0..p {
            let mut column: Vec<_> = (k..m).map(|i| qtb[i][j]).collect();
            reflect(&mut column);
            for (i, x) in (k..m).zip(column) {
                qtb[i][j] = x;
            }
        }
        r[k][k] = alpha;
        for row in r.iter_mut().skip(k + 1) {
            row[k] = S::ZERO.into();
        }
    }

    back_substitute(&r, &qtb)
}

/// Solves AX = B for square A with partially pivoted LU.
fn lu_solve<'p, S: Scalar>(a: &RealMatrix<'p, S>, b: &RealMatrix<'p, S>) -> RealMatrix<'p, S> {
    let n = a.rows();
    let mut u = to_rows(a);
    let mut y = to_rows(b);

    for k in 0..n {
        // Pivot on the largest magnitude in the column
        let mut pivot = k;
        for i in k + 1..n {
            if u[i][k].value().abs() > u[pivot][k].value().abs() {
                pivot = i;
            }
        }
        u.swap(k, pivot);
        y.swap(k, pivot);

        for i in k + 1..n {
            let factor = u[i][k] / u[k][k];
            for j in k + 1..n {
                let term = factor * u[k][j];
                u[i][j] -= term;
            }
            for j in 0..b.cols() {
                let term = factor * y[k][j];
                y[i][j] -= term;
            }
        }
    }

    back_substitute(&u, &y)
}

/// Solves UX = B for X, where U is the upper triangle of the first rows of
/// `u`. Elements below the diagonal are ignored.
fn back_substitute<'p, S: Scalar>(u: &Rows<'p, S>, b: &Rows<'p, S>) -> RealMatrix<'p, S> {
    let (n, p) = (u[0].len(), b[0].len());
    let mut x: Rows<'p, S> = vec![vec![S::ZERO.into(); p]; n];
    for j in (0..n).rev() {
        for c in 0..p {
            let rhs = (j + 1..n).fold(b[j][c], |sum, l| sum - u[j][l] * x[l][c]);
            x[j][c] = rhs / u[j][j];
        }
    }
    RealMatrix::from_fn(n, p, |row, col| x[row][col])
}
