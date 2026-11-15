// Copyright (c) Sleipnir contributors

//! Finds the 2D subspace of ℝ⁴ that best fits a set of samples, some of which
//! are outliers.
//!
//! Four sensors measure a system driven by two independent sources, so
//! noise-free readings lie in a 2D subspace. The cost depends only on the
//! subspace, not on the basis that represents it, so the subspace is a decision
//! variable on a user-defined Grassmann manifold that steps only in directions
//! that change the subspace.

// Greek identifiers match the math
#![allow(mixed_script_confusables, confusable_idents)]

use sleipnir::nalgebra::{DMatrix, DVector, SMatrix};
use sleipnir::{Manifold, Options, Problem, RealMatrix, cauchy_loss};

/// The k-dimensional subspaces of ℝⁿ. Variables start at the span of the first k
/// standard basis vectors.
///
/// A point is an n × n orthogonal matrix Q whose first k columns span the
/// subspace. A step p holds the entries of a (n − k) × k matrix K in column-major
/// order and rotates Q by the skew-symmetric matrix
///
/// ```text
/// S = [0  −Kᵀ]
///     [K   0 ]
/// ```
///
/// which mixes the subspace with its complement. Rotations within the subspace
/// or within its complement don't change the subspace, so steps omit them.
struct GrassmannManifold {
    n: usize,
    k: usize,
}

impl GrassmannManifold {
    /// Returns S for a step p.
    fn skew(&self, p: &DVector<f64>) -> DMatrix<f64> {
        let &Self { n, k } = self;
        let k_block = DMatrix::from_column_slice(n - k, k, p.as_slice());
        let mut s = DMatrix::zeros(n, n);
        s.view_mut((k, 0), (n - k, k)).copy_from(&k_block);
        s.view_mut((0, k), (k, n - k))
            .copy_from(&-k_block.transpose());
        s
    }
}

impl Manifold<f64> for GrassmannManifold {
    fn initial_value(&self) -> DMatrix<f64> {
        DMatrix::identity(self.n, self.n)
    }

    fn tangent_size(&self) -> usize {
        self.k * (self.n - self.k)
    }

    fn projection(&self, m: &DMatrix<f64>) -> DMatrix<f64> {
        // The nearest orthogonal matrix to M = UΣVᵀ is UVᵀ
        let svd = m.clone().svd(true, true);
        svd.u.unwrap() * svd.v_t.unwrap()
    }

    fn retraction(&self, q: &DMatrix<f64>, α: f64, p: &DVector<f64>) -> DMatrix<f64> {
        // Q exp(αS), which rotates the subspace toward its complement by angles
        // equal to K's singular values
        q * (α * self.skew(p)).exp()
    }

    fn log(&self, q: &DMatrix<f64>, q_prime: &DMatrix<f64>) -> DVector<f64> {
        // Let X and X⊥ be the first k and last n − k columns of Q, and X' be the
        // first k columns of Q' = Q exp(S). With the SVD K = UΣVᵀ, the first k
        // columns of exp(S) give
        //
        //   A = XᵀX' = V cos(Σ)Vᵀ + I − VVᵀ
        //   B = X⊥ᵀX' = U sin(Σ)Vᵀ
        //   BA⁻¹ = U tan(Σ)Vᵀ
        //
        // BA⁻¹ doesn't depend on which basis of the subspace X' is, so its SVD
        // UΛVᵀ gives K = U atan(Λ)Vᵀ.
        let x_prime = q_prime.columns(0, self.k);
        let a = q.columns(0, self.k).transpose() * x_prime;
        let b = q.columns(self.k, self.n - self.k).transpose() * x_prime;
        let ba_inv = a
            .transpose()
            .lu()
            .solve(&b.transpose())
            .unwrap()
            .transpose();
        let mut svd = ba_inv.svd(true, true);
        svd.singular_values.apply(|λ| *λ = λ.atan());
        let k = svd.recompose().unwrap();
        DVector::from_column_slice(k.as_slice())
    }

    fn retraction_taylor<'p>(
        &self,
        q: &RealMatrix<'p, f64>,
        p: &RealMatrix<'p, f64>,
    ) -> RealMatrix<'p, f64> {
        // R_Q(p) = Q exp(S), where exp(S) = I + S + S²/2 + O(‖p‖³)
        let &Self { n, k } = self;
        let k_block = RealMatrix::from_fn(n - k, k, |row, col| p[col * (n - k) + row]);
        let s = RealMatrix::block(&[
            &[&RealMatrix::zeros(k, k), &-k_block.transpose()],
            &[&k_block, &RealMatrix::zeros(n - k, n - k)],
        ]);
        q + q * &s + q * &s * &s / 2.0
    }
}

fn main() {
    // Sensor readings. The first 16 lie near the subspace spanned by the columns
    // of
    //
    //   [−0.0018   0.2527]
    //   [ 0.6703  −0.2901]
    //   [ 0.7256   0.0715]
    //   [−0.1554  −0.9202]
    //
    // with 0.01 of noise per reading. The last 4 are outliers.
    //
    // Principal component analysis of every reading finds a subspace 17° from
    // the true one, because the outliers pull it toward them. This fit finds
    // one within 0.7°.
    let readings = [
        [0.15, 0.49, 0.78, -0.69],
        [0.23, -0.12, 0.25, -0.94],
        [-0.16, -0.19, -0.46, 0.73],
        [-0.24, 0.42, 0.09, 0.81],
        [-0.0, -0.64, -0.67, 0.13],
        [0.22, -0.3, 0.0, -0.75],
        [-0.01, 0.16, 0.19, -0.05],
        [-0.12, 0.14, -0.04, 0.46],
        [-0.14, -0.48, -0.76, 0.72],
        [-0.15, 0.43, 0.22, 0.49],
        [-0.25, 0.12, -0.25, 0.95],
        [-0.17, 0.64, 0.44, 0.53],
        [0.2, -0.55, -0.28, -0.64],
        [0.16, -0.19, 0.05, -0.64],
        [0.14, 0.04, 0.23, -0.49],
        [0.03, -0.57, -0.59, 0.06],
        [-0.7, 0.87, -0.99, 0.51],
        [0.62, -0.73, -0.16, 0.63],
        [-0.97, 0.26, 0.59, 0.03],
        [0.45, -0.55, -0.6, -0.27],
    ];

    let problem: Problem = Problem::new();
    let q = problem.manifold_decision_variable(GrassmannManifold { n: 4, k: 2 });

    // Start from principal component analysis. The left singular vectors of the
    // matrix whose columns are the readings are orthogonal and sorted by singular
    // value, so the first two span its subspace.
    let svd = SMatrix::<f64, 4, 20>::from(readings).svd(true, false);
    let u = svd.u.unwrap();
    q.set_value(&DMatrix::from_column_slice(4, 4, u.as_slice()));

    // The first two columns of Q are the subspace's basis
    let x = q.expression().view(.., ..2).to_matrix();

    // Cauchy loss of each reading's distance from the subspace, ‖y − XXᵀy‖.
    // Readings much farther than c from the subspace barely affect the cost, so
    // the outliers don't pull the fit toward them.
    let c = 0.05;
    problem.minimize(
        readings
            .iter()
            .map(|reading| {
                let y = reading.map(|y| [y]);
                let r = y - &x * (x.transpose() * y);
                cauchy_loss(r.squared_norm(), c)
            })
            .sum(),
    );

    problem
        .solve(&Options {
            diagnostics: true,
            ..Default::default()
        })
        .unwrap();

    println!("basis =");
    for row in q.value().row_iter() {
        println!("  {:8.4} {:8.4}", row[0], row[1]);
    }
}
