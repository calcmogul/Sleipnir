// Copyright (c) Sleipnir contributors

#![allow(mixed_script_confusables, confusable_idents)]

use std::ops::ControlFlow;
use std::panic::{self, AssertUnwindSafe};

use sleipnir::nalgebra::{DMatrix, DVector};
use sleipnir::{
    ExpressionType, Manifold, Options, Problem, RealMatrix, SO2Manifold, SO3Manifold, SolveStatus,
    SphereManifold,
};

/// 2D rotations, stored as 2×2 rotation matrices.
///
/// The retraction is R_R(p) = R [cos p, −sin p; sin p, cos p].
struct RotationMatrix2Manifold;

fn rotation(θ: f64) -> DMatrix<f64> {
    DMatrix::from_row_slice(2, 2, &[θ.cos(), -θ.sin(), θ.sin(), θ.cos()])
}

impl Manifold<f64> for RotationMatrix2Manifold {
    fn initial_value(&self) -> DMatrix<f64> {
        DMatrix::identity(2, 2)
    }

    fn tangent_size(&self) -> usize {
        1
    }

    fn projection(&self, m: &DMatrix<f64>) -> DMatrix<f64> {
        // The nearest rotation to M has angle atan2(M₁₀ − M₀₁, M₀₀ + M₁₁)
        rotation((m[(1, 0)] - m[(0, 1)]).atan2(m[(0, 0)] + m[(1, 1)]))
    }

    fn retraction(&self, r: &DMatrix<f64>, α: f64, p: &DVector<f64>) -> DMatrix<f64> {
        r * rotation(α * p[0])
    }

    fn log(&self, r: &DMatrix<f64>, s: &DMatrix<f64>) -> DVector<f64> {
        let relative = r.transpose() * s;
        DVector::from_element(1, relative[(1, 0)].atan2(relative[(0, 0)]))
    }

    fn retraction_taylor<'p>(
        &self,
        r: &RealMatrix<'p, f64>,
        p: &RealMatrix<'p, f64>,
    ) -> RealMatrix<'p, f64> {
        // cos p = 1 − p²/2 + O(p⁴) and sin p = p + O(p³)
        let (cos, sin) = (1.0 - p[0] * p[0] / 2.0, p[0]);
        r * [[cos, -sin], [sin, cos]]
    }
}

fn max_error(a: &DMatrix<f64>, b: &DMatrix<f64>) -> f64 {
    (a - b).amax()
}

/// Checks the contracts between a manifold's operations at the projection of `x`.
#[track_caller]
fn check_manifold(manifold: &dyn Manifold<f64>, x: &DMatrix<f64>, direction: &[f64]) {
    let x = manifold.projection(x);
    let n = manifold.tangent_size();
    let zero = DVector::zeros(n);
    let direction = DVector::from_column_slice(direction);

    assert!(max_error(&manifold.retraction(&x, 1.0, &zero), &x) < 1e-14);
    assert!(manifold.log(&x, &x).amax() < 1e-14);

    // The log is the retraction's inverse, and the retraction stays on the
    // manifold
    for scale in [1e-9, 1e-3, 0.3, 1.0] {
        let p = &direction * scale;
        let y = manifold.retraction(&x, 1.0, &p);
        assert!((manifold.log(&x, &y) - &p).amax() < 1e-13);
        assert!(max_error(&manifold.projection(&y), &y) < 1e-14);
        let half_step = manifold.retraction(&x, 0.5, &(&p * 2.0));
        assert!(max_error(&half_step, &y) < 1e-14);
    }

    // The Taylor polynomial's error is third-order
    let taylor_error = |h: f64| {
        let p = &direction * h;
        let taylor = manifold.retraction_taylor(&(&x).into(), &(&p).into());
        max_error(&taylor.value_matrix(), &manifold.retraction(&x, 1.0, &p))
    };
    let order = (taylor_error(1e-2) / taylor_error(5e-3)).log2();
    assert!(order > 2.5, "Taylor polynomial's error has order {order}");
}

#[test]
fn manifold_operations() {
    let column = |x: &[f64]| DMatrix::from_column_slice(x.len(), 1, x);
    check_manifold(&SO2Manifold, &column(&[0.3, -2.0]), &[0.9]);
    check_manifold(
        &SO3Manifold,
        &column(&[0.5, -0.4, 0.3, 1.0]),
        &[0.3, -0.9, 0.5],
    );
    check_manifold(&SphereManifold::new(2), &column(&[-1.0, 0.1]), &[0.9]);
    check_manifold(
        &SphereManifold::new(3),
        &column(&[0.0, -2.0, 1.0]),
        &[0.3, -0.9],
    );
    check_manifold(
        &SphereManifold::new(4),
        &column(&[-0.5, 0.4, 0.3, 1.0]),
        &[0.3, -0.9, 0.5],
    );
    check_manifold(&RotationMatrix2Manifold, &rotation(0.3), &[0.9]);
}

#[test]
fn point_set_registration() {
    // The true angle is near π, and the initial guess is on the other side of
    // ±π, where an angle decision variable would have to wrap
    let r_true = rotation(2.8);
    let t_true = DVector::from_column_slice(&[1.0, -0.5]);

    let problem: Problem = Problem::new();
    // Interleave ordinary decision variables with the manifold's
    let t0 = problem.real_decision_variable();
    let r = problem.manifold_decision_variable(RotationMatrix2Manifold);
    let t1 = problem.real_decision_variable();
    r.set_value(&rotation(-2.8));
    assert_eq!((r.rows(), r.cols()), (2, 2));
    assert_eq!(problem.decision_variables().len(), 6);

    let t = RealMatrix::from([[t0], [t1]]);
    problem.minimize(
        [[1.0, 0.0], [0.0, 2.0], [-1.0, -1.0], [2.0, 1.0]]
            .iter()
            .map(|p| {
                let p = DVector::from_column_slice(p);
                let measured = &r_true * &p + &t_true;
                (r.expression() * &p + &t - &measured).squared_norm()
            })
            .sum(),
    );
    assert_eq!(problem.equality_constraint_type(), ExpressionType::None);

    // Each iterate is a rotation matrix, stored in column-major order
    let mut iterations = 0;
    let status = problem.solve_with_callback(&Options::default(), |info| {
        let r = DMatrix::from_column_slice(2, 2, &info.x[1..5]);
        assert!(max_error(&(r.transpose() * r), &DMatrix::identity(2, 2)) < 1e-14);
        iterations += 1;
        ControlFlow::Continue(())
    });
    assert_eq!(status, Ok(SolveStatus::Success));
    assert!(iterations > 1);

    assert!(max_error(&r.value(), &r_true) < 1e-6);
    assert!((t.value_matrix() - t_true).amax() < 1e-6);
}

#[test]
fn manifold_parameter() {
    let problem: Problem = Problem::new();
    let r = problem.manifold_parameter(RotationMatrix2Manifold, &rotation(0.5));
    let x = problem.real_decision_variable_matrix(2, 1);

    // Find the rotated e₀
    problem.minimize((&x - r.expression() * [[1.0], [0.0]]).squared_norm());

    for θ in [0.5_f64, -1.0] {
        // set_value() projects a scaled rotation onto the rotation
        r.set_value(&(rotation(θ) * 2.0));
        assert!(max_error(&r.value(), &rotation(θ)) < 1e-14);

        assert_eq!(problem.solve(&Options::default()), Ok(SolveStatus::Success));
        assert!((x[0].value() - θ.cos()).abs() < 1e-6);
        assert!((x[1].value() - θ.sin()).abs() < 1e-6);
    }
}

#[test]
fn resolve_after_adding_variables() {
    let problem: Problem = Problem::new();
    let a = problem.unit_vector_decision_variable(3);
    problem.minimize(-a[2]);
    problem.solve(&Options::default()).unwrap();
    assert!((a[2].value() - 1.0).abs() < 1e-6);

    let b = problem.unit_vector_decision_variable(2);
    problem.minimize(-a[1] - b[1]);
    problem.solve(&Options::default()).unwrap();
    assert!((a[1].value() - 1.0).abs() < 1e-6);
    assert!((b[1].value() - 1.0).abs() < 1e-6);
}

/// Manifold whose retraction panics.
struct PanickingManifold;

impl Manifold<f64> for PanickingManifold {
    fn initial_value(&self) -> DMatrix<f64> {
        DMatrix::zeros(1, 1)
    }

    fn tangent_size(&self) -> usize {
        1
    }

    fn projection(&self, m: &DMatrix<f64>) -> DMatrix<f64> {
        m.clone()
    }

    fn retraction(&self, _x: &DMatrix<f64>, _α: f64, _p: &DVector<f64>) -> DMatrix<f64> {
        panic!("retraction failed");
    }

    fn log(&self, x: &DMatrix<f64>, y: &DMatrix<f64>) -> DVector<f64> {
        DVector::from_element(1, y[0] - x[0])
    }

    fn retraction_taylor<'p>(
        &self,
        x: &RealMatrix<'p, f64>,
        p: &RealMatrix<'p, f64>,
    ) -> RealMatrix<'p, f64> {
        x + p
    }
}

#[test]
fn panic_in_manifold_propagates() {
    let problem: Problem = Problem::new();
    let x = problem.manifold_decision_variable(PanickingManifold);
    problem.minimize((x.expression()[0] - 1.0).powf(2.0));

    // The problem is still usable afterward
    for _ in 0..2 {
        let payload = panic::catch_unwind(AssertUnwindSafe(|| {
            let _ = problem.solve(&Options::default());
        }))
        .unwrap_err();
        assert_eq!(payload.downcast_ref(), Some(&"retraction failed"));
    }
}

/// Manifold with no degrees of freedom.
struct Empty;

impl Manifold<f64> for Empty {
    fn initial_value(&self) -> DMatrix<f64> {
        DMatrix::zeros(1, 1)
    }

    fn tangent_size(&self) -> usize {
        0
    }

    fn projection(&self, m: &DMatrix<f64>) -> DMatrix<f64> {
        m.clone()
    }

    fn retraction(&self, x: &DMatrix<f64>, _α: f64, _p: &DVector<f64>) -> DMatrix<f64> {
        x.clone()
    }

    fn log(&self, _x: &DMatrix<f64>, _y: &DMatrix<f64>) -> DVector<f64> {
        DVector::zeros(0)
    }

    fn retraction_taylor<'p>(
        &self,
        x: &RealMatrix<'p, f64>,
        _p: &RealMatrix<'p, f64>,
    ) -> RealMatrix<'p, f64> {
        x.clone()
    }
}

#[test]
#[should_panic(expected = "tangent size must be at least one")]
fn zero_tangent_size_panics() {
    let problem: Problem = Problem::new();
    problem.manifold_decision_variable(Empty);
}
