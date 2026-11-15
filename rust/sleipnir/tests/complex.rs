// Copyright (c) Sleipnir contributors

use sleipnir::nalgebra::{Complex as C, DMatrix};
use sleipnir::{
    Complex, ComplexMatrix, Condition, ExpressionType, Gradient, Options, Problem, Real,
    RealMatrix, SolveStatus, complex_if_else, constrain,
};

const TOLERANCE: f64 = 1e-12;

#[track_caller]
fn assert_near(actual: C<f64>, expected: C<f64>) {
    assert!(
        (actual - expected).norm() <= TOLERANCE,
        "{actual} isn't within {TOLERANCE} of {expected}"
    );
}

#[track_caller]
fn assert_matrix_near(actual: &ComplexMatrix<f64>, expected: &DMatrix<C<f64>>) {
    let actual = actual.value_matrix();
    assert_eq!(actual.shape(), expected.shape());
    for (&a, &b) in actual.iter().zip(expected) {
        assert_near(a, b);
    }
}

#[test]
fn values() {
    let problem: Problem = Problem::new();
    let z = problem.complex_decision_variable();
    assert_eq!(z.value(), C::new(0.0, 0.0));
    z.set_value(C::new(1.0, 2.0));
    assert_eq!(z.value(), C::new(1.0, 2.0));

    let p = problem.complex_parameter(C::new(3.0, 4.0));
    assert_eq!(p.value(), C::new(3.0, 4.0));
    assert_eq!(p.expression_type(), ExpressionType::Parameter);
    assert_eq!(z.expression_type(), ExpressionType::Linear);
    assert_eq!((z * z).expression_type(), ExpressionType::Quadratic);

    assert_eq!(Complex::from(Real::from(2.0)).value(), C::new(2.0, 0.0));
}

#[test]
fn arithmetic() {
    let problem: Problem = Problem::new();
    let (a, b) = (C::new(1.0, 2.0), C::new(-3.0, 0.5));
    let x = problem.complex_decision_variable();
    let y = problem.complex_decision_variable();
    x.set_value(a);
    y.set_value(b);

    assert_near((x + y).value(), a + b);
    assert_near((x - y).value(), a - b);
    assert_near((x * y).value(), a * b);
    assert_near((x / y).value(), a / b);
    assert_near((-x).value(), -a);

    assert_near((x + b).value(), a + b);
    assert_near((b - x).value(), b - a);
    assert_near((x * b).value(), a * b);
    assert_near((x / b).value(), a / b);
    assert_near((b / x).value(), b / a);

    assert_near((x * 2.0).value(), a * 2.0);
    assert_near((x / 2.0).value(), a / 2.0);
    assert_near((2.0 - x).value(), C::new(2.0, 0.0) - a);
    assert_near((2.0 / x).value(), C::new(2.0, 0.0) / a);

    let r = problem.real_parameter(4.0);
    assert_near((r * x).value(), a * 4.0);
    assert_near((x / r).value(), a / 4.0);
    assert_near((r / a).value(), C::new(4.0, 0.0) / a);
    assert_near((a / r).value(), a / 4.0);

    let mut z = x;
    z += y;
    z *= 2.0;
    z -= r;
    z /= y;
    assert_near(z.value(), ((a + b) * 2.0 - 4.0) / b);
}

#[test]
fn math_functions() {
    let problem: Problem = Problem::new();
    let x = problem.complex_decision_variable();
    for a in [
        C::new(0.3, 0.4),
        C::new(-0.5, 0.2),
        C::new(0.7, -1.2),
        C::new(-1.1, -0.6),
    ] {
        x.set_value(a);
        assert!((x.abs().value() - a.norm()).abs() < TOLERANCE);
        assert!((x.arg().value() - a.arg()).abs() < TOLERANCE);
        assert_near(x.conj().value(), a.conj());
        assert_near(x.acos().value(), a.acos());
        assert_near(x.asin().value(), a.asin());
        assert_near(x.atan().value(), a.atan());
        assert_near(x.cos().value(), a.cos());
        assert_near(x.cosh().value(), a.cosh());
        assert_near(x.exp().value(), a.exp());
        assert_near(x.ln().value(), a.ln());
        assert_near(x.log10().value(), a.log10());
        assert_near(x.sin().value(), a.sin());
        assert_near(x.sinh().value(), a.sinh());
        assert_near(x.sqrt().value(), a.sqrt());
        assert_near(x.tan().value(), a.tan());
        assert_near(x.tanh().value(), a.tanh());
        assert_near(x.pow(C::new(0.5, 2.0)).value(), a.powc(C::new(0.5, 2.0)));
        for n in [0, 1, 2, 5, -3] {
            assert_near(x.powi(n).value(), a.powi(n));
        }
    }
    assert_near(
        Complex::from_polar(2.0, 0.5).value(),
        C::from_polar(2.0, 0.5),
    );
}

#[test]
fn gradient() {
    // ∇(a² + b²) = 2(a, b)
    let problem: Problem = Problem::new();
    let z = problem.complex_decision_variable();
    z.set_value(C::new(3.0, 4.0));
    let magnitude_sq = (z * z.conj()).re();
    let g = Gradient::new(magnitude_sq, [[z.re()], [z.im()]]);
    let g = DMatrix::from(&g.value());
    assert_eq!(g.as_slice(), [6.0, 8.0]);
}

#[test]
fn if_else() {
    let problem: Problem = Problem::new();
    let x = problem.real_decision_variable();
    let z = complex_if_else(Condition::Less, x, 1.0, C::new(1.0, 2.0), 3.0);
    assert_eq!(z.value(), C::new(1.0, 2.0));
    problem.set_initial(x, 2.0);
    assert_eq!(z.value(), C::new(3.0, 0.0));
}

#[test]
fn equality_constraints() {
    let problem: Problem = Problem::new();
    let z = problem.complex_decision_variable();
    let r = problem.real_decision_variable();

    for c in [
        constrain!(z == C::new(1.0, 2.0)),
        constrain!(C::new(1.0, 2.0) == z),
        constrain!(z == r),
        constrain!(r == z),
        constrain!(z == 1.0),
        constrain!(1.0 == z),
        constrain!(z == z * z),
    ] {
        assert_eq!(c.residuals().len(), 2);
    }

    // Cube root of −8 near 1 + 2i
    z.set_value(C::new(1.0, 2.0));
    problem.subject_to(constrain!(z.powi(3) == -8.0));
    assert_eq!(problem.solve(&Options::default()), Ok(SolveStatus::Success));
    assert!((z.value() - C::new(1.0, 3.0_f64.sqrt())).norm() < 1e-6);
}

fn example_matrices() -> (DMatrix<C<f64>>, DMatrix<C<f64>>) {
    let a = DMatrix::from_row_slice(
        2,
        2,
        &[
            C::new(1.0, 2.0),
            C::new(3.0, -1.0),
            C::new(0.5, 0.0),
            C::new(-2.0, 1.0),
        ],
    );
    let b = DMatrix::from_row_slice(
        2,
        2,
        &[
            C::new(0.0, 1.0),
            C::new(2.0, 2.0),
            C::new(-1.0, 0.3),
            C::new(1.0, 0.0),
        ],
    );
    (a, b)
}

#[test]
fn matrix_operations() {
    let problem: Problem = Problem::new();
    let (a, b) = example_matrices();
    let x = problem.complex_decision_variable_matrix(2, 2);
    x.set_value(&a);
    let y = ComplexMatrix::from(&b);

    assert_matrix_near(&(&x + &y), &(&a + &b));
    assert_matrix_near(&(&x - &b), &(&a - &b));
    assert_matrix_near(&(&x * &y), &(&a * &b));
    assert_matrix_near(&(&b * &x), &(&b * &a));
    assert_matrix_near(&(&x * C::new(0.0, 2.0)), &(&a * C::new(0.0, 2.0)));
    assert_matrix_near(&(2.0 * &x / 4.0), &(&a * C::new(0.5, 0.0)));
    assert_matrix_near(&(RealMatrix::identity(2) * &x), &a);
    assert_matrix_near(&-&x, &-&a);

    let mut z = x.clone();
    z += &y;
    z *= 2.0;
    assert_matrix_near(&z, &((&a + &b) * C::new(2.0, 0.0)));

    assert_matrix_near(&x.transpose(), &a.transpose());
    assert_matrix_near(&x.adjoint(), &a.adjoint());
    assert_matrix_near(&x.conj(), &a.conjugate());
    assert_matrix_near(&x.component_mul(&y), &a.component_mul(&b));
    assert_matrix_near(&x.component_div(&y), &a.component_div(&b));
    assert_matrix_near(&x.zip_map(&y, |x, y| x - y), &(&a - &b));
    assert_eq!(x.real().values(), [1.0, 3.0, 0.5, -2.0]);
    assert_eq!(x.imag().values(), [2.0, -1.0, 0.0, 1.0]);
    assert_near(x.trace().value(), a.trace());
    assert_near(x.sum().value(), a.sum());
    assert!((x.norm().value() - a.norm()).abs() < TOLERANCE);
    assert_eq!(x.submatrix(0, 0).norm().value(), 1.0_f64.hypot(2.0));

    let (u, v) = (x.submatrix(.., 0), y.submatrix(.., 1));
    assert_near(u.dot(v).value(), a.column(0).dotc(&b.column(1)));
}

#[test]
fn matrix_construction() {
    let (a, b) = example_matrices();
    let (x, y) = (ComplexMatrix::from(&a), ComplexMatrix::from(&b));

    let block = ComplexMatrix::block(&[&[&x, &y]]).value_matrix();
    assert_eq!(block.columns(0, 2), a);
    assert_eq!(block.columns(2, 2), b);

    let diagonal = ComplexMatrix::block_diag(&[&x, &y]).value_matrix();
    assert_eq!(diagonal.view((0, 0), (2, 2)), a);
    assert_eq!(diagonal.view((2, 2), (2, 2)), b);
    assert_eq!(diagonal[(0, 2)], C::new(0.0, 0.0));

    assert_matrix_near(&ComplexMatrix::identity(3), &DMatrix::identity(3, 3));
}

#[test]
fn matrix_solve() {
    let (a, b) = example_matrices();
    let x = ComplexMatrix::from(&a).solve(&b);
    assert_matrix_near(&(ComplexMatrix::from(&a) * x), &b);

    // 3×3 solves with LU
    let a = DMatrix::from_fn(3, 3, |i, j| {
        C::new((i * 3 + j) as f64 % 4.0, if i == j { 3.0 } else { -0.5 })
    });
    let b = DMatrix::from_fn(3, 1, |i, _| C::new(i as f64, 1.0));
    let x = ComplexMatrix::from(&a).solve(&b);
    assert_matrix_near(&(ComplexMatrix::from(&a) * x), &b);

    // The least-squares residual is orthogonal to A's columns
    let a = DMatrix::from_fn(3, 1, |i, _| C::new(1.0, i as f64));
    let x = ComplexMatrix::from(&a).solve(&b);
    let residual = ComplexMatrix::from(&a) * x - &b;
    assert_matrix_near(
        &(ComplexMatrix::from(&a).adjoint() * residual),
        &DMatrix::zeros(1, 1),
    );
}

#[test]
fn matrix_exp() {
    // exp(iθ) = cos θ + i sin θ
    let a = ComplexMatrix::<f64>::from([
        [C::new(0.0, 0.5), C::new(0.0, 0.0)],
        [C::new(0.0, 0.0), C::new(0.1, -0.3)],
    ]);
    let exp = a.exp().value_matrix();
    assert_near(exp[(0, 0)], C::new(0.0, 0.5).exp());
    assert_near(exp[(1, 1)], C::new(0.1, -0.3).exp());
    assert_near(exp[(0, 1)], C::new(0.0, 0.0));

    // exp([0, −θ; θ, 0]) is a rotation by θ
    let r = RealMatrix::<f64>::from([[0.0, -0.7], [0.7, 0.0]]).exp();
    let (sin, cos) = 0.7_f64.sin_cos();
    for (x, expected) in r.values().into_iter().zip([cos, -sin, sin, cos]) {
        assert!((x - expected).abs() < TOLERANCE);
    }
}

#[test]
fn matrix_equality_constraints() {
    let problem: Problem = Problem::new();
    let (a, b) = example_matrices();
    let x = problem.complex_decision_variable_matrix(2, 2);
    let c = constrain!(x == 0.0);
    assert_eq!(c.residuals().len(), 8);

    problem.subject_to(constrain!(&a * &x == b));
    assert_eq!(problem.solve(&Options::default()), Ok(SolveStatus::Success));
    let error = &a * x.value_matrix() - b;
    assert!(error.norm() < 1e-6);
}
