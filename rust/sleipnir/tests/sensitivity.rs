// Copyright (c) Sleipnir contributors

//! Solution sensitivity, estimate covariance, and robust losses.

#![allow(mixed_script_confusables, confusable_idents, non_snake_case)]

use sleipnir::nalgebra::{DMatrix, UnitQuaternion, Vector3};
use sleipnir::{
    ManifoldPoint, Options, Pose3, Problem, Real, RealMatrix, Rotation3, SolveStatus, cauchy_loss,
    constrain, covariance, geman_mcclure_loss, pseudo_huber_loss,
};

const TOLERANCE: f64 = 1e-6;

#[track_caller]
fn assert_near(actual: &DMatrix<f64>, expected: &DMatrix<f64>, tolerance: f64) {
    assert_eq!(actual.shape(), expected.shape());
    let error = (actual - expected).amax();
    assert!(
        error <= tolerance,
        "error {error} is above {tolerance}: {actual} vs {expected}"
    );
}

#[track_caller]
fn solve(problem: &Problem) {
    assert_eq!(problem.solve(&Options::default()), Ok(SolveStatus::Success));
}

/// Returns the outputs' sensitivity to the parameters from central differences,
/// re-solving the problem at each perturbed parameter value and then at the
/// original ones.
fn finite_difference_sensitivity(
    problem: &Problem,
    outputs: &RealMatrix<f64>,
    parameters: &RealMatrix<f64>,
    h: f64,
) -> DMatrix<f64> {
    let mut s = DMatrix::zeros(outputs.len(), parameters.len());
    for (j, &p) in parameters.iter().enumerate() {
        let value = p.value();
        let solve_at = |value| {
            problem.set_value(p, value);
            solve(problem);
            outputs.values()
        };
        let plus = solve_at(value + h);
        let minus = solve_at(value - h);
        solve_at(value);
        for i in 0..outputs.len() {
            s[(i, j)] = (plus[i] - minus[i]) / (2.0 * h);
        }
    }
    s
}

#[test]
fn unconstrained() {
    // x = p and y = 2p
    let problem: Problem = Problem::new();
    let x = problem.real_decision_variable();
    let y = problem.real_decision_variable();
    let p = problem.real_parameter(1.5);
    problem.minimize((x - p).powf(2.0) + (y - 2.0 * p).powf(2.0));
    solve(&problem);

    let s = problem.sensitivity(&[[x], [y], [x - p]], &p).unwrap();
    assert_near(
        &s,
        &DMatrix::from_column_slice(3, 1, &[1.0, 2.0, 0.0]),
        TOLERANCE,
    );
}

#[test]
fn nonlinear_equality_constraint() {
    // x = y = √p, and d√p/dp = 1/(2√p)
    let problem: Problem = Problem::new();
    let x = problem.real_decision_variable();
    let y = problem.real_decision_variable();
    problem.set_initial(x, 1.0);
    problem.set_initial(y, 1.0);
    let p = problem.real_parameter(4.0);
    problem.minimize(x * x + y * y);
    problem.subject_to(constrain!(x * y == p));
    solve(&problem);

    let s = problem.sensitivity(&[[x], [y], [x + y]], &p).unwrap();
    assert_near(
        &s,
        &DMatrix::from_column_slice(3, 1, &[0.25, 0.25, 0.5]),
        TOLERANCE,
    );
}

#[test]
fn inequality_constraints() {
    // x = min(p, 2)
    let problem: Problem = Problem::new();
    let x = problem.real_decision_variable();
    let p = problem.real_parameter(1.0);
    problem.minimize((x - 2.0).powf(2.0));
    problem.subject_to(constrain!(x <= p));

    for (value, expected) in [(1.0, 1.0), (3.0, 0.0)] {
        problem.set_value(p, value);
        solve(&problem);
        let s = problem.sensitivity(&x, &p).unwrap();
        assert_near(&s, &DMatrix::from_element(1, 1, expected), TOLERANCE);
    }
}

#[test]
fn matrix_outputs_and_parameters_are_row_major() {
    // X = P with a different scale per element
    let problem: Problem = Problem::new();
    let x = problem.real_decision_variable_matrix(2, 2);
    let p = problem.real_parameter_matrix(2, 2, 1.0);
    let scale = |i: usize| (i + 1) as f64;
    problem.minimize((0..4).map(|i| (x[i] - p[i] * scale(i)).powf(2.0)).sum());
    solve(&problem);

    let s = problem.sensitivity(&x, &p).unwrap();
    assert_near(
        &s,
        &DMatrix::from_fn(4, 4, |i, j| if i == j { scale(i) } else { 0.0 }),
        TOLERANCE,
    );
    let s = problem.sensitivity(&x.view(1, ..), &p.view(.., 1)).unwrap();
    assert_near(
        &s,
        &DMatrix::from_row_slice(2, 2, &[0.0, 0.0, 0.0, 4.0]),
        TOLERANCE,
    );
}

#[test]
fn pose3() {
    let problem: Problem = Problem::new();
    // Offsets the pose's leaves from the start of the problem's
    let unused = problem.real_decision_variable();
    let pose = problem.pose3_decision_variable();

    // Landmarks in the body frame, and noisy measurements of them in the world
    // frame
    let landmarks = [
        Vector3::new(1.0, 0.0, 0.0),
        Vector3::new(0.0, 1.0, 0.0),
        Vector3::new(0.0, 0.0, 1.0),
        Vector3::new(1.0, 1.0, 1.0),
    ];
    let measurements = problem.real_parameter_matrix(12, 1, 0.0);
    let values = [
        1.48, 0.62, -0.31, 0.83, 1.29, -0.18, 0.71, 0.44, 0.68, 1.39, 1.08, 0.52,
    ];
    problem.set_value_matrix(&measurements, values.map(|x| [x]));

    problem.minimize(
        landmarks
            .iter()
            .enumerate()
            .map(|(i, p)| (pose * p - measurements.view(3 * i..3 * i + 3, 0)).squared_norm())
            .sum::<Real<f64>>()
            + unused * unused,
    );
    solve(&problem);

    let h = 1e-3;
    let tolerance = 1e-5;

    // The pose's tangent coordinates are its translation, then its rotation
    // vector relative to the solution in its own frame. This also holds for a pose
    // computed from the solution, like a camera mounted on the body.
    let body_to_camera = Pose3::new(
        [[0.2], [0.0], [0.5]],
        Rotation3::from_rotation_vector([[0.0], [0.3], [0.0]]),
    );
    for pose in [pose, pose * body_to_camera] {
        let actual = problem.sensitivity(&pose, &measurements).unwrap();
        let solution = Rotation3::from_quaternion(pose.rotation().value());
        let coordinates = RealMatrix::block(&[
            &[&pose.translation()],
            &[&pose.rotation().relative_to(solution).to_vector()],
        ]);
        let expected = finite_difference_sensitivity(&problem, &coordinates, &measurements, h);
        assert_near(&actual, &expected, tolerance);
    }

    let entries = pose.to_matrix();
    let actual = problem.sensitivity(&entries, &measurements).unwrap();
    let expected = finite_difference_sensitivity(&problem, &entries, &measurements, h);
    assert_near(&actual, &expected, tolerance);
}

#[test]
fn no_solution() {
    let problem: Problem = Problem::new();
    let x = problem.real_decision_variable();
    let p = problem.real_parameter(1.0);
    problem.minimize((x - p).powf(2.0));

    // Not solved yet
    assert_eq!(problem.sensitivity(&x, &p), None);

    solve(&problem);
    assert!(problem.sensitivity(&x, &p).is_some());

    // Changing the problem invalidates the solution
    let y = problem.real_decision_variable();
    assert_eq!(problem.sensitivity(&x, &p), None);

    // y isn't determined by the cost or constraints
    solve(&problem);
    assert_eq!(problem.sensitivity(&x, &p), None);

    problem.subject_to(constrain!(y == x));
    solve(&problem);
    assert!(problem.sensitivity(&x, &p).is_some());

    // Failed solve
    problem.subject_to(constrain!(x * x == -1.0));
    assert!(problem.solve(&Options::default()).is_err());
    assert_eq!(problem.sensitivity(&x, &p), None);
}

#[test]
#[should_panic(expected = "sensitivity is only defined with respect to parameters")]
fn decision_variable_as_parameter_panics() {
    let problem: Problem = Problem::new();
    let x = problem.real_decision_variable();
    problem.minimize(x * x);
    solve(&problem);
    let _ = problem.sensitivity(&x, &x);
}

#[test]
fn covariance_least_squares() {
    // Fit the line y = at + b to measurements
    let problem: Problem = Problem::new();
    let a = problem.real_decision_variable();
    let b = problem.real_decision_variable();
    let y = problem.real_parameter_matrix(4, 1, 0.0);
    problem.set_value_matrix(&y, [[1.0], [3.0], [4.0], [7.0]]);
    problem.minimize(
        (0..4)
            .map(|i| (a * f64::from(i) + b - y[i as usize]).powf(2.0))
            .sum(),
    );
    solve(&problem);

    // The least squares solution is Sy with S = (AᵀA)⁻¹Aᵀ, so its covariance is
    // SΣSᵀ
    let a_dense = DMatrix::from_row_slice(4, 2, &[0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0]);
    let mut Σ = DMatrix::from_diagonal(&[0.5, 0.3, 0.1, 0.4].to_vec().into());
    Σ[(0, 1)] = 0.2;
    Σ[(1, 0)] = 0.2;
    let s = (a_dense.transpose() * &a_dense).try_inverse().unwrap() * a_dense.transpose();
    let expected = &s * &Σ * s.transpose();

    let actual = covariance(&problem, &[[a], [b]], &y, &Σ).unwrap();
    assert_near(&actual, &expected, TOLERANCE);
}

#[test]
fn covariance_manifold_estimate_and_measurement() {
    // R = Q, so R's tangent coordinates move with Q's, and R has Q's covariance
    let problem: Problem = Problem::new();
    let r = problem.rotation3_decision_variable();
    let q = problem.rotation3_parameter(UnitQuaternion::from_scaled_axis(Vector3::new(
        0.1, 0.2, 0.4,
    )));
    problem.minimize((r.to_matrix() - q.to_matrix()).squared_norm());
    solve(&problem);

    let Σ = DMatrix::from_row_slice(3, 3, &[0.5, 0.2, 0.1, 0.2, 0.3, 0.0, 0.1, 0.0, 0.4]);
    assert_near(&covariance(&problem, &r, &q, &Σ).unwrap(), &Σ, TOLERANCE);
}

#[test]
#[should_panic(expected = "measurement covariance must be 1×1, got 2×2")]
fn covariance_shape_mismatch_panics() {
    let problem: Problem = Problem::new();
    let x = problem.real_decision_variable();
    let p = problem.real_parameter(1.0);
    let _ = covariance(&problem, &x, &p, &DMatrix::identity(2, 2));
}

#[test]
fn robust_losses() {
    let c: f64 = 2.0;
    for r_sq in [0.0, 0.01, 1.0, 4.0, 100.0] {
        let x = Real::from(r_sq);
        let near = |actual: Real<f64>, expected: f64| {
            assert!((actual.value() - expected).abs() < 1e-12);
        };
        near(cauchy_loss(x, c), 4.0 * (1.0 + r_sq / 4.0).ln());
        near(geman_mcclure_loss(x, c), 4.0 * r_sq / (4.0 + r_sq));
        near(
            pseudo_huber_loss(x, c),
            8.0 * ((1.0 + r_sq / 4.0).sqrt() - 1.0),
        );
    }
}

#[test]
fn robust_loss_rejects_outlier() {
    let problem: Problem = Problem::new();
    let x = problem.real_decision_variable();
    problem.minimize(
        [0.9, 1.0, 1.1, 50.0]
            .iter()
            .map(|&y| cauchy_loss((x - y).powf(2.0), 0.1))
            .sum(),
    );
    solve(&problem);
    assert!((x.value() - 1.0).abs() < 1e-3);
}

#[test]
#[should_panic(expected = "a loss's scale must be positive")]
fn nonpositive_scale_panics() {
    let _ = pseudo_huber_loss(Real::from(1.0), 0.0);
}

#[test]
fn tangent_coordinates_of_matrices() {
    let problem: Problem = Problem::new();
    let x = problem.real_decision_variable_matrix(2, 2);
    for (i, &x) in x.iter().enumerate() {
        problem.set_initial(x, i as f64);
    }
    assert_eq!(x.tangent_variables().values(), [0.0, 1.0, 2.0, 3.0]);
    assert_eq!(x.tangent_displacement().values(), [0.0; 4]);
}
