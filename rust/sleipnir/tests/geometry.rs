// Copyright (c) Sleipnir contributors

//! Unit vectors, rotations, twists, poses, and similarity transforms.

#![allow(mixed_script_confusables, confusable_idents)]

use std::f64::consts::{FRAC_PI_2, PI};

use sleipnir::nalgebra::{DMatrix, Isometry3, UnitQuaternion, Vector2, Vector3};
use sleipnir::{
    Equals, ExpressionType, Jacobian, ManifoldPoint, Options, Pose2, Pose3, Problem, Real,
    RealMatrix, Rotation2, Rotation3, Similarity2, Similarity3, SimilarityTwist2, SimilarityTwist3,
    SolveStatus, Twist2, Twist3, UnitVector, constrain,
};

const ROUNDING: f64 = 1e-13;
const SOLUTION: f64 = 1e-6;

#[track_caller]
fn assert_near(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert!(
            (a - b).abs() <= tolerance,
            "{actual:?} isn't within {tolerance} of {expected:?}"
        );
    }
}

fn quaternion(angle: f64, axis: [f64; 3]) -> UnitQuaternion<f64> {
    UnitQuaternion::from_scaled_axis(Vector3::from(axis).normalize() * angle)
}

/// Rotation vectors with small and large angles, on both sides of the switches
/// between series and closed forms.
fn rotation_vectors() -> Vec<Vector3<f64>> {
    let axis = Vector3::new(1.0, -2.0, 0.5).normalize();
    [0.0, 1e-9, 1e-3, 0.5, 0.999, 1.001, 1.999, 2.001, 3.0]
        .map(|angle| axis * angle)
        .to_vec()
}

/// Checks a Jacobian of `f` at `x` against central differences.
#[track_caller]
fn check_jacobian<'p>(
    problem: &'p Problem,
    f: &RealMatrix<'p, f64>,
    x: &RealMatrix<'p, f64>,
    tolerance: f64,
) {
    let f: RealMatrix<f64> = f.iter().copied().collect();
    let actual: DMatrix<f64> = (&Jacobian::new(&f, x).value()).into();
    let h = 1e-5;
    for j in 0..x.len() {
        let x_j = x[j].value();
        problem.set_initial(x[j], x_j + h);
        let plus = f.values();
        problem.set_initial(x[j], x_j - h);
        let minus = f.values();
        problem.set_initial(x[j], x_j);
        for i in 0..f.len() {
            let expected = (plus[i] - minus[i]) / (2.0 * h);
            assert!(
                (actual[(i, j)] - expected).abs() <= tolerance,
                "∂f{i}/∂x{j} = {}, expected {expected}",
                actual[(i, j)]
            );
        }
    }
}

#[test]
fn unit_vector_values() {
    let problem: Problem = Problem::new();
    let n = problem.unit_vector_decision_variable(3);
    assert_eq!(n.values(), [1.0, 0.0, 0.0]);

    // set_value() normalizes
    n.set_value([[0.0], [3.0], [4.0]]);
    assert_near(&n.values(), &[0.0, 0.6, 0.8], ROUNDING);
    assert_near(&(-&n).values(), &[0.0, -0.6, -0.8], ROUNDING);

    let p = problem.unit_vector_parameter([[0.0], [2.0]]);
    assert_eq!(p.values(), [0.0, 1.0]);
    assert_eq!(p[0].expression_type(), ExpressionType::Parameter);

    let c = UnitVector::<f64>::new([[3.0], [4.0]]);
    assert_near(&c.values(), &[0.6, 0.8], ROUNDING);
    assert!(c.iter().all(Real::is_constant));
}

#[test]
#[should_panic(expected = "can't normalize a vector whose norm is 0")]
fn unit_vector_zero_panics() {
    let _ = UnitVector::<f64>::new([[0.0], [0.0]]);
}

#[test]
#[should_panic(expected = "can't get the tangent variables of a unit vector")]
fn unit_vector_expression_tangent_variables_panics() {
    let problem: Problem = Problem::new();
    let n = problem.unit_vector_decision_variable(3);
    let _ = (-n).tangent_variables();
}

#[test]
fn unit_vector_equality_constraint() {
    let problem: Problem = Problem::new();
    let n = problem.unit_vector_decision_variable(3);
    n.set_value([[0.2], [-0.9], [0.3]]);
    let target = UnitVector::new([[-1.0], [2.0], [2.0]]);

    let c = constrain!(n == target);
    assert_eq!(c.residuals().len(), 2);
    problem.subject_to(c);

    assert_eq!(problem.solve(&Options::default()), Ok(SolveStatus::Success));
    assert_near(&n.values(), &target.values(), SOLUTION);
}

#[test]
fn rotation2_operations() {
    let problem: Problem = Problem::new();
    let r = problem.rotation2_decision_variable();
    assert_eq!(r.value(), 0.0);
    r.set_value(0.7);
    assert_near(&[r.value(), r.angle().value()], &[0.7; 2], ROUNDING);

    let p = problem.rotation2_parameter(-0.4);
    assert_near(&[(r * p).value()], &[0.3], ROUNDING);
    assert_near(&[r.relative_to(p).value()], &[1.1], ROUNDING);
    assert_near(&[r.inverse().value()], &[-0.7], ROUNDING);
    assert_near(
        &r.to_matrix().values(),
        &[
            0.7_f64.cos(),
            -(0.7_f64.sin()),
            0.7_f64.sin(),
            0.7_f64.cos(),
        ],
        ROUNDING,
    );

    let v = Rotation2::new(FRAC_PI_2) * [[2.0], [3.0]];
    assert_near(&v.values(), &[-3.0, 2.0], ROUNDING);
    let v: UnitVector<f64> = Rotation2::new(FRAC_PI_2) * UnitVector::new([[1.0], [0.0]]);
    assert_near(&v.values(), &[0.0, 1.0], ROUNDING);
}

#[test]
fn rotation2_equality_constraint() {
    // The initial guess is on the other side of ±π
    let problem: Problem = Problem::new();
    let r = problem.rotation2_decision_variable();
    r.set_value(-2.8);
    problem.subject_to(constrain!(r == Rotation2::new(2.8)));

    assert_eq!(problem.solve(&Options::default()), Ok(SolveStatus::Success));
    assert_near(&[r.value()], &[2.8], SOLUTION);
}

#[test]
fn rotation3_operations_match_nalgebra() {
    let problem: Problem = Problem::new();
    let q1 = problem.rotation3_decision_variable();
    assert_eq!(q1.value(), UnitQuaternion::identity());

    let a = quaternion(0.7, [1.0, 2.0, -1.0]);
    let b = quaternion(-2.1, [0.5, -1.0, 3.0]);
    q1.set_value(a);
    let q2 = problem.rotation3_parameter(b);
    assert_eq!(q2.w().expression_type(), ExpressionType::Parameter);

    let near = |actual: Rotation3<f64>, expected: UnitQuaternion<f64>| {
        assert_near(
            actual.value().coords.as_slice(),
            expected.coords.as_slice(),
            ROUNDING,
        );
    };
    near(q1 * q2, a * b);
    near(q1.inverse(), a.inverse());
    near(q2 * q1.relative_to(q2), a);

    let matrix = a.to_rotation_matrix();
    let actual = q1.to_matrix().value_matrix();
    assert_near(actual.as_slice(), matrix.matrix().as_slice(), ROUNDING);

    let p = Vector3::new(1.5, -2.0, 0.5);
    assert_near(&(q1 * &p).values(), (a * p).as_slice(), ROUNDING);
    let v: UnitVector<f64> = q1 * UnitVector::new(&p);
    assert_near(&v.values(), (a * p.normalize()).as_slice(), ROUNDING);
}

#[test]
fn rotation3_rotation_vectors() {
    for rvec in rotation_vectors() {
        let r = Rotation3::from_rotation_vector(&rvec);
        assert_near(
            r.value().coords.as_slice(),
            UnitQuaternion::from_scaled_axis(rvec).coords.as_slice(),
            ROUNDING,
        );
        assert_near(&r.to_vector().values(), rvec.as_slice(), ROUNDING);

        // q and −q give the same rotation vector
        let q = -UnitQuaternion::from_scaled_axis(rvec).into_inner();
        let r = Rotation3::from_quaternion(UnitQuaternion::new_unchecked(q));
        assert_near(&r.to_vector().values(), rvec.as_slice(), ROUNDING);
    }
}

#[test]
fn rotation3_equality_constraint() {
    let problem: Problem = Problem::new();
    let r = problem.rotation3_decision_variable();
    let expected = quaternion(3.0, [1.0, 2.0, 0.5]);
    let c = constrain!(r == Rotation3::from_quaternion(expected));
    assert_eq!(c.residuals().len(), 3);
    problem.subject_to(c);

    assert_eq!(problem.solve(&Options::default()), Ok(SolveStatus::Success));
    assert!(r.value().angle_to(&expected) < SOLUTION);
}

#[test]
fn rotation3_tangent_displacement() {
    // For X = AB, the derivative of X with respect to A is Bᵀ, and with respect
    // to B it's I
    let problem: Problem = Problem::new();
    let a = problem.rotation3_decision_variable();
    let b = problem.rotation3_decision_variable();
    a.set_value(quaternion(0.7, [1.0, 2.0, -1.0]));
    b.set_value(quaternion(-2.1, [0.5, -1.0, 3.0]));

    let x = (a * b).tangent_displacement();
    assert_near(&x.values(), &[0.0; 3], ROUNDING);

    let da: DMatrix<f64> = (&Jacobian::new(&x, a.tangent_variables()).value()).into();
    let b_inverse = b.inverse().to_matrix().value_matrix();
    assert_near(da.as_slice(), b_inverse.as_slice(), ROUNDING);

    let db: DMatrix<f64> = (&Jacobian::new(&x, b.tangent_variables()).value()).into();
    assert_near(db.as_slice(), DMatrix::identity(3, 3).as_slice(), ROUNDING);
}

#[test]
fn pose2_operations() {
    let problem: Problem = Problem::new();
    let a = problem.pose2_decision_variable();
    a.set_value([[1.0], [2.0]], FRAC_PI_2);
    let b = problem.pose2_parameter([[3.0], [-1.0]], 0.3);

    assert_near(&(a * [[1.0], [0.0]]).values(), &[1.0, 3.0], ROUNDING);

    let ab = a * b;
    assert_near(&ab.translation().values(), &[2.0, 5.0], ROUNDING);
    assert_near(&[ab.rotation().value()], &[FRAC_PI_2 + 0.3], ROUNDING);

    let identity = (a * a.inverse()).to_matrix().values();
    assert_near(
        &identity,
        &RealMatrix::<f64>::identity(3).values(),
        ROUNDING,
    );
    assert_near(
        &(b * a.relative_to(b)).to_matrix().values(),
        &a.to_matrix().values(),
        ROUNDING,
    );
}

#[test]
fn pose3_operations_match_nalgebra() {
    let a = Isometry3::from_parts(
        Vector3::new(1.0, 2.0, 3.0).into(),
        quaternion(0.7, [1.0, 2.0, -1.0]),
    );
    let b = Isometry3::from_parts(
        Vector3::new(-0.5, 0.1, 2.0).into(),
        quaternion(-2.1, [0.5, -1.0, 3.0]),
    );

    let problem: Problem = Problem::new();
    let pose_a = problem.pose3_decision_variable();
    pose_a.set_value(&a.translation.vector, a.rotation);
    let pose_b = problem.pose3_parameter(&b.translation.vector, b.rotation);

    let near = |actual: Pose3<f64>, expected: Isometry3<f64>| {
        assert_near(
            actual.to_matrix().value_matrix().as_slice(),
            expected.to_homogeneous().as_slice(),
            10.0 * ROUNDING,
        );
    };
    near(pose_a * pose_b, a * b);
    near(pose_a.inverse(), a.inverse());
    near(pose_a.relative_to(pose_b), b.inverse() * a);

    let p = nalgebra_point();
    assert_near(
        &(pose_a * &p).values(),
        (a * sleipnir::nalgebra::Point3::from(p)).coords.as_slice(),
        ROUNDING,
    );
}

fn nalgebra_point() -> Vector3<f64> {
    Vector3::new(0.3, -0.7, 1.1)
}

#[test]
fn twist2_exp_and_log() {
    // Quarter circle with radius 1
    let twist = Twist2::<f64>::new([[FRAC_PI_2], [0.0]], FRAC_PI_2);
    let pose = twist.exp();
    assert_near(&pose.translation().values(), &[1.0, 1.0], ROUNDING);
    assert_near(&[pose.rotation().value()], &[FRAC_PI_2], ROUNDING);

    for θ in [0.0, 1e-9, 1e-3, 0.999, 1.001, 3.0, -2.0] {
        let log = Twist2::<f64>::new([[0.7], [-0.2]], θ).exp().log();
        assert_near(&log.linear().values(), &[0.7, -0.2], ROUNDING);
        assert_near(&[log.angular().value()], &[θ], ROUNDING);
    }
}

#[test]
fn twist3_exp_and_log() {
    for rvec in rotation_vectors() {
        let linear = Vector3::new(0.7, -0.2, 1.5);
        let twist = Twist3::<f64>::new(&linear, &rvec);
        let pose = twist.exp();

        // Small steps along the twist reach the same pose
        let n = 1 << 20;
        let mut expected = Isometry3::from_parts(
            (linear / f64::from(n)).into(),
            UnitQuaternion::from_scaled_axis(rvec / f64::from(n)),
        );
        for _ in 0..20 {
            expected *= expected;
        }
        assert_near(
            &pose.translation().values(),
            expected.translation.vector.as_slice(),
            1e-5,
        );

        let log = pose.log();
        assert_near(&log.linear().values(), linear.as_slice(), 10.0 * ROUNDING);
        assert_near(&log.angular().values(), rvec.as_slice(), ROUNDING);
    }
}

#[test]
fn twist_arithmetic() {
    let a = Twist2::<f64>::new([[1.0], [2.0]], 3.0);
    let b = Twist2::<f64>::new([[0.5], [0.5]], 1.0);
    assert_eq!((a + b).linear().values(), [1.5, 2.5]);
    assert_eq!((a - b).angular().value(), 2.0);
    assert_eq!((2.0 * a).linear().values(), [2.0, 4.0]);
    assert_eq!((-a * Real::from(2.0)).angular().value(), -6.0);

    let residuals: Vec<_> = constrain!(a == b)
        .residuals()
        .iter()
        .map(Real::value)
        .collect();
    assert_eq!(residuals, [0.5, 1.5, 2.0]);
}

#[test]
fn exp_and_log_derivatives() {
    for scale in [0.0, 1e-3, 0.6, 1.5] {
        let problem: Problem = Problem::new();
        let x = problem.real_decision_variable_matrix(7, 1);
        for (x, value) in x.iter().zip([0.7, -0.2, 1.5, 0.4, -0.8, 0.2, 0.3]) {
            problem.set_initial(*x, value * scale);
        }

        let v2 = [[x[0]], [x[1]]];
        let v3 = [[x[0]], [x[1]], [x[2]]];
        let ω3 = [[x[3]], [x[4]], [x[5]]];

        check_jacobian(&problem, &Twist2::new(v2, x[3]).exp().to_matrix(), &x, 1e-8);
        check_jacobian(&problem, &Twist3::new(v3, ω3).exp().to_matrix(), &x, 1e-8);
        let twist = SimilarityTwist2::new(v2, x[3], x[6]);
        check_jacobian(&problem, &twist.exp().to_matrix(), &x, 1e-8);
        let twist = SimilarityTwist3::new(v3, ω3, x[6]);
        check_jacobian(&problem, &twist.exp().to_matrix(), &x, 1e-8);

        let log = Pose2::new(v2, Rotation2::new(x[3])).log();
        check_jacobian(&problem, &log.linear(), &x, 1e-8);
        let log = Pose3::new(v3, Rotation3::from_rotation_vector(ω3)).log();
        check_jacobian(&problem, &log.linear(), &x, 1e-8);
        let log = Similarity2::new(v2, Rotation2::new(x[3]), x[6]).log();
        check_jacobian(&problem, &log.linear(), &x, 1e-8);
        let log = Similarity3::new(v3, Rotation3::from_rotation_vector(ω3), x[6]).log();
        check_jacobian(&problem, &log.linear(), &x, 1e-8);
    }
}

#[test]
fn similarity2_operations() {
    let problem: Problem = Problem::new();
    let a = problem.similarity2_decision_variable();
    a.set_value([[1.0], [2.0]], FRAC_PI_2, 2.0);
    assert_near(&[a.scale().value()], &[2.0], ROUNDING);
    assert_near(&(a * [[1.0], [0.0]]).values(), &[1.0, 4.0], ROUNDING);

    let b = problem.similarity2_parameter([[3.0], [-1.0]], 0.3, 0.5);
    let p = RealMatrix::from([[0.3], [-0.7]]);
    assert_near(&(a * b * &p).values(), &(a * (b * &p)).values(), ROUNDING);
    assert_near(&(a.inverse() * (a * &p)).values(), &p.values(), ROUNDING);
    assert_near(
        &(b * a.relative_to(b)).to_matrix().values(),
        &a.to_matrix().values(),
        10.0 * ROUNDING,
    );
}

#[test]
fn similarity2_exp_and_log() {
    for (θ, σ) in [
        (0.0, 0.0),
        (1e-9, 0.5),
        (0.5, 1e-9),
        (0.8, 0.8),
        (3.0, -1.0),
    ] {
        let twist = SimilarityTwist2::<f64>::new([[0.7], [-0.2]], θ, σ);
        let similarity = twist.exp();
        assert_near(&[similarity.scale().value()], &[σ.exp()], ROUNDING);

        // Half of the twist twice is the whole twist
        let half = (twist * 0.5).exp();
        assert_near(
            &(half * half).to_matrix().values(),
            &similarity.to_matrix().values(),
            ROUNDING,
        );

        let log = similarity.log();
        assert_near(&log.linear().values(), &[0.7, -0.2], ROUNDING);
        assert_near(
            &[log.angular().value(), log.log_scale().value()],
            &[θ, σ],
            ROUNDING,
        );
    }
}

#[test]
fn similarity3_exp_and_log() {
    let linear = Vector3::new(0.7, -0.2, 1.5);
    for rvec in rotation_vectors() {
        for σ in [0.0, 1e-9, -1e-3, 0.4, -1.2] {
            let twist = SimilarityTwist3::<f64>::new(&linear, &rvec, σ);
            let similarity = twist.exp();

            let half = (twist * 0.5).exp();
            assert_near(
                &(half * half).to_matrix().values(),
                &similarity.to_matrix().values(),
                100.0 * ROUNDING,
            );

            let log = similarity.log();
            assert_near(&log.linear().values(), linear.as_slice(), 100.0 * ROUNDING);
            assert_near(&log.angular().values(), rvec.as_slice(), ROUNDING);
            assert_near(&[log.log_scale().value()], &[σ], ROUNDING);

            let p = nalgebra_point();
            assert_near(
                &(similarity.inverse() * (similarity * &p)).values(),
                p.as_slice(),
                100.0 * ROUNDING,
            );
        }
    }
}

#[test]
fn equality_constraints_solve() {
    let options = Options::default();
    let q = quaternion(0.7, [1.0, 2.0, -1.0]);

    let problem: Problem = Problem::new();
    let pose = problem.pose2_decision_variable();
    let expected = Pose2::new([[1.0], [2.0]], Rotation2::new(PI - 0.1));
    problem.subject_to(constrain!(pose == expected));
    assert_eq!(problem.solve(&options), Ok(SolveStatus::Success));
    assert_near(
        &pose.to_matrix().values(),
        &expected.to_matrix().values(),
        SOLUTION,
    );

    let problem: Problem = Problem::new();
    let pose = problem.pose3_decision_variable();
    let expected = Pose3::new([[1.0], [2.0], [3.0]], Rotation3::from_quaternion(q));
    problem.subject_to(constrain!(pose == expected));
    assert_eq!(problem.solve(&options), Ok(SolveStatus::Success));
    assert_near(
        &pose.to_matrix().values(),
        &expected.to_matrix().values(),
        SOLUTION,
    );

    let problem: Problem = Problem::new();
    let similarity = problem.similarity3_decision_variable();
    let target = problem.similarity3_parameter([[1.0], [2.0], [3.0]], q, 1.5);
    let c = similarity.equals(&target);
    assert_eq!(c.residuals().len(), 7);
    problem.subject_to(c);
    assert_eq!(problem.solve(&options), Ok(SolveStatus::Success));
    assert_near(
        &similarity.to_matrix().values(),
        &target.to_matrix().values(),
        SOLUTION,
    );
}

#[test]
fn similarity2_registration() {
    // Similarity transform that maps one set of points to another
    let expected = Similarity2::<f64>::new([[1.0], [-0.5]], Rotation2::new(2.0), 0.4);

    let problem: Problem = Problem::new();
    let similarity = problem.similarity2_decision_variable();
    problem.minimize(
        [[1.0, 0.0], [0.0, 2.0], [-1.0, -1.0]]
            .into_iter()
            .map(|[x, y]| {
                let p = Vector2::new(x, y);
                (similarity * &p - expected * &p).squared_norm()
            })
            .sum(),
    );
    assert_eq!(problem.solve(&Options::default()), Ok(SolveStatus::Success));
    assert_near(
        &similarity.to_matrix().values(),
        &expected.to_matrix().values(),
        SOLUTION,
    );
}

#[test]
#[should_panic(expected = "can't set the value of a rotation that isn't a decision variable")]
fn set_value_on_rotation_expression_panics() {
    let problem: Problem = Problem::new();
    let r = problem.rotation3_decision_variable();
    r.inverse().set_value(UnitQuaternion::identity());
}

#[test]
#[should_panic(expected = "scale must be positive")]
fn negative_scale_panics() {
    let problem: Problem = Problem::new();
    problem.similarity2_parameter([[0.0], [0.0]], 0.0, -1.0);
}

#[test]
fn single_precision() {
    let problem: Problem<f32> = Problem::new();
    let r = problem.rotation3_decision_variable();
    let expected = UnitQuaternion::from_scaled_axis(Vector3::new(0.4_f32, -0.2, 1.0));
    problem.subject_to(constrain!(r == Rotation3::from_quaternion(expected)));
    assert_eq!(problem.solve(&Options::default()), Ok(SolveStatus::Success));
    assert!(r.value().angle_to(&expected) < 1e-2);
}
