// Copyright (c) Sleipnir contributors

use sleipnir::nalgebra::Vector3;
use sleipnir::{Pose2, Pose3, Real, RealMatrix, Rotation2, Rotation3, State, Twist2, Twist3, rk4};

/// Returns the order of accuracy of integrating dx/dt = f(t, x) over 1 s, where
/// `error(a, b)` is the distance between two states.
fn order<X: State<'static, f64>>(
    f: impl Fn(Real<'static, f64>, &X) -> X::Derivative,
    x_0: &X,
    error: impl Fn(&X, &X) -> f64,
) -> f64 {
    let integrate = |steps: u32| {
        let mut x = (Real::from(0.0), x_0.clone());
        for _ in 0..steps {
            x = rk4(
                |(t, x), ()| (Real::from(1.0), f(*t, x)),
                &x,
                &(),
                1.0 / f64::from(steps),
            );
        }
        x.1
    };

    let expected = integrate(100);
    (error(&integrate(5), &expected) / error(&integrate(10), &expected)).log2()
}

#[test]
fn real_and_vector() {
    // dx/dt = −x
    let x = rk4(|x: &Real<f64>, ()| -*x, &Real::from(1.0), &(), 0.1);
    assert!((x.value() - (-0.1_f64).exp()).abs() < 1e-7);

    // Double integrator with constant acceleration, which is integrated exactly
    let a = RealMatrix::from([[0.0, 1.0], [0.0, 0.0]]);
    let b = RealMatrix::from([[0.0], [1.0]]);
    let x = rk4(
        |x: &RealMatrix<f64>, u: &RealMatrix<f64>| &a * x + &b * u,
        &RealMatrix::from([[1.0], [2.0]]),
        &RealMatrix::from([[3.0]]),
        0.5,
    );
    for (x, expected) in x.values().into_iter().zip([2.375, 3.5]) {
        assert!((x - expected).abs() < 1e-14);
    }
}

#[test]
fn rotation2() {
    let x = rk4(|_, u| *u, &Rotation2::new(3.0), &Real::from(2.0), 0.5);
    assert!((x.value() - (4.0 - 2.0 * std::f64::consts::PI)).abs() < 1e-14);
}

#[test]
fn rotation3_order() {
    // The rotation axis changes over time. It depends on the rotation, so the
    // order of accuracy depends on the rotations at the intermediate stages
    let order = order(
        |t, r: &Rotation3<f64>| {
            r.inverse() * &Vector3::new(4.0, 0.0, 0.0)
                + [[Real::from(0.0)], [t * 4.0], [Real::from(2.0)]]
        },
        &Rotation3::identity(),
        |a, b| a.relative_to(*b).to_vector().norm().value(),
    );
    assert!(order > 3.5, "order is {order}");
}

#[test]
fn pose2_order() {
    // The arc's curvature changes over time
    let order = order(
        |t, _: &Pose2<f64>| {
            Twist2::new([[(t * 3.0).cos() * 4.0], [t * 4.0]], (t * 3.0).sin() * 4.0)
        },
        &Pose2::new([[1.0], [2.0]], Rotation2::new(0.5)),
        |a, b| a.relative_to(*b).translation().norm().value(),
    );
    assert!(order > 3.5, "order is {order}");
}

#[test]
fn pose3_order() {
    // The screw axis changes over time
    let order = order(
        |t, _: &Pose3<f64>| {
            Twist3::new(
                [[(t * 3.0).cos() * 4.0], [t * 4.0], [2.0.into()]],
                [[t * 4.0], [2.0.into()], [(t * 3.0).sin() * 4.0]],
            )
        },
        &Pose3::new([[1.0], [2.0], [3.0]], Rotation3::identity()),
        |a, b| a.relative_to(*b).translation().norm().value(),
    );
    assert!(order > 3.5, "order is {order}");
}
