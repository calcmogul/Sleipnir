// Copyright (c) Sleipnir contributors

//! Determines a robot's 6-DOF pose from the corner pixel locations of several
//! AprilTags when one corner was misdetected.
//!
//! Glare on a tag moved one detected corner 30 px from where it really is. A
//! least squares fit of the reprojection error lets that one corner pull the
//! whole pose off. A Huber loss grows only linearly for large errors, so the
//! misdetected corner's pull on the pose is bounded, but it still biases the
//! pose. A Geman-McClure loss levels off for large errors, so a corner far from
//! the fit has almost no pull, and the other seven corners determine the pose.
//!
//! The Geman-McClure loss isn't convex, so a poor initial guess can converge to
//! a wrong pose: far from the fit every corner looks like an outlier. The Huber
//! loss is convex in the reprojection error, so its fit is solved first and used
//! as the initial guess (a two-step version of graduated non-convexity; Yang et
//! al., "Graduated Non-Convexity for Robust Spatial Perception", RA-L 2020).

// Greek identifiers match the math
#![allow(mixed_script_confusables, confusable_idents)]

use sleipnir::nalgebra::{self, Matrix3, UnitQuaternion, Vector3};
use sleipnir::{
    Options, Pose3, Problem, Real, RealMatrix, Rotation3, geman_mcclure_loss, pseudo_huber_loss,
};

/// Projects a tag corner onto the camera's image.
///
/// `camera2field` is the field's pose in the camera frame, and `field2corner` is
/// the corner in field space. Returns the corner's pixel location (u, v) as a
/// 1×2 matrix.
fn project<'p>(camera2field: Pose3<'p, f64>, field2corner: [f64; 3]) -> RealMatrix<'p, f64> {
    // Camera calibration
    let (fx, fy) = (600.0, 600.0);
    let (cx, cy) = (300.0, 150.0);

    // Corner's coordinates in camera frame
    let camera2corner = camera2field * field2corner.map(|x| [x]);
    let (x, y, z) = (camera2corner[0], camera2corner[1], camera2corner[2]);

    RealMatrix::from([[fx * x / z + cx, fy * y / z + cy]])
}

/// Position and rotation of a robot in the field frame.
type PoseValue = (Vector3<f64>, UnitQuaternion<f64>);

/// Finds the robot pose that minimizes the sum of a loss function of the
/// corners' squared reprojection errors, starting from the given initial guess.
///
/// `robot2camera` is the camera's pose in the robot frame. `observations` holds
/// the pixel location (u, v) that each of `field2corners` was seen at.
///
/// # Panics
///
/// Panics if the solver failed.
fn solve(
    robot2camera: Pose3<'static, f64>,
    field2corners: &[[f64; 3]],
    observations: &[[f64; 2]],
    loss: impl for<'p> Fn(Real<'p, f64>) -> Real<'p, f64>,
    (initial_position, initial_rotation): PoseValue,
) -> PoseValue {
    let problem: Problem = Problem::new();

    // Robot pose
    let field2robot = problem.pose3_decision_variable();
    field2robot.set_value(&initial_position, initial_rotation);

    let camera2field = (field2robot * robot2camera).inverse();

    problem.minimize(
        field2corners
            .iter()
            .zip(observations)
            .map(|(&field2corner, &observation)| {
                let error = project(camera2field, field2corner) - [observation];
                loss(error.squared_norm())
            })
            .sum(),
    );

    problem.solve(&Options::default()).unwrap();

    let position = field2robot.translation().values();
    (Vector3::from_vec(position), field2robot.rotation().value())
}

fn main() {
    // Robot is ENU, cameras are SDE
    let robot2camera = Pose3::new(
        [[0.0], [0.0], [0.0]],
        Rotation3::from_quaternion(UnitQuaternion::from_rotation_matrix(
            &nalgebra::Rotation3::from_matrix_unchecked(Matrix3::new(
                0.0, 0.0, 1.0, //
                -1.0, 0.0, 0.0, //
                0.0, -1.0, 0.0,
            )),
        )),
    );

    // Corners of each AprilTag in field space. The tags face the robot (−x).
    // Each tag's corners are in the AprilTag library's order: bottom-left,
    // bottom-right, top-right, then top-left in the image.
    let field2tags = [
        [
            [2.0, -0.31745, 0.51745],
            [2.0, -0.48255, 0.51745],
            [2.0, -0.48255, 0.68255],
            [2.0, -0.31745, 0.68255],
        ],
        [
            [2.4, 0.58255, 0.91745],
            [2.4, 0.41745, 0.91745],
            [2.4, 0.41745, 1.08255],
            [2.4, 0.58255, 1.08255],
        ],
    ];
    let field2corners = field2tags.as_flattened();

    // The robot's true pose, with yaw 10°, pitch −5°, and roll 3°
    let true_position = Vector3::new(0.2, -0.1, 0.5);
    let true_rotation = UnitQuaternion::from_euler_angles(
        3.0_f64.to_radians(),
        -5.0_f64.to_radians(),
        10.0_f64.to_radians(),
    );
    let true_field2robot = Pose3::new(&true_position, Rotation3::from_quaternion(true_rotation));
    let true_camera2field = (true_field2robot * robot2camera).inverse();

    // Pixel locations (u, v) the camera sees the corners at from the true pose
    let mut observations: Vec<[f64; 2]> = field2corners
        .iter()
        .map(|&field2corner| {
            let pixel = project(true_camera2field, field2corner);
            [pixel[0].value(), pixel[1].value()]
        })
        .collect();

    // Glare moves the second tag's top-left corner detection 30 px
    observations[7][0] += 24.0;
    observations[7][1] += 18.0;

    // The pseudo-Huber loss's scale is at least the detection noise, which is
    // about 1 px for AprilTags
    let δ = 1.0;

    // The Geman-McClure loss's scale is a few times the detection noise
    let c = 2.0;

    // The least squares and Huber fits start from the field origin with no
    // rotation. The Geman-McClure fit starts from the Huber fit.
    let field_origin = (Vector3::zeros(), UnitQuaternion::identity());
    let least_squares = solve(
        robot2camera,
        field2corners,
        &observations,
        |r_sq| r_sq,
        field_origin,
    );
    let huber = solve(
        robot2camera,
        field2corners,
        &observations,
        |r_sq| pseudo_huber_loss(r_sq, δ),
        field_origin,
    );
    let geman_mcclure = solve(
        robot2camera,
        field2corners,
        &observations,
        |r_sq| geman_mcclure_loss(r_sq, c),
        huber,
    );

    for (name, (position, q)) in [
        ("Least squares", least_squares),
        ("Huber", huber),
        ("Geman-McClure", geman_mcclure),
    ] {
        let position_error = (position - true_position).norm();
        let rotation_error = q.angle_to(&true_rotation);

        println!("{name}");
        println!("  x = {} m", position.x);
        println!("  y = {} m", position.y);
        println!("  z = {} m", position.z);
        println!("  q = ({}, {}, {}, {})", q.w, q.i, q.j, q.k);
        println!("  position error = {} cm", 100.0 * position_error);
        println!("  rotation error = {}°", rotation_error.to_degrees());
    }
}
