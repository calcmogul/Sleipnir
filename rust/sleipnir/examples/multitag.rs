// Copyright (c) Sleipnir contributors

//! Determines a robot's 6-DOF pose from the corner pixel locations of several
//! AprilTags.
//!
//! The robot's pose is a 3D pose decision variable, whose rotation the solver
//! keeps unit length.
//!
//! The pixel locations are parameters, so after the solve, `covariance()` gives
//! the pose's uncertainty from the pixel noise.
//!
//! See robust_multitag for when some detections are wrong.

// Greek identifiers match the math
#![allow(mixed_script_confusables, confusable_idents, non_snake_case)]

use sleipnir::nalgebra::{self, DMatrix, Matrix3, UnitQuaternion};
use sleipnir::{Options, Pose3, Problem, RealMatrix, Rotation3, covariance};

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

fn main() {
    let problem: Problem = Problem::new();

    // Robot pose. Its initial guess is the default, the field origin with no
    // rotation.
    let field2robot = problem.pose3_decision_variable();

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

    let camera2field = (field2robot * robot2camera).inverse();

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

    // The robot's true pose, with yaw 10°, pitch −5°, and roll 3°
    let true_rotation = UnitQuaternion::from_euler_angles(
        3.0_f64.to_radians(),
        -5.0_f64.to_radians(),
        10.0_f64.to_radians(),
    );
    let true_field2robot = Pose3::new(
        [[0.2], [-0.1], [0.5]],
        Rotation3::from_quaternion(true_rotation),
    );
    let true_camera2field = (true_field2robot * robot2camera).inverse();

    // Pixel locations the camera sees the corners at from the true pose. Each row
    // is a corner's (u, v).
    let field2corners = field2tags.as_flattened();
    let observations = problem.real_parameter_matrix(field2corners.len(), 2, 0.0);
    for (i, &field2corner) in field2corners.iter().enumerate() {
        problem.set_value_matrix(
            observations.view(i, ..),
            project(true_camera2field, field2corner),
        );
    }

    // Cost function is square of reprojection error
    problem.minimize(
        field2corners
            .iter()
            .enumerate()
            .map(|(i, &field2corner)| {
                let error = project(camera2field, field2corner) - observations.view(i, ..);
                error.squared_norm()
            })
            .sum(),
    );

    problem
        .solve(&Options {
            diagnostics: true,
            ..Default::default()
        })
        .unwrap();

    let robot_position = field2robot.translation();
    println!("x = {} m", robot_position[0].value());
    println!("y = {} m", robot_position[1].value());
    println!("z = {} m", robot_position[2].value());

    let q = field2robot.rotation().value();
    println!("q = ({}, {}, {}, {})", q.w, q.i, q.j, q.k);

    // The pixel noise is independent with a standard deviation of σ pixels, so
    // the observations' covariance is σ²I
    let σ: f64 = 1.0;
    let n = observations.len();
    let Σ = DMatrix::identity(n, n) * σ * σ;

    // The pose's tangent coordinates are its position in the field frame, then
    // its rotation vector in the robot's frame
    let pose_covariance = covariance(&problem, &field2robot, &observations, &Σ).unwrap();
    let std_dev = pose_covariance.map_diagonal(f64::sqrt);
    println!(
        "position σ = ({}, {}, {}) m",
        std_dev[0], std_dev[1], std_dev[2]
    );
    println!(
        "rotation σ = ({}, {}, {}) rad",
        std_dev[3], std_dev[4], std_dev[5]
    );
}
