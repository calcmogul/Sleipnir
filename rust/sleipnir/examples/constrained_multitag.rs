// Copyright (c) Sleipnir contributors

//! Determines a robot pose from the corner pixel locations of several
//! AprilTags.
//!
//! The robot pose is constrained to be on the floor (z = 0).
//!
//! The pixel locations are parameters, so after the solve, `covariance()` gives
//! the pose's uncertainty from the pixel noise.

// Greek identifiers match the math
#![allow(mixed_script_confusables, confusable_idents, non_snake_case)]

use sleipnir::nalgebra::DMatrix;
use sleipnir::{Options, Pose2, Problem, Real, RealMatrix, Rotation2, covariance};

/// Projects a tag corner onto the camera's image.
///
/// `robot2field` is the field's pose in the robot frame, and `field2corner` is
/// the corner in field space. Returns the corner's pixel location (u, v) as a 1×2 matrix.
fn project<'p>(robot2field: Pose2<'p, f64>, field2corner: [f64; 3]) -> RealMatrix<'p, f64> {
    // Camera calibration
    let (fx, fy) = (600.0, 600.0);
    let (cx, cy) = (300.0, 150.0);

    // Robot is ENU, cameras are SDE
    let robot2camera = RealMatrix::from([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]);

    // Corner's coordinates in robot frame. The robot is on the floor, so only
    // the corner's x and y change.
    let [x, y, z] = field2corner;
    let robot2corner_xy = robot2field * [[x], [y]];
    let robot2corner = RealMatrix::from([[robot2corner_xy[0]], [robot2corner_xy[1]], [z.into()]]);

    // Corner's coordinates in camera frame
    let camera2corner = robot2camera.transpose() * robot2corner;
    let (x, y, z) = (camera2corner[0], camera2corner[1], camera2corner[2]);

    RealMatrix::from([[fx * x / z + cx, fy * y / z + cy]])
}

fn main() {
    let problem: Problem = Problem::new();

    // Robot pose. The robot is on the floor, so its pose is 2D.
    let field2robot = problem.pose2_decision_variable();

    // Corners of each AprilTag in field space. The tags face the robot (−x).
    // Each tag's corners are in the AprilTag library's order: bottom-left,
    // bottom-right, top-right, then top-left in the image.
    let field2tags = [
        [
            [2.0, 0.08255, 0.2349],
            [2.0, -0.08255, 0.2349],
            [2.0, -0.08255, 0.4],
            [2.0, 0.08255, 0.4],
        ],
        [
            [2.4, 0.58255, 0.31745],
            [2.4, 0.41745, 0.31745],
            [2.4, 0.41745, 0.48255],
            [2.4, 0.58255, 0.48255],
        ],
    ];

    // The robot's true pose
    let true_field2robot = Pose2::new([[0.0], [0.0]], Rotation2::new(0.0));

    // Pixel locations the camera sees the corners at from the true pose. Each row
    // is a corner's (u, v).
    let field2corners = field2tags.as_flattened();
    let observations = problem.real_parameter_matrix(field2corners.len(), 2, 0.0);
    for (i, &field2corner) in field2corners.iter().enumerate() {
        problem.set_value_matrix(
            observations.view(i, ..),
            project(true_field2robot.inverse(), field2corner),
        );
    }

    // Initial guess at robot pose. We expect the robot to converge to its true
    // pose.
    field2robot.set_value([[-0.1], [0.0]], 0.2);

    let robot2field = field2robot.inverse();

    // Cost
    let mut cost = Real::from(0.0);
    for (i, &field2corner) in field2corners.iter().enumerate() {
        let expected = project(robot2field, field2corner);
        let observed = observations.view(i, ..);

        println!(
            "Expected (u, v) ({}, {}), saw ({}, {})",
            expected[0].value(),
            expected[1].value(),
            observed[0].value(),
            observed[1].value()
        );

        // Cost function is square of reprojection error
        cost += (expected - observed).squared_norm();
    }

    problem.minimize(cost);

    problem
        .solve(&Options {
            diagnostics: true,
            ..Default::default()
        })
        .unwrap();

    let translation = field2robot.translation();
    println!("x = {} m", translation[0].value());
    println!("y = {} m", translation[1].value());
    println!("θ = {} rad", field2robot.rotation().value());

    // The pixel noise is independent with a standard deviation of σ pixels, so
    // the observations' covariance is σ²I
    let σ: f64 = 1.0;
    let n = observations.len();
    let Σ = DMatrix::identity(n, n) * σ * σ;

    // The pose's tangent coordinates are its position in the field frame, then
    // its angle
    let pose_covariance = covariance(&problem, &field2robot, &observations, &Σ).unwrap();
    let std_dev = pose_covariance.map_diagonal(f64::sqrt);
    println!("position σ = ({}, {}) m", std_dev[0], std_dev[1]);
    println!("rotation σ = {} rad", std_dev[2]);
}
