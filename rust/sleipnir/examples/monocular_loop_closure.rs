// Copyright (c) Sleipnir contributors

//! Closes the loop on a monocular visual odometry trajectory whose scale
//! drifted.
//!
//! A single camera can't observe absolute scale, so visual odometry estimates
//! each keyframe's map at a scale that drifts over time. Here the drift is 3%
//! per keyframe. When the camera returns to its starting point, recognizing the
//! place gives a loop closure measurement between the last and first keyframes.
//!
//! A pose graph in SE(3) can only spread the loop closure's error over positions
//! and rotations, which bends the trajectory. A pose graph in Sim(3) gives each
//! keyframe a scale as well, so the scale drift is spread over the trajectory
//! and its shape is recovered (Strasdat et al., "Scale Drift-Aware Large Scale
//! Monocular SLAM", RSS 2010).
//!
//! The camera also has an IMU, which measures the direction of gravity in each
//! keyframe's frame. That's a constraint on each keyframe's rotation that the
//! solver takes directly: the measured up direction, rotated into the world
//! frame, must be within the IMU's accuracy of the world's up axis.

// Greek identifiers match the math
#![allow(mixed_script_confusables, confusable_idents)]

use std::f64::consts::PI;

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::StandardNormal;
use sleipnir::nalgebra::{Quaternion, UnitQuaternion};
use sleipnir::{
    Options, Pose3, Problem, RealMatrix, Rotation3, Similarity3, SimilarityTwist3, UnitVector,
    constrain,
};

/// A relative transform measured between keyframes i and j, expressed in
/// keyframe i's frame.
struct Edge<Transform> {
    /// The index of keyframe i.
    i: usize,

    /// The index of keyframe j.
    j: usize,

    /// The measured relative transform.
    measurement: Transform,
}

/// Number of keyframes. Keyframe N − 1 is back at keyframe 0's place.
const N: usize = 25;

/// Scale drift per keyframe.
const DRIFT: f64 = 1.03;

/// The world's up axis.
const UP: [[f64; 1]; 3] = [[0.0], [0.0], [1.0]];

/// Returns the root mean square position error of a trajectory against the
/// truth.
fn rms_position_error<'p>(
    truth: &[Similarity3<'p, f64>],
    position: impl Fn(usize) -> RealMatrix<'p, f64>,
) -> f64 {
    let total: f64 = truth
        .iter()
        .enumerate()
        .map(|(i, truth)| (position(i) - truth.translation()).squared_norm().value())
        .sum();
    (total / truth.len() as f64).sqrt()
}

/// Returns the largest angle in degrees between the world's up axis in a
/// trajectory's keyframe frames and in the true keyframe frames.
fn max_tilt_error<'p>(
    truth: &[Similarity3<'p, f64>],
    rotation: impl Fn(usize) -> Rotation3<'p, f64>,
) -> f64 {
    truth
        .iter()
        .enumerate()
        .map(|(i, truth)| {
            let true_up = truth.rotation().inverse() * UP;
            let estimated_up = rotation(i).inverse() * UP;
            let cos_error = estimated_up.dot(true_up).value();
            cos_error.min(1.0).acos().to_degrees()
        })
        .fold(0.0, f64::max)
}

fn main() {
    // Accuracy of the IMU's gravity direction
    let imu_accuracy = PI / 180.0;

    // The true trajectory is a 5 m radius loop of road with hills 0.5 m high. The
    // camera faces along the road and pitches with its slope. Keyframe frames are
    // x forward, y left, and z up. true_world2keyframe maps a point in a
    // keyframe's frame to the world frame. Its scale is how many meters one unit
    // of that keyframe's map is, which drifts by 3% per keyframe.
    let true_world2keyframe: Vec<_> = (0..N)
        .map(|i| {
            let θ = 2.0 * PI * i as f64 / (N - 1) as f64;
            let translation = [
                [5.0 * θ.sin()],
                [5.0 * (1.0 - θ.cos())],
                [0.5 * (2.0 * θ).sin()],
            ];
            // Yaw θ, then pitch the nose up by the road's slope angle φ
            let φ = ((2.0 * θ).cos() / 5.0).atan();
            let rotation = UnitQuaternion::from_quaternion(Quaternion::new(
                (θ / 2.0).cos() * (φ / 2.0).cos(),
                (θ / 2.0).sin() * (φ / 2.0).sin(),
                -(θ / 2.0).cos() * (φ / 2.0).sin(),
                (θ / 2.0).sin() * (φ / 2.0).cos(),
            ));
            Similarity3::new(
                translation,
                Rotation3::from_quaternion(rotation),
                i as f64 * DRIFT.ln(),
            )
        })
        .collect();

    // Visual odometry measures the relative position and rotation between
    // consecutive keyframes in the earlier keyframe's map units. It assumes the
    // scale stays the same, so it measures a relative scale of 1.
    let mut sim3_edges: Vec<_> = (0..N - 1)
        .map(|i| {
            let relative = true_world2keyframe[i + 1].relative_to(true_world2keyframe[i]);
            Edge {
                i,
                j: i + 1,
                measurement: Similarity3::new(relative.translation(), relative.rotation(), 0.0),
            }
        })
        .collect();

    // The loop closure aligns the last keyframe's map with the first keyframe's
    // map, which also measures their scale ratio.
    sim3_edges.push(Edge {
        i: N - 1,
        j: 0,
        measurement: true_world2keyframe[0].relative_to(true_world2keyframe[N - 1]),
    });

    // Each measurement has Gaussian noise in its own frame, with standard
    // deviations of 2 cm, 0.01 rad, and 1% scale. The seed is fixed so the
    // results are repeatable.
    let σ_linear = 0.02;
    let σ_angular = 0.01;
    let σ_log_scale = 0.01;
    let mut rng = StdRng::seed_from_u64(42);
    let mut noise = |σ: f64| σ * rng.sample::<f64, _>(StandardNormal);
    for edge in &mut sim3_edges {
        let linear = [σ_linear; 3].map(|σ| [noise(σ)]);
        let angular = [σ_angular; 3].map(|σ| [noise(σ)]);
        let twist = SimilarityTwist3::new(linear, angular, noise(σ_log_scale));
        edge.measurement = edge.measurement * twist.exp();
    }

    // The IMU measures the world's up axis in each keyframe's frame, except the
    // first, with noise of 0.2° per axis before normalization
    let measured_up: Vec<_> = true_world2keyframe[1..]
        .iter()
        .map(|truth| {
            let true_up = truth.rotation().inverse() * UP;
            UnitVector::new(true_up + [0.0035; 3].map(|σ| [noise(σ)]))
        })
        .collect();

    // The SE(3) pose graph uses the same measurements without the scale
    let se3_edges: Vec<_> = sim3_edges
        .iter()
        .map(|&Edge { i, j, measurement }| Edge {
            i,
            j,
            measurement: Pose3::new(measurement.translation(), measurement.rotation()),
        })
        .collect();

    // Chains the odometry for the initial guess. The first keyframe defines the
    // world frame.
    let mut odometry = vec![true_world2keyframe[0]];
    for edge in &sim3_edges[..N - 1] {
        odometry.push(odometry[edge.i] * edge.measurement);
    }

    println!(
        "Odometry RMS position error: {:.4} m",
        rms_position_error(&true_world2keyframe, |i| odometry[i].translation())
    );
    println!(
        "Odometry max tilt error: {:.2}°",
        max_tilt_error(&true_world2keyframe, |i| odometry[i].rotation())
    );

    let options = Options {
        diagnostics: true,
        ..Default::default()
    };

    // SE(3) pose graph
    {
        let problem: Problem = Problem::new();

        // The first keyframe is fixed because it defines the world frame
        let mut world2keyframe = vec![Pose3::new(
            odometry[0].translation(),
            odometry[0].rotation(),
        )];
        for guess in &odometry[1..] {
            let pose = problem.pose3_decision_variable();
            pose.set_value(guess.translation(), guess.rotation().value());
            world2keyframe.push(pose);
        }

        // The error of each edge is the twist from the measurement to the
        // estimated relative pose. Each component is divided by its noise's
        // standard deviation, so the cost is the measurements' negative
        // log-likelihood up to a constant.
        problem.minimize(
            se3_edges
                .iter()
                .map(|&Edge { i, j, measurement }| {
                    let error = world2keyframe[j]
                        .relative_to(world2keyframe[i])
                        .relative_to(measurement)
                        .log();
                    error.linear().squared_norm() / (σ_linear * σ_linear)
                        + error.angular().squared_norm() / (σ_angular * σ_angular)
                })
                .sum(),
        );

        // The IMU's measured up direction, rotated into the world frame, is
        // within the IMU's accuracy of the world's up axis
        for (pose, measured_up) in world2keyframe[1..].iter().zip(&measured_up) {
            let keyframe_up = pose.rotation() * measured_up;
            problem.subject_to(constrain!(keyframe_up.dot(UP) >= imu_accuracy.cos()));
        }

        problem.solve(&options).unwrap();

        println!(
            "SE(3) RMS position error: {:.4} m",
            rms_position_error(&true_world2keyframe, |i| world2keyframe[i].translation())
        );
        println!(
            "SE(3) max tilt error: {:.2}°",
            max_tilt_error(&true_world2keyframe, |i| world2keyframe[i].rotation())
        );
    }

    // Sim(3) pose graph
    {
        let problem: Problem = Problem::new();

        // The first keyframe is fixed because it defines the world frame and its
        // scale
        let mut world2keyframe = vec![odometry[0]];
        for guess in &odometry[1..] {
            let similarity = problem.similarity3_decision_variable();
            similarity.set_value(
                guess.translation(),
                guess.rotation().value(),
                guess.scale().value(),
            );
            world2keyframe.push(similarity);
        }

        // The error of each edge is the similarity twist from the measurement to
        // the estimated relative similarity transform. Each component is divided
        // by its noise's standard deviation, so the cost is the measurements'
        // negative log-likelihood up to a constant.
        problem.minimize(
            sim3_edges
                .iter()
                .map(|&Edge { i, j, measurement }| {
                    let error = world2keyframe[j]
                        .relative_to(world2keyframe[i])
                        .relative_to(measurement)
                        .log();
                    error.linear().squared_norm() / (σ_linear * σ_linear)
                        + error.angular().squared_norm() / (σ_angular * σ_angular)
                        + error.log_scale() * error.log_scale() / (σ_log_scale * σ_log_scale)
                })
                .sum(),
        );

        // The IMU's measured up direction, rotated into the world frame, is
        // within the IMU's accuracy of the world's up axis
        for (similarity, measured_up) in world2keyframe[1..].iter().zip(&measured_up) {
            let keyframe_up = similarity.rotation() * measured_up;
            problem.subject_to(constrain!(keyframe_up.dot(UP) >= imu_accuracy.cos()));
        }

        problem.solve(&options).unwrap();

        println!(
            "Sim(3) RMS position error: {:.4} m",
            rms_position_error(&true_world2keyframe, |i| world2keyframe[i].translation())
        );
        println!(
            "Sim(3) max tilt error: {:.2}°",
            max_tilt_error(&true_world2keyframe, |i| world2keyframe[i].rotation())
        );
        println!(
            "Sim(3) last keyframe scale: {:.4} (true {:.4})",
            world2keyframe[N - 1].scale().value(),
            DRIFT.powi(N as i32 - 1)
        );
    }
}
