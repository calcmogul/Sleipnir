// Copyright (c) Sleipnir contributors

#![allow(mixed_script_confusables, confusable_idents)]

use std::time::Duration;

use sleipnir::{
    DynamicsResult, DynamicsType, ExpressionType, Ocp, OcpConfig, Options, Pose2, Problem, Real,
    RealMatrix, Rotation2, Rotation3, SolveStatus, TimestepMethod, TranscriptionMethod, Twist2,
    constrain, cross, rk4,
};

/// Solver tolerance multiples, like the C++ tests' solution_tolerance().
fn tolerance(multiple: f64) -> f64 {
    multiple * Options::<f64>::default().tolerance
}

fn degenerate_tolerance(multiple: f64) -> f64 {
    multiple * Options::<f64>::default().tolerance.sqrt()
}

/// Optimal trajectory for xₖ₊₁ = A xₖ + B uₖ tracking r from 0 with
/// |u| ≤ u_max: saturate until one step can land on r, then hold it.
fn optimal_flywheel_trajectory(
    a: f64,
    b: f64,
    r: f64,
    u_max: f64,
    n: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut x = vec![0.0; n + 1];
    let mut u = vec![0.0; n];
    for k in 0..n {
        if a * x[k] + b * u_max < r {
            u[k] = u_max;
            x[k + 1] = a * x[k] + b * u_max;
        } else {
            u[k] = (r - a * x[k]) / b;
            x[k + 1] = r;
        }
    }
    (x, u)
}

/// Port of the C++ library's OCP flywheel test.
fn flywheel_test(
    dynamics: impl Fn(f64, f64) -> (f64, f64),
    dynamics_type: DynamicsType,
    transcription_method: TranscriptionMethod,
) {
    const N: usize = 1000;
    let dt = Duration::from_millis(5);
    let (a, b) = (-1.0_f64, 1.0);
    let a_discrete = (a * dt.as_secs_f64()).exp();
    let b_discrete = (1.0 - a_discrete) * b;
    let r = 10.0;
    let (coeff_x, coeff_u) = dynamics(a, b);

    let problem: Problem = Problem::new();
    let ocp = Ocp::new(
        &problem,
        1,
        OcpConfig {
            dynamics_type,
            transcription_method,
            ..OcpConfig::new(1, dt, N)
        },
        |x, u| x * coeff_x + u * coeff_u,
    );
    ocp.constrain_initial_state(0.0);
    ocp.set_upper_input_bound(12.0);
    ocp.set_lower_input_bound(-12.0);

    problem.minimize(ocp.x().iter().map(|x| (r - x[0]).powf(2.0)).sum());

    assert_eq!(problem.cost_function_type(), ExpressionType::Quadratic);
    if transcription_method == TranscriptionMethod::SingleShooting {
        // The initial state is set directly instead of constrained
        assert_eq!(problem.equality_constraint_type(), ExpressionType::None);
    } else {
        assert_eq!(problem.equality_constraint_type(), ExpressionType::Linear);
    }
    assert_eq!(problem.inequality_constraint_type(), ExpressionType::Linear);

    assert_eq!(
        problem.solve(&Options::default()),
        Ok(SolveStatus::Success),
        "{transcription_method:?} {dynamics_type:?}"
    );

    let (x_ref, u_ref) = optimal_flywheel_trajectory(a_discrete, b_discrete, r, 12.0, N);
    let x: Vec<_> = ocp.x().iter().map(|x| x[0].value()).collect();
    let u: Vec<_> = ocp.u().iter().map(|u| u[0].value()).collect();
    assert!(x[0].abs() <= tolerance(1.0));
    for k in 0..=N {
        if transcription_method == TranscriptionMethod::HermiteSimpsonCollocation {
            // Spline inputs chatter after leaving saturation, so the solution
            // is degenerate
            assert!(
                (x[k] - x_ref[k]).abs() <= degenerate_tolerance(5.0),
                "k = {k}: {} vs {}",
                x[k],
                x_ref[k]
            );
            if k < N {
                assert!((u[k] - u_ref[k]).abs() <= 20.0, "k = {k}");
            }
        } else {
            assert!(
                (x[k] - x_ref[k]).abs() <= tolerance(1000.0),
                "{transcription_method:?} k = {k}: {} vs {}",
                x[k],
                x_ref[k]
            );
            if k < N {
                // The cost depends on uₖ only through Buₖ
                assert!(
                    (b_discrete * (u[k] - u_ref[k])).abs() <= tolerance(1000.0),
                    "{transcription_method:?} k = {k}"
                );
            }
        }
    }
}

#[test]
fn flywheel_explicit() {
    for method in [
        TranscriptionMethod::DirectTranscription,
        TranscriptionMethod::HermiteSimpsonCollocation,
        TranscriptionMethod::RadauCollocation,
        TranscriptionMethod::SingleShooting,
    ] {
        flywheel_test(|a, b| (a, b), DynamicsType::ExplicitOde, method);
    }
}

#[test]
fn flywheel_discrete() {
    let dt = 0.005_f64;
    let a_discrete = (-dt).exp();
    let b_discrete = 1.0 - a_discrete;
    for method in [
        TranscriptionMethod::DirectTranscription,
        TranscriptionMethod::SingleShooting,
    ] {
        flywheel_test(
            |_, _| (a_discrete, b_discrete),
            DynamicsType::Discrete,
            method,
        );
    }
}

/// Minimum-time double integrator rest-to-rest move of 1 m with |u| ≤ 1,
/// whose optimum is bang-bang with total time 2 s. RK4 is exact for it.
#[test]
fn minimum_time() {
    const N: usize = 20;
    for transcription_method in [
        TranscriptionMethod::DirectTranscription,
        TranscriptionMethod::RadauCollocation,
        TranscriptionMethod::SingleShooting,
    ] {
        let problem: Problem = Problem::new();
        let ocp = Ocp::new(
            &problem,
            2,
            OcpConfig {
                timestep_method: TimestepMethod::VariableSingle,
                transcription_method,
                ..OcpConfig::new(1, Duration::from_millis(100), N)
            },
            |x, u| RealMatrix::from([[x[1], u[0]]]).transpose(),
        );
        ocp.constrain_initial_state([[0.0], [0.0]]);
        ocp.constrain_final_state([[1.0], [0.0]]);
        ocp.set_lower_input_bound(-1.0);
        ocp.set_upper_input_bound(1.0);
        ocp.set_min_timestep(Duration::from_millis(1));
        ocp.set_max_timestep(Duration::from_millis(500));

        let total_time = ocp.dt().view(0, ..N).sum();
        problem.minimize(total_time);

        assert_eq!(
            problem.solve(&Options::default()),
            Ok(SolveStatus::Success),
            "{transcription_method:?}"
        );
        assert!(
            (total_time.value() - 2.0).abs() < 1e-4,
            "{transcription_method:?}: T = {}",
            total_time.value()
        );
        let x = ocp.final_state().values();
        assert!((x[0] - 1.0).abs() < 1e-6 && x[1].abs() < 1e-6, "{x:?}");
    }
}

/// Port of the C++ library's double integrator OCP test with variable timesteps.
#[test]
fn double_integrator_variable_timestep() {
    const N: usize = 3;
    let velocity = 2.0; // m/s

    // Unevenly spaced, so each timestep has a different duration
    let waypoints = [0.0, 1.0, 4.0, 6.0]; // m

    // Hermite-Simpson collocation is omitted because its linear inputs allow
    // local minima
    for transcription_method in [
        TranscriptionMethod::DirectTranscription,
        TranscriptionMethod::RadauCollocation,
        TranscriptionMethod::SingleShooting,
    ] {
        let problem: Problem = Problem::new();
        let ocp = Ocp::new(
            &problem,
            2,
            OcpConfig {
                timestep_method: TimestepMethod::Variable,
                transcription_method,
                ..OcpConfig::new(1, Duration::from_secs(1), N)
            },
            |x, u| RealMatrix::from([[x[1]], [u[0]]]),
        );

        // Initial guess
        if transcription_method != TranscriptionMethod::SingleShooting {
            for (k, x) in ocp.x().iter().enumerate() {
                problem.set_initial(x[0], waypoints[k]);
                problem.set_initial(x[1], velocity);
            }
        }

        // Pass through one waypoint per timestep at a constant velocity
        ocp.constrain_initial_state([[waypoints[0]], [velocity]]);
        for (x, waypoint) in ocp.x().iter().zip(waypoints).skip(1) {
            problem.subject_to(constrain!(x == [[waypoint], [velocity]]));
        }

        ocp.set_min_timestep(Duration::from_millis(100));
        ocp.set_max_timestep(Duration::from_secs(5));

        // Minimize sum squared inputs. The optimal input is zero because the
        // velocity is constant.
        problem.minimize(ocp.u().iter().map(RealMatrix::squared_norm).sum());

        assert_eq!(problem.cost_function_type(), ExpressionType::Quadratic);
        assert_eq!(
            problem.equality_constraint_type(),
            ExpressionType::Nonlinear
        );
        assert_eq!(problem.inequality_constraint_type(), ExpressionType::Linear);

        assert_eq!(
            problem.solve(&Options::default()),
            Ok(SolveStatus::Success),
            "{transcription_method:?}"
        );

        let assert_near = |name: &str, k: usize, actual: f64, expected: f64| {
            assert!(
                (actual - expected).abs() <= tolerance(1.0),
                "{transcription_method:?} {name} at k = {k}: {actual} vs {expected}"
            );
        };
        for (k, waypoint) in waypoints.into_iter().enumerate() {
            assert_near("position", k, ocp.x()[k][0].value(), waypoint);
            assert_near("velocity", k, ocp.x()[k][1].value(), velocity);
            assert_near("input", k, ocp.u()[k][0].value(), 0.0);
        }
        for k in 0..N {
            let expected = (waypoints[k + 1] - waypoints[k]) / velocity;
            assert_near("timestep", k, ocp.dt()[k].value(), expected);
        }
    }
}

#[test]
fn variable_single_timestep_shares_one_variable() {
    let problem: Problem = Problem::new();
    let ocp = Ocp::new(
        &problem,
        1,
        OcpConfig {
            timestep_method: TimestepMethod::VariableSingle,
            ..OcpConfig::new(1, Duration::from_millis(50), 4)
        },
        |x, u| x + u,
    );
    // 1 timestep, 5 inputs, 5 states
    assert_eq!(problem.decision_variables().len(), 11);
    assert!(ocp.dt().values().iter().all(|&dt| dt == 0.05));
}

#[test]
fn for_each_step() {
    let problem: Problem = Problem::new();
    let ocp = Ocp::new(
        &problem,
        1,
        OcpConfig::new(1, Duration::from_millis(250), 4),
        |_, u| u.clone(),
    );

    let mut steps = 0;
    ocp.for_each_step(|x, u| {
        assert_eq!((x.rows(), u.rows()), (1, 1));
        problem.subject_to(constrain!(x <= 0.5));
        steps += 1;
    });
    assert_eq!(steps, 5);

    let mut times = Vec::new();
    ocp.for_each_step_with_time(|t, _, _, dt| {
        assert_eq!(dt.value(), 0.25);
        times.push(t.value());
    });
    assert_eq!(times, [0.0, 0.25, 0.5, 0.75, 1.0]);

    // Maximize the final state subject to the per-step bound
    ocp.constrain_initial_state(0.0);
    problem.maximize(ocp.final_state()[0]);
    ocp.set_upper_input_bound(1.0);
    assert_eq!(problem.solve(&Options::default()), Ok(SolveStatus::Success));
    assert!((ocp.final_state()[0].value() - 0.5).abs() < 1e-6);
}

#[test]
fn for_each_step_includes_radau_stages() {
    let problem: Problem = Problem::new();
    let ocp = Ocp::new(
        &problem,
        1,
        OcpConfig {
            transcription_method: TranscriptionMethod::RadauCollocation,
            ..OcpConfig::new(1, Duration::from_secs(1), 2)
        },
        |_, u| u.clone(),
    );

    // 3 states, 3 inputs, and 2 interior states per timestep
    assert_eq!(problem.decision_variables().len(), 10);

    let mut times = Vec::new();
    ocp.for_each_step_with_time(|t, _, _, _| times.push(t.value()));
    let c = [(4.0 - 6.0_f64.sqrt()) / 10.0, (4.0 + 6.0_f64.sqrt()) / 10.0];
    assert_eq!(times, [0.0, c[0], c[1], 1.0, 1.0 + c[0], 1.0 + c[1], 2.0]);

    let mut steps = 0;
    ocp.for_each_step(|_, _| steps += 1);
    assert_eq!(steps, 7);
}

/// ẋ = 4t³ + u − dt with uₖ = dtₖ integrates to x(2) = 16 with the input held
/// constant over each timestep, which every method computes exactly.
#[test]
fn time_varying_dynamics() {
    for (timestep_method, transcription_method) in [
        TimestepMethod::Fixed,
        TimestepMethod::VariableSingle,
        TimestepMethod::Variable,
    ]
    .into_iter()
    .flat_map(|timestep| {
        [
            TranscriptionMethod::DirectTranscription,
            TranscriptionMethod::HermiteSimpsonCollocation,
            TranscriptionMethod::RadauCollocation,
            TranscriptionMethod::SingleShooting,
        ]
        .map(|transcription| (timestep, transcription))
    }) {
        const N: usize = 4;
        let problem: Problem = Problem::new();
        let ocp = Ocp::new_with_time(
            &problem,
            1,
            OcpConfig {
                timestep_method,
                transcription_method,
                ..OcpConfig::new(1, Duration::from_millis(500), N)
            },
            |t, _, u, dt| RealMatrix::from([[4.0 * t * t * t + u[0] - dt]]),
        );
        ocp.constrain_initial_state(0.0);
        // Cancel dt with the input
        for (k, u) in ocp.u().iter().enumerate() {
            problem.subject_to(constrain!(u[0] == ocp.dt()[k]));
        }
        if timestep_method != TimestepMethod::Fixed {
            // Uneven timesteps when they're independent
            let dts = match timestep_method {
                TimestepMethod::Variable => vec![0.4, 0.6, 0.3, 0.7, 0.5],
                _ => vec![0.5],
            };
            for (k, dt) in dts.into_iter().enumerate() {
                problem.subject_to(constrain!(ocp.dt()[k] == dt));
            }
        }

        let label = format!("{timestep_method:?} {transcription_method:?}");
        assert_eq!(
            problem.solve(&Options::default()),
            Ok(SolveStatus::Success),
            "{label}"
        );

        // Hermite-Simpson's input varies linearly from dtₖ to dtₖ₊₁ instead of
        // holding at dtₖ, which adds Σₖ dtₖ(dtₖ₊₁ − dtₖ)/2 to x(2)
        let expected = if transcription_method == TranscriptionMethod::HermiteSimpsonCollocation {
            let dt = ocp.dt().values();
            16.0 + (0..N)
                .map(|k| dt[k] * (dt[k + 1] - dt[k]) / 2.0)
                .sum::<f64>()
        } else {
            16.0
        };
        let x = ocp.final_state()[0].value();
        assert!((x - expected).abs() < 1e-6, "{label}: {x} vs {expected}");
    }
}

#[test]
fn single_shooting_initial_state() {
    let problem: Problem = Problem::new();
    let ocp = Ocp::new(
        &problem,
        2,
        OcpConfig {
            transcription_method: TranscriptionMethod::SingleShooting,
            dynamics_type: DynamicsType::Discrete,
            ..OcpConfig::new(1, Duration::from_millis(100), 3)
        },
        |x, u| x + RealMatrix::from([[u[0]], [u[0] * 2.0]]),
    );

    // Constant initial states are set, not constrained
    ocp.constrain_initial_state([[1.0], [2.0]]);
    assert!(problem.equality_constraints().is_empty());
    assert_eq!(ocp.initial_state().values(), [1.0, 2.0]);

    for u in &ocp.u()[..3] {
        problem.set_initial(u[0], 1.0);
    }
    assert_eq!(ocp.final_state().values(), [4.0, 8.0]);

    // The initial state isn't a decision variable
    assert_eq!(problem.decision_variables().len(), 4);

    // Changing the initial state changes the trajectory
    ocp.constrain_initial_state(0.0);
    assert_eq!(ocp.final_state().values(), [3.0, 6.0]);
}

#[test]
fn single_shooting_variable_initial_state_is_constrained() {
    let problem: Problem = Problem::new();
    let start = problem.real_decision_variable();
    let ocp = Ocp::new(
        &problem,
        1,
        OcpConfig {
            transcription_method: TranscriptionMethod::SingleShooting,
            ..OcpConfig::new(1, Duration::from_millis(100), 3)
        },
        |_, u| u.clone(),
    );
    ocp.constrain_initial_state(start);
    assert_eq!(problem.equality_constraints().len(), 1);
}

#[test]
#[should_panic(expected = "collocation requires an explicit ODE")]
fn collocation_requires_explicit_ode() {
    let problem: Problem = Problem::new();
    let _ = Ocp::new(
        &problem,
        1,
        OcpConfig {
            dynamics_type: DynamicsType::Discrete,
            transcription_method: TranscriptionMethod::HermiteSimpsonCollocation,
            ..OcpConfig::new(1, Duration::from_millis(5), 10)
        },
        |x, _| x.clone(),
    );
}

#[test]
#[should_panic(expected = "dynamics must return a 2×1 matrix, got 1×1")]
fn dynamics_shape_mismatch_panics() {
    let problem: Problem = Problem::new();
    let _ = Ocp::new(
        &problem,
        2,
        OcpConfig::new(1, Duration::from_millis(5), 10),
        |_, u| u.clone(),
    );
}

#[test]
#[should_panic(expected = "state must be a scalar or a 2×1 matrix, got 1×2")]
fn initial_state_shape_mismatch_panics() {
    let problem: Problem = Problem::new();
    let ocp = Ocp::new(
        &problem,
        2,
        OcpConfig::new(1, Duration::from_millis(5), 10),
        |x, _| x.clone(),
    );
    ocp.constrain_initial_state([[1.0, 2.0]]);
}

const TRANSCRIPTION_METHODS: [TranscriptionMethod; 4] = [
    TranscriptionMethod::DirectTranscription,
    TranscriptionMethod::HermiteSimpsonCollocation,
    TranscriptionMethod::RadauCollocation,
    TranscriptionMethod::SingleShooting,
];

/// Port of the C++ library's attitude kinematics test.
fn attitude_kinematics_test<'p, R: DynamicsResult<'p, f64, Rotation3<'p, f64>>>(
    problem: &'p Problem,
    dynamics: impl Fn(&Rotation3<'p, f64>, &RealMatrix<'p, f64>, Real<'p, f64>) -> R,
    dynamics_type: DynamicsType,
    transcription_method: TranscriptionMethod,
) {
    // Rotate from the identity to a target in N steps with the least angular
    // velocity effort, which is a constant angular velocity
    const N: usize = 10;
    let rvec = [[0.5], [2.0], [-1.0]];

    let ocp = Ocp::new_with_states_and_time(
        problem,
        |problem| problem.rotation3_decision_variable(),
        OcpConfig {
            dynamics_type,
            transcription_method,
            ..OcpConfig::new(3, Duration::from_millis(100), N)
        },
        |_, x, u, dt| dynamics(x, u, dt),
    );
    ocp.constrain_initial_state(Rotation3::identity());
    ocp.constrain_final_state(Rotation3::from_rotation_vector(rvec));

    // Hermite-Simpson collocation interpolates linearly between inputs, so
    // integrate the cost with the trapezoidal rule
    let u = ocp.u();
    problem.minimize(
        if transcription_method == TranscriptionMethod::HermiteSimpsonCollocation {
            (0..N)
                .map(|k| (u[k].squared_norm() + u[k + 1].squared_norm()) * 0.5)
                .sum()
        } else {
            u.iter().map(RealMatrix::squared_norm).sum()
        },
    );

    assert_eq!(problem.solve(&Options::default()), Ok(SolveStatus::Success));
    assert_eq!(ocp.x().len(), N + 1);
    for u in &u[..N] {
        for (u, [expected]) in u.values().into_iter().zip(rvec) {
            assert!((u - expected).abs() < tolerance(10.0));
        }
    }
}

#[test]
fn attitude_kinematics() {
    for method in TRANSCRIPTION_METHODS {
        attitude_kinematics_test(
            &Problem::new(),
            |_, u, _| u.clone(),
            DynamicsType::ExplicitOde,
            method,
        );
    }
    for method in [
        TranscriptionMethod::DirectTranscription,
        TranscriptionMethod::SingleShooting,
    ] {
        attitude_kinematics_test(
            &Problem::new(),
            |x, u, dt| *x * Rotation3::from_rotation_vector(u * dt),
            DynamicsType::Discrete,
            method,
        );
    }
}

/// Rotation and angular velocity in the body frame.
type Attitude<'p> = (Rotation3<'p, f64>, RealMatrix<'p, f64>);

/// Euler's equation in the body frame, ω̇ = J⁻¹(τ − ω × Jω).
fn attitude_dynamics<'p>(
    (_, ω): &Attitude<'p>,
    τ: &RealMatrix<'p, f64>,
) -> (RealMatrix<'p, f64>, RealMatrix<'p, f64>) {
    let j_ω = RealMatrix::from([[ω[0]], [ω[1] * 2.0], [ω[2] * 3.0]]);
    let torque = τ - cross(ω.clone(), j_ω);
    let acceleration = [[torque[0]], [torque[1] / 2.0], [torque[2] / 3.0]];
    (ω.clone(), acceleration.into())
}

#[test]
fn tumbling_rigid_body() {
    // Spins mostly around the intermediate axis, which is unstable, so the body
    // tumbles and its rotation axis changes
    let x_initial: Attitude<'static> = (Rotation3::identity(), [[0.8], [4.0], [0.8]].into());
    let mut x_final = x_initial.clone();
    for _ in 0..200 {
        x_final = rk4(attitude_dynamics, &x_final, &RealMatrix::zeros(3, 1), 0.005);
    }

    for transcription_method in TRANSCRIPTION_METHODS {
        // Final state's error after N timesteps over 1 s
        let [error_2, error_4] = [2, 4].map(|n| {
            let problem: Problem = Problem::new();
            let ocp = Ocp::new_with_states(
                &problem,
                |problem| {
                    (
                        problem.rotation3_decision_variable(),
                        problem.real_decision_variable_matrix(3, 1),
                    )
                },
                OcpConfig {
                    transcription_method,
                    ..OcpConfig::new(3, Duration::from_secs(1) / n, n as usize)
                },
                attitude_dynamics,
            );
            ocp.constrain_initial_state(x_initial.clone());

            // The optimal torque is zero because the final state is free
            problem.minimize(ocp.u().iter().map(RealMatrix::squared_norm).sum());
            assert_eq!(problem.solve(&Options::default()), Ok(SolveStatus::Success));

            let (r, ω) = ocp.final_state();
            let r_error = r.relative_to(x_final.0).to_vector();
            let ω_error = ω - &x_final.1;
            r_error
                .iter()
                .chain(&ω_error)
                .fold(0.0_f64, |max, x| max.max(x.value().abs()))
        });

        // Every transcription method is at least 4th-order accurate
        let order = (error_2 / error_4).log2();
        assert!(order > 3.5, "{transcription_method:?} has order {order}");
    }
}

/// Port of the C++ library's differential drive OCP test, whose state is a pose
/// and the wheel velocities.
#[test]
fn differential_drive() {
    const N: usize = 50;
    const TRACKWIDTH: f64 = 0.699;
    let (kv_linear, ka_linear) = (3.02, 0.642);
    let (kv_angular, ka_angular) = (1.382, 0.08495);
    let a1 = -(kv_linear / ka_linear + kv_angular / ka_angular) / 2.0;
    let a2 = -(kv_linear / ka_linear - kv_angular / ka_angular) / 2.0;
    let b1 = 0.5 / ka_linear + 0.5 / ka_angular;
    let b2 = 0.5 / ka_linear - 0.5 / ka_angular;

    // Total times differ between methods only by their integration errors
    let mut times = Vec::new();
    for transcription_method in [
        TranscriptionMethod::DirectTranscription,
        TranscriptionMethod::RadauCollocation,
    ] {
        let problem: Problem = Problem::new();
        let min_timestep = Duration::from_millis(50);
        let ocp = Ocp::new_with_states(
            &problem,
            |problem| {
                (
                    problem.pose2_decision_variable(),
                    problem.real_decision_variable_matrix(2, 1),
                )
            },
            OcpConfig {
                timestep_method: TimestepMethod::VariableSingle,
                transcription_method,
                ..OcpConfig::new(2, min_timestep, N)
            },
            |(_, v), u| {
                // The wheels can't slip sideways, so the velocity in the pose's
                // frame has no y component
                let twist = Twist2::new(
                    [[(v[0] + v[1]) / 2.0], [0.0.into()]],
                    (v[1] - v[0]) / TRACKWIDTH,
                );
                (twist, [[a1, a2], [a2, a1]] * v + [[b1, b2], [b2, b1]] * u)
            },
        );

        for (k, (pose, _)) in ocp.x().iter().enumerate() {
            let position = k as f64 / (N + 1) as f64;
            pose.set_value([[position], [position]], 0.0);
        }

        let x_final = Pose2::new([[1.0], [1.0]], Rotation2::new(0.0));
        ocp.constrain_initial_state((Pose2::identity(), 0.0));
        ocp.constrain_final_state((x_final, 0.0));
        ocp.set_lower_input_bound(-12.0);
        ocp.set_upper_input_bound(12.0);
        ocp.set_min_timestep(min_timestep);
        ocp.set_max_timestep(Duration::from_secs(3));
        problem.minimize(ocp.dt().sum());

        assert_eq!(problem.solve(&Options::default()), Ok(SolveStatus::Success));

        let (pose, velocity) = ocp.final_state();
        for (x, expected) in pose
            .to_matrix()
            .values()
            .into_iter()
            .zip(x_final.to_matrix().values())
        {
            assert!((x - expected).abs() < tolerance(2.0));
        }
        assert!(velocity.values().iter().all(|v| v.abs() < tolerance(1.0)));
        times.push(ocp.dt()[0].value());
    }
    assert!((times[0] - times[1]).abs() < 5e-3, "{times:?}");
}

#[test]
#[should_panic(expected = "dynamics_type doesn't match what the dynamics return")]
fn dynamics_type_mismatch_panics() {
    let problem: Problem = Problem::new();
    let _ = Ocp::new_with_states(
        &problem,
        |problem| problem.rotation2_decision_variable(),
        OcpConfig {
            dynamics_type: DynamicsType::Discrete,
            ..OcpConfig::new(1, Duration::from_millis(100), 3)
        },
        |_, u| u[0],
    );
}
