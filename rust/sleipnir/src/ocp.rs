// Copyright (c) Sleipnir contributors

//! Optimal control problems.

use std::time::Duration;

use crate::rk4::{broadcast, displacement_rate, linear_combination, rk4_with_time};
use crate::{
    ConstraintOperand, DynamicsResult, EqualityConstraints, Problem, Real, RealMatrix, Scalar,
    State, StateDerivative, StateValue, constrain,
};

/// Form of an [`Ocp`]'s dynamics function.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DynamicsType {
    /// Explicit ODE, dx/dt = f(t, x, u).
    #[default]
    ExplicitOde,
    /// Discrete state transition function, xₖ₊₁ = f(t, xₖ, uₖ).
    Discrete,
}

/// How an [`Ocp`]'s timesteps are chosen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TimestepMethod {
    /// The timestep is a fixed constant.
    #[default]
    Fixed,
    /// The timesteps vary as independent decision variables.
    Variable,
    /// The timesteps are equal but vary as a single decision variable.
    VariableSingle,
}

/// How an [`Ocp`] constrains its trajectory to the dynamics.
///
/// <https://underactuated.mit.edu/trajopt.html> describes each method.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TranscriptionMethod {
    /// The state at each knot point is made of decision variables constrained to
    /// the integrated dynamics from the previous knot point. The input is held
    /// constant over each timestep.
    ///
    /// This supports explicit ODEs and discrete dynamics. Explicit ODEs are
    /// integrated with 4th-order Runge-Kutta, which is unstable when the
    /// timestep exceeds 2.785 times the system's fastest time constant.
    #[default]
    DirectTranscription,
    /// The trajectory is modeled as a series of cubic polynomials where the
    /// centerpoint slope is constrained. The input varies linearly between knot
    /// points. This is often just called direct collocation.
    ///
    /// This requires [`DynamicsType::ExplicitOde`]. It's stable at timesteps
    /// too long for 4th-order Runge-Kutta, but doesn't damp dynamics much
    /// faster than the timestep.
    HermiteSimpsonCollocation,
    /// The trajectory is modeled as a series of cubic polynomials, one per
    /// timestep, that satisfy the dynamics at the timestep's three Radau IIA
    /// collocation points. The input is held constant over each timestep. The
    /// states at the two interior collocation points are extra decision
    /// variables.
    ///
    /// This requires [`DynamicsType::ExplicitOde`]. It's stable for any
    /// timestep and damps dynamics much faster than the timestep.
    RadauCollocation,
    /// The state at each knot point is an explicit function of the initial
    /// state and all previous inputs. The input is held constant over each
    /// timestep.
    ///
    /// This supports explicit ODEs and discrete dynamics. Explicit ODEs are
    /// integrated with 4th-order Runge-Kutta, which is unstable when the
    /// timestep exceeds 2.785 times the system's fastest time constant.
    SingleShooting,
}

/// [`Ocp`] settings.
///
/// ```
/// use std::time::Duration;
///
/// use sleipnir::{OcpConfig, TranscriptionMethod};
///
/// let config = OcpConfig {
///     transcription_method: TranscriptionMethod::RadauCollocation,
///     ..OcpConfig::new(1, Duration::from_millis(20), 50)
/// };
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OcpConfig {
    /// Number of inputs.
    pub num_inputs: usize,
    /// Timestep, or the initial timestep with a variable timestep method.
    pub dt: Duration,
    /// Number of timesteps. There are `num_steps + 1` knot points.
    pub num_steps: usize,
    /// Form of the dynamics function.
    pub dynamics_type: DynamicsType,
    /// How timesteps are chosen.
    pub timestep_method: TimestepMethod,
    /// How the trajectory is constrained to the dynamics.
    pub transcription_method: TranscriptionMethod,
}

impl OcpConfig {
    /// Creates settings with an explicit ODE, fixed timesteps, and direct
    /// transcription.
    pub fn new(num_inputs: usize, dt: Duration, num_steps: usize) -> Self {
        Self {
            num_inputs,
            dt,
            num_steps,
            dynamics_type: DynamicsType::default(),
            timestep_method: TimestepMethod::default(),
            transcription_method: TranscriptionMethod::default(),
        }
    }
}

/// Optimal control problem (OCP): states, inputs, and timesteps added to a
/// [`Problem`] and constrained to follow system dynamics.
///
/// The trajectory is divided into `num_steps` timesteps. The `num_steps + 1`
/// times at their ends are called knot points. The state x and input u are
/// defined at each knot point.
///
/// Add a cost and other constraints to the problem, then solve it.
///
/// `X` is the type of x. It's a column vector by default, and
/// [`new_with_states`](Self::new_with_states) supports the other [`State`]s, like
/// rotations and poses.
///
/// ```
/// use std::time::Duration;
///
/// use sleipnir::{Ocp, OcpConfig, Options, Problem, SolveStatus};
///
/// // Flywheel, dx/dt = −x + u, driven from rest toward 10 with |u| ≤ 12
/// let problem: Problem = Problem::new();
/// let ocp = Ocp::new(
///     &problem,
///     1,
///     OcpConfig::new(1, Duration::from_millis(5), 100),
///     |x, u| -x + u,
/// );
/// ocp.constrain_initial_state(0.0);
/// ocp.set_lower_input_bound(-12.0);
/// ocp.set_upper_input_bound(12.0);
///
/// problem.minimize(ocp.x().iter().map(|x| (x[0] - 10.0).powf(2.0)).sum());
/// assert_eq!(problem.solve(&Options::default()), Ok(SolveStatus::Success));
/// assert!((ocp.u()[0][0].value() - 12.0).abs() < 1e-6);
/// ```
pub struct Ocp<'p, S: Scalar, X = RealMatrix<'p, S>> {
    problem: &'p Problem<S>,
    num_inputs: usize,
    num_steps: usize,
    x: Vec<X>,
    u: Vec<RealMatrix<'p, S>>,
    dt: RealMatrix<'p, S>,
    /// States at the two interior collocation points of each timestep for Radau
    /// collocation.
    stage_x: Vec<[X; 2]>,
}

/// Dynamics f(t, x, u, dt).
type Dynamics<'a, 'p, S, X, R> =
    dyn FnMut(Real<'p, S>, &X, &RealMatrix<'p, S>, Real<'p, S>) -> R + 'a;

/// Returns the three-stage Radau IIA collocation points on [0, 1].
fn radau_collocation_points() -> [f64; 3] {
    // https://en.wikipedia.org/wiki/List_of_Runge–Kutta_methods#Radau_IIA_methods
    let sqrt_6 = 6.0_f64.sqrt();
    [(4.0 - sqrt_6) / 10.0, (4.0 + sqrt_6) / 10.0, 1.0]
}

/// Returns whether ẋ at the end of a timestep equals ẋ at the start of the next
/// one for dynamics that depend on dt.
fn can_reuse_xdot(config: &OcpConfig) -> bool {
    config.timestep_method != TimestepMethod::Variable
}

impl<'p, S: Scalar> Ocp<'p, S> {
    /// Adds an OCP to `problem` whose state is a `num_states`×1 vector, with
    /// dynamics f(x, u): dx/dt for an explicit ODE or xₖ₊₁ for a discrete state
    /// transition function.
    ///
    /// # Panics
    ///
    /// Panics if a collocation method is used without an explicit ODE, or the
    /// dynamics return the wrong shape.
    #[track_caller]
    pub fn new(
        problem: &'p Problem<S>,
        num_states: usize,
        config: OcpConfig,
        mut dynamics: impl FnMut(&RealMatrix<'p, S>, &RealMatrix<'p, S>) -> RealMatrix<'p, S>,
    ) -> Self {
        Self::build_vector(
            problem,
            num_states,
            config,
            &mut |_, x, u, _| dynamics(x, u),
            true,
        )
    }

    /// Like [`new`](Self::new), but with dynamics f(t, x, u, dt) that also
    /// take the time and timestep.
    ///
    /// # Panics
    ///
    /// Panics if a collocation method is used without an explicit ODE, or the
    /// dynamics return the wrong shape.
    #[track_caller]
    pub fn new_with_time(
        problem: &'p Problem<S>,
        num_states: usize,
        config: OcpConfig,
        mut dynamics: impl FnMut(
            Real<'p, S>,
            &RealMatrix<'p, S>,
            &RealMatrix<'p, S>,
            Real<'p, S>,
        ) -> RealMatrix<'p, S>,
    ) -> Self {
        Self::build_vector(
            problem,
            num_states,
            config,
            &mut dynamics,
            can_reuse_xdot(&config),
        )
    }

    #[track_caller]
    fn build_vector(
        problem: &'p Problem<S>,
        num_states: usize,
        config: OcpConfig,
        dynamics: &mut Dynamics<'_, 'p, S, RealMatrix<'p, S>, RealMatrix<'p, S>>,
        reuse_xdot: bool,
    ) -> Self {
        // In single-shooting, the initial state is a parameter
        let create_x = |problem: &'p Problem<S>| {
            if config.transcription_method == TranscriptionMethod::SingleShooting {
                problem.real_parameter_matrix(num_states, 1, S::ZERO)
            } else {
                problem.real_decision_variable_matrix(num_states, 1)
            }
        };
        let f = &mut |t, x: &RealMatrix<'p, S>, u: &RealMatrix<'p, S>, dt| {
            let result = dynamics(t, x, u, dt);
            assert!(
                (result.rows(), result.cols()) == (num_states, 1),
                "dynamics must return a {num_states}×1 matrix, got {}×{}",
                result.rows(),
                result.cols()
            );
            result
        };
        Self::build(problem, create_x, config, f, reuse_xdot)
    }
}

impl<'p, S: Scalar, X: State<'p, S>> Ocp<'p, S, X> {
    /// Adds an OCP to `problem` whose state can be any [`State`], with dynamics
    /// f(x, u): dx/dt for an explicit ODE or xₖ₊₁ for a discrete state transition
    /// function. [`State::Derivative`] documents the type of dx/dt.
    ///
    /// `create_x` creates x at one knot point from new decision variables. It's
    /// called once per knot point, except in single shooting, where it's only
    /// called for the initial state.
    ///
    /// ```
    /// use std::time::Duration;
    ///
    /// use sleipnir::nalgebra::{UnitQuaternion, Vector3};
    /// use sleipnir::{Ocp, OcpConfig, Options, Problem};
    ///
    /// // Rotate by π/2 rad around z in 1 s with minimum effort, where the input is
    /// // the angular velocity
    /// let goal = UnitQuaternion::from_scaled_axis(Vector3::z() * 1.57);
    ///
    /// let problem: Problem = Problem::new();
    /// let ocp = Ocp::new_with_states(
    ///     &problem,
    ///     |problem| problem.rotation3_decision_variable(),
    ///     OcpConfig::new(3, Duration::from_millis(100), 10),
    ///     |_, u| u.clone(),
    /// );
    /// ocp.constrain_initial_state(sleipnir::Rotation3::identity());
    /// ocp.constrain_final_state(sleipnir::Rotation3::from_quaternion(goal));
    /// problem.minimize(ocp.u()[..10].iter().map(|u| u.squared_norm()).sum());
    /// problem.solve(&Options::default()).unwrap();
    ///
    /// assert!((ocp.u()[0][2].value() - 1.57).abs() < 1e-6);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if a collocation method is used without an explicit ODE, or the
    /// dynamics return the wrong type for `config.dynamics_type`.
    #[track_caller]
    pub fn new_with_states<R: DynamicsResult<'p, S, X>>(
        problem: &'p Problem<S>,
        create_x: impl FnMut(&'p Problem<S>) -> X,
        config: OcpConfig,
        mut dynamics: impl FnMut(&X, &RealMatrix<'p, S>) -> R,
    ) -> Self {
        Self::build(
            problem,
            create_x,
            config,
            &mut |_, x, u, _| dynamics(x, u),
            true,
        )
    }

    /// Like [`new_with_states`](Self::new_with_states), but with dynamics
    /// f(t, x, u, dt) that also take the time and timestep.
    ///
    /// # Panics
    ///
    /// Panics if a collocation method is used without an explicit ODE, or the
    /// dynamics return the wrong type for `config.dynamics_type`.
    #[track_caller]
    pub fn new_with_states_and_time<R: DynamicsResult<'p, S, X>>(
        problem: &'p Problem<S>,
        create_x: impl FnMut(&'p Problem<S>) -> X,
        config: OcpConfig,
        mut dynamics: impl FnMut(Real<'p, S>, &X, &RealMatrix<'p, S>, Real<'p, S>) -> R,
    ) -> Self {
        let reuse_xdot = can_reuse_xdot(&config);
        Self::build(problem, create_x, config, &mut dynamics, reuse_xdot)
    }

    /// Adds an OCP to `problem`. `reuse_xdot` is whether ẋ at the end of a
    /// timestep always equals ẋ at the start of the next one.
    #[track_caller]
    fn build<R: DynamicsResult<'p, S, X>>(
        problem: &'p Problem<S>,
        mut create_x: impl FnMut(&'p Problem<S>) -> X,
        config: OcpConfig,
        dynamics: &mut Dynamics<'_, 'p, S, X, R>,
        reuse_xdot: bool,
    ) -> Self {
        let OcpConfig {
            num_inputs,
            num_steps,
            dynamics_type,
            timestep_method,
            transcription_method,
            ..
        } = config;
        let dt = S::from_f64(config.dt.as_secs_f64());

        assert!(
            dynamics_type == DynamicsType::ExplicitOde
                || !matches!(
                    transcription_method,
                    TranscriptionMethod::HermiteSimpsonCollocation
                        | TranscriptionMethod::RadauCollocation
                ),
            "collocation requires an explicit ODE"
        );

        // In single-shooting, x at the knot points after the first depends on the
        // initial state and the previous inputs
        let num_created = if transcription_method == TranscriptionMethod::SingleShooting {
            1
        } else {
            num_steps + 1
        };
        let x = (0..num_created).map(|_| create_x(problem)).collect();

        // The final knot point has an input so for_each_step() can use it
        let u = (0..=num_steps)
            .map(|_| problem.real_decision_variable_matrix(num_inputs, 1))
            .collect();

        let dt = match timestep_method {
            TimestepMethod::Fixed => RealMatrix::from_element(1, num_steps + 1, dt),
            TimestepMethod::VariableSingle => {
                let single_dt = problem.real_decision_variable();
                problem.set_initial(single_dt, dt);
                RealMatrix::from_element(1, num_steps + 1, single_dt)
            }
            TimestepMethod::Variable => {
                let dts = problem.real_decision_variable_matrix(1, num_steps + 1);
                for &dt_k in &dts {
                    problem.set_initial(dt_k, dt);
                }
                dts
            }
        };

        let mut ocp = Self {
            problem,
            num_inputs,
            num_steps,
            x,
            u,
            dt,
            stage_x: Vec::new(),
        };

        // A state and its derivative can be different types, so the dynamics may
        // only match one of the dynamics types
        const MISMATCH: &str = "dynamics_type doesn't match what the dynamics return";
        let xdot = &mut |t, x: &X, u: &RealMatrix<'p, S>, dt| {
            dynamics(t, x, u, dt).__into_derivative().expect(MISMATCH)
        };

        match transcription_method {
            TranscriptionMethod::HermiteSimpsonCollocation => {
                ocp.constrain_hermite_simpson_collocation(xdot, reuse_xdot);
            }
            TranscriptionMethod::RadauCollocation => ocp.constrain_radau_collocation(xdot),
            TranscriptionMethod::DirectTranscription | TranscriptionMethod::SingleShooting => {
                let next_state: &mut Dynamics<'_, 'p, S, X, X> = match dynamics_type {
                    DynamicsType::ExplicitOde => {
                        &mut |t, x, u, dt| rk4_with_time(|t, x| xdot(t, x, u, dt), x, t, dt)
                    }
                    DynamicsType::Discrete => {
                        &mut |t, x, u, dt| dynamics(t, x, u, dt).__into_state().expect(MISMATCH)
                    }
                };
                if transcription_method == TranscriptionMethod::DirectTranscription {
                    ocp.constrain_direct_transcription(next_state);
                } else {
                    ocp.constrain_single_shooting(next_state);
                }
            }
        }

        ocp
    }

    /// Problem the OCP was added to.
    pub fn problem(&self) -> &'p Problem<S> {
        self.problem
    }

    /// x at each of the `num_steps + 1` knot points. After solving, this is the
    /// optimized trajectory.
    pub fn x(&self) -> &[X] {
        &self.x
    }

    /// u at each of the `num_steps + 1` knot points, shaped (num_inputs)×1.
    ///
    /// u at the last knot point only affects the trajectory with
    /// Hermite-Simpson collocation.
    pub fn u(&self) -> &[RealMatrix<'p, S>] {
        &self.u
    }

    /// Timesteps, shaped 1×(num_steps + 1). The last timestep is unused in the
    /// trajectory.
    pub fn dt(&self) -> &RealMatrix<'p, S> {
        &self.dt
    }

    /// Initial state.
    pub fn initial_state(&self) -> &X {
        &self.x[0]
    }

    /// Final state.
    pub fn final_state(&self) -> &X {
        &self.x[self.num_steps]
    }

    /// Constrains the initial state to another state. A vector state can also be
    /// constrained to a scalar, which is broadcast, or a matrix of constants.
    ///
    /// If the initial state is a parameter, as in single shooting with a vector
    /// state, a constant sets its value instead of adding constraints.
    ///
    /// # Panics
    ///
    /// Panics if a matrix has the wrong shape.
    #[track_caller]
    pub fn constrain_initial_state(&self, initial_state: impl StateValue<'p, S, X>) {
        let value = initial_state.__to_state(self.initial_state());
        if !self.initial_state().__set_parameters(&value) {
            self.constrain_zero(self.initial_state().__residuals(&value));
        }
    }

    /// Constrains the final state to another state. A vector state can also be
    /// constrained to a scalar, which is broadcast, or a matrix of constants.
    ///
    /// # Panics
    ///
    /// Panics if a matrix has the wrong shape.
    #[track_caller]
    pub fn constrain_final_state(&self, final_state: impl StateValue<'p, S, X>) {
        let value = final_state.__to_state(self.final_state());
        self.constrain_zero(self.final_state().__residuals(&value));
    }

    #[track_caller]
    fn constrain_zero(&self, residuals: Vec<Real<'p, S>>) {
        self.problem.subject_to(EqualityConstraints::new(residuals));
    }

    /// Calls `f(x, u)` with the state and input at each knot point, e.g., to add
    /// constraints.
    ///
    /// With Radau collocation, `f` is also called at the two interior
    /// collocation points of each timestep, in time order, so state constraints
    /// also hold there.
    pub fn for_each_step(&self, mut f: impl FnMut(&X, &RealMatrix<'p, S>)) {
        self.for_each_step_with_time(|_, x, u, _| f(x, u));
    }

    /// Like [`for_each_step`](Self::for_each_step), but calls `f(t, x, u, dt)`
    /// with the time and timestep too.
    pub fn for_each_step_with_time(
        &self,
        mut f: impl FnMut(Real<'p, S>, &X, &RealMatrix<'p, S>, Real<'p, S>),
    ) {
        let c = radau_collocation_points();
        let mut time = Real::from(S::ZERO);
        for i in 0..=self.num_steps {
            let (u, dt) = (&self.u[i], self.dt[i]);
            f(time, &self.x[i], u, dt);

            // stage_x is empty unless using Radau collocation
            if let Some(stages) = self.stage_x.get(i) {
                for (x, c_j) in stages.iter().zip(c) {
                    f(time + dt * S::from_f64(c_j), x, u, dt);
                }
            }

            time += dt;
        }
    }

    /// Constrains every input to be at least a scalar (broadcast), variable,
    /// or num_inputs×1 matrix.
    ///
    /// # Panics
    ///
    /// Panics if a matrix has the wrong shape.
    #[track_caller]
    pub fn set_lower_input_bound(&self, lower_bound: impl ConstraintOperand<'p, S>) {
        let bound = broadcast(lower_bound, self.num_inputs, "input bound");
        for u in &self.u {
            self.problem.subject_to(constrain!(u >= bound));
        }
    }

    /// Constrains every input to be at most a scalar (broadcast), variable,
    /// or num_inputs×1 matrix.
    ///
    /// # Panics
    ///
    /// Panics if a matrix has the wrong shape.
    #[track_caller]
    pub fn set_upper_input_bound(&self, upper_bound: impl ConstraintOperand<'p, S>) {
        let bound = broadcast(upper_bound, self.num_inputs, "input bound");
        for u in &self.u {
            self.problem.subject_to(constrain!(u <= bound));
        }
    }

    /// Constrains every timestep to be at least `min_timestep`.
    pub fn set_min_timestep(&self, min_timestep: Duration) {
        let min_timestep = S::from_f64(min_timestep.as_secs_f64());
        self.problem
            .subject_to(constrain!(self.dt >= Real::from(min_timestep)));
    }

    /// Constrains every timestep to be at most `max_timestep`.
    pub fn set_max_timestep(&self, max_timestep: Duration) {
        let max_timestep = S::from_f64(max_timestep.as_secs_f64());
        self.problem
            .subject_to(constrain!(self.dt <= Real::from(max_timestep)));
    }

    /// Applies direct transcription dynamics constraints.
    fn constrain_direct_transcription(&self, next_state: &mut Dynamics<'_, 'p, S, X, X>) {
        let mut time = Real::from(S::ZERO);
        for i in 0..self.num_steps {
            let x_end = next_state(time, &self.x[i], &self.u[i], self.dt[i]);
            self.constrain_zero(self.x[i + 1].__residuals(&x_end));
            time += self.dt[i];
        }
    }

    /// Computes the states after the initial one from the dynamics.
    fn constrain_single_shooting(&mut self, next_state: &mut Dynamics<'_, 'p, S, X, X>) {
        let mut time = Real::from(S::ZERO);
        for i in 0..self.num_steps {
            let x_end = next_state(time, &self.x[i], &self.u[i], self.dt[i]);
            self.x.push(x_end);
            time += self.dt[i];
        }
    }

    /// Constrains the rate of change of a displacement k from a state to match the
    /// dynamics, where `xdot` is the derivative of the displaced state.
    #[track_caller]
    fn constrain_displacement_rate(
        &self,
        k: &X::Derivative,
        kdot: &X::Derivative,
        xdot: &X::Derivative,
    ) {
        let rate = displacement_rate::<S, X>(k, xdot);
        let residual = linear_combination(&[(S::ONE, kdot), (-S::ONE, &rate)]);
        self.constrain_zero(residual.__coordinates());
    }

    /// Applies Hermite-Simpson collocation dynamics constraints.
    fn constrain_hermite_simpson_collocation(
        &self,
        f: &mut Dynamics<'_, 'p, S, X, X::Derivative>,
        reuse_xdot: bool,
    ) {
        let c = |x: f64| Real::from(S::from_f64(x));
        let mut time = Real::from(S::ZERO);

        // Derivation at https://mec560sbu.github.io/2016/09/30/direct_collocation/
        //
        // The cubic polynomial is the displacement k(t) from the state at the start
        // of the timestep, so it also works for rotations and poses. k(t) is zero
        // at the start of the timestep.
        let mut xdot_begin = f(time, &self.x[0], &self.u[0], self.dt[0]);
        for i in 0..self.num_steps {
            let h = self.dt[i];
            let (x_begin, x_end) = (&self.x[i], &self.x[i + 1]);
            let (u_begin, u_end) = (&self.u[i], &self.u[i + 1]);

            let xdot_end = f(time + h, x_end, u_end, h);

            // k and its rate of change at the end of the timestep. The rate at the
            // start is ẋ because k is zero there.
            let k_end = x_begin.__displacement(x_end);
            let kdot_end = displacement_rate::<S, X>(&k_end, &xdot_end);

            // k and its rate of change at the centerpoint
            let k_c = linear_combination(&[
                (c(0.5), &k_end),
                (h / c(8.0), &xdot_begin),
                (-h / c(8.0), &kdot_end),
            ]);
            let kdot_c = linear_combination(&[
                (c(3.0) / (h * c(2.0)), &k_end),
                (c(-0.25), &xdot_begin),
                (c(-0.25), &kdot_end),
            ]);

            let x_c = x_begin.__displace(&k_c);
            let u_c = (u_begin + u_end) * c(0.5);
            let xdot_c = f(time + h * c(0.5), &x_c, &u_c, h);
            self.constrain_displacement_rate(&k_c, &kdot_c, &xdot_c);

            time += h;
            xdot_begin = if reuse_xdot {
                xdot_end
            } else {
                f(time, x_end, u_end, self.dt[i + 1])
            };
        }
    }

    /// Applies Radau collocation dynamics constraints.
    fn constrain_radau_collocation(&mut self, f: &mut Dynamics<'_, 'p, S, X, X::Derivative>) {
        // Derivation at
        // https://www.do-mpc.com/en/latest/theory_orthogonal_collocation.html
        //
        // The cubic polynomial is the displacement k(t) from the state at the start
        // of the timestep, so it also works for rotations and poses. k(t) is zero
        // at the start of the timestep.
        //
        // The polynomial through k at the start of the timestep and its three
        // collocation points has derivative Σₘ Dⱼₘ kₘ / h at collocation point j,
        // where D is the differentiation matrix of the Lagrange basis on the nodes
        // {0, c₁, c₂, c₃} computed from barycentric weights. See equations (3.2),
        // (9.4), and (9.5) of
        // https://people.maths.ox.ac.uk/trefethen/barycentric.pdf. k₀ is zero, so
        // only the collocation points' columns are needed.
        let c = radau_collocation_points();
        let nodes = [0.0, c[0], c[1], c[2]];
        let weights: [f64; 4] = std::array::from_fn(|k| {
            (0..4)
                .filter(|&m| m != k)
                .map(|m| 1.0 / (nodes[k] - nodes[m]))
                .product()
        });
        let d = |j: usize, k: usize| weights[k] / weights[j] / (nodes[j] - nodes[k]);
        let d: [[S; 3]; 3] = std::array::from_fn(|j| {
            std::array::from_fn(|k| {
                S::from_f64(if j == k {
                    -(0..4)
                        .filter(|&m| m != j + 1)
                        .map(|m| d(j + 1, m))
                        .sum::<f64>()
                } else {
                    d(j + 1, k + 1)
                })
            })
        });

        let mut time = Real::from(S::ZERO);
        for i in 0..self.num_steps {
            let h = self.dt[i];
            let (x_begin, x_end, u) = (&self.x[i], &self.x[i + 1], &self.u[i]);

            let k_end = x_begin.__displacement(x_end);

            // Each interior collocation point's displacement is a fraction of
            // k_end plus a decision variable offset, so its state starts between
            // the timestep's endpoint states when the offset starts at zero
            let interior_displacement = |c_j: f64| {
                let mut coordinates = k_end
                    .__coordinates()
                    .into_iter()
                    .map(|k| k * S::from_f64(c_j) + self.problem.real_decision_variable());
                k_end.__with_coordinates(&mut coordinates)
            };
            let k = [
                interior_displacement(c[0]),
                interior_displacement(c[1]),
                k_end.clone(),
            ];
            let stages = [x_begin.__displace(&k[0]), x_begin.__displace(&k[1])];

            for (j, x) in [&stages[0], &stages[1], x_end].into_iter().enumerate() {
                let xdot = f(time + h * S::from_f64(c[j]), x, u, h);
                let [d_1, d_2, d_3] = d[j].map(|d| Real::from(d) / h);
                let kdot = linear_combination(&[(d_1, &k[0]), (d_2, &k[1]), (d_3, &k[2])]);
                self.constrain_displacement_rate(&k[j], &kdot, &xdot);
            }

            self.stage_x.push(stages);
            time += h;
        }
    }
}
