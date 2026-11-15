// Copyright (c) Sleipnir contributors

use std::any::Any;
use std::cell::{Cell, RefCell};
use std::fmt;
use std::ops::ControlFlow;
use std::panic::{self, AssertUnwindSafe};
use std::rc::Rc;

use nalgebra::{DMatrix, UnitQuaternion};

use crate::ffi::{Backend, RawIteration, RawOptions, RawProblem, Segment};
use crate::real::{Arena, Node, Repr};
use crate::{
    Complex, ComplexMatrix, Constraints, ExpressionType, IterationInfo, Manifold, ManifoldPoint,
    ManifoldVariable, Options, Pose2, Pose3, Real, RealMatrix, Rotation2, Rotation3, SO2Manifold,
    SO3Manifold, Scalar, Similarity2, Similarity3, SolveError, SolveStatus, SphereManifold,
    UnitVector,
};

type IterationCallback<'a, S> = dyn FnMut(&IterationInfo<'_, S>) -> ControlFlow<()> + 'a;

/// Callback stored in a problem.
type StoredCallback<S> = Box<dyn FnMut(&IterationInfo<'_, S>) -> ControlFlow<()>>;

/// C++ problem built from the expression graph, valid while the problem's
/// structure version matches.
struct Built<S: Scalar> {
    version: u64,
    handle: <S as Backend>::Handle,
    /// Decision variable node IDs in creation order.
    decision_variables: Vec<usize>,
    /// Tangent variable node IDs in creation order.
    tangent_variables: Vec<usize>,
    /// Parameter node IDs in creation order.
    parameters: Vec<usize>,
    /// Payload of a panic in a manifold operation during a solve.
    panic_payload: Rc<RefCell<Option<Box<dyn Any + Send>>>>,
}

/// Nonlinear program: a cost function, decision variables, and constraints.
///
/// Every method takes `&self`, since [`Real`] handles borrow the problem
/// while it's being built.
///
/// The first solve builds the problem in the C++ library, and later solves
/// reuse it until decision variables, the cost, or constraints change.
///
/// A problem can't be sent to another thread, because the C++ library allocates
/// its expressions from a per-thread memory pool. To solve in parallel, build a
/// problem on each thread, as [`multistart`](crate::multistart()) does.
pub struct Problem<S: Scalar = f64> {
    arena: Arena<S>,
    decision_variables: RefCell<Vec<usize>>,
    /// Manifold decision variables in creation order.
    segments: RefCell<Vec<Segment<S>>>,
    cost: Cell<Option<usize>>,
    equality_constraints: RefCell<Vec<usize>>,
    inequality_constraints: RefCell<Vec<usize>>,
    callbacks: RefCell<Vec<StoredCallback<S>>>,
    persistent_callbacks: RefCell<Vec<StoredCallback<S>>>,
    /// Incremented whenever the C++ problem would need rebuilding.
    version: Cell<u64>,
    built: RefCell<Option<Built<S>>>,
}

impl<S: Scalar> fmt::Debug for Problem<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Problem")
            .field(
                "decision_variables",
                &self.decision_variables.borrow().len(),
            )
            .field("cost", &self.cost_function_type())
            .field(
                "equality_constraints",
                &self.equality_constraints.borrow().len(),
            )
            .field(
                "inequality_constraints",
                &self.inequality_constraints.borrow().len(),
            )
            .finish_non_exhaustive()
    }
}

impl<S: Scalar> Default for Problem<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: Scalar> Problem<S> {
    /// Creates an empty problem.
    pub fn new() -> Self {
        Self {
            arena: Arena::default(),
            decision_variables: RefCell::default(),
            segments: RefCell::default(),
            cost: Cell::default(),
            equality_constraints: RefCell::default(),
            inequality_constraints: RefCell::default(),
            callbacks: RefCell::default(),
            persistent_callbacks: RefCell::default(),
            version: Cell::new(0),
            built: RefCell::default(),
        }
    }

    fn structure_changed(&self) {
        self.version.set(self.version.get() + 1);
    }

    /// Creates a decision variable with an initial value of zero.
    pub fn real_decision_variable(&self) -> Real<'_, S> {
        let x = Real::new(&self.arena, Node::Decision(S::ZERO));
        self.decision_variables
            .borrow_mut()
            .push(x.node_in(&self.arena));
        self.structure_changed();
        x
    }

    /// Creates a parameter: a variable with a settable value that the solver
    /// doesn't optimize.
    ///
    /// Change it with [`set_value`](Self::set_value) between solves to
    /// re-solve the same problem with new data, without rebuilding it.
    ///
    /// Scaling by a parameter keeps an expression's
    /// [type](Real::expression_type), so `p * x` is linear in `x`.
    ///
    /// ```
    /// use sleipnir::{Options, Problem};
    ///
    /// let problem: Problem = Problem::new();
    /// let x = problem.real_decision_variable();
    /// let target = problem.real_parameter(1.0);
    /// problem.minimize((x - target) * (x - target));
    ///
    /// for value in [1.0, 2.0, 3.0] {
    ///     problem.set_value(target, value);
    ///     problem.solve(&Options::default()).unwrap();
    ///     assert!((x.value() - value).abs() < 1e-8);
    /// }
    /// ```
    pub fn real_parameter(&self, value: S) -> Real<'_, S> {
        self.structure_changed();
        Real::new(&self.arena, Node::Parameter(value))
    }

    /// Creates a matrix of parameters, each with the value `value`.
    pub fn real_parameter_matrix(&self, rows: usize, cols: usize, value: S) -> RealMatrix<'_, S> {
        RealMatrix::from_fn(rows, cols, |_, _| self.real_parameter(value))
    }

    /// Creates a matrix of decision variables.
    pub fn real_decision_variable_matrix(&self, rows: usize, cols: usize) -> RealMatrix<'_, S> {
        RealMatrix::from_fn(rows, cols, |_, _| self.real_decision_variable())
    }

    /// Creates a complex decision variable with an initial value of 0.
    pub fn complex_decision_variable(&self) -> Complex<'_, S> {
        let re = self.real_decision_variable();
        Complex::new(re, self.real_decision_variable())
    }

    /// Creates a rows×cols matrix of complex decision variables with initial
    /// values of 0.
    pub fn complex_decision_variable_matrix(
        &self,
        rows: usize,
        cols: usize,
    ) -> ComplexMatrix<'_, S> {
        ComplexMatrix::from_fn(rows, cols, |_, _| self.complex_decision_variable())
    }

    /// Creates a complex [parameter](Self::real_parameter).
    pub fn complex_parameter(&self, value: nalgebra::Complex<S>) -> Complex<'_, S> {
        let re = self.real_parameter(value.re);
        Complex::new(re, self.real_parameter(value.im))
    }

    /// Creates a rows×cols matrix of complex [parameters](Self::real_parameter),
    /// each with the given value.
    pub fn complex_parameter_matrix(
        &self,
        rows: usize,
        cols: usize,
        value: nalgebra::Complex<S>,
    ) -> ComplexMatrix<'_, S> {
        ComplexMatrix::from_fn(rows, cols, |_, _| self.complex_parameter(value))
    }

    /// Creates a unit vector decision variable with `rows` rows and an initial
    /// value of e₁ = \[1, 0, …, 0\]ᵀ.
    ///
    /// The solver keeps it on the unit sphere, so no norm constraint is needed.
    ///
    /// # Panics
    ///
    /// Panics if `rows` is less than two.
    #[track_caller]
    pub fn unit_vector_decision_variable(&self, rows: usize) -> UnitVector<'_, S> {
        UnitVector::from_variable(self.manifold_decision_variable(SphereManifold::new(rows)))
    }

    /// Creates a unit vector [parameter](Self::real_parameter) from the
    /// normalized values of a column vector.
    ///
    /// # Panics
    ///
    /// Panics if `value` isn't a column vector with at least two rows, or its
    /// norm is zero.
    #[track_caller]
    pub fn unit_vector_parameter<'q>(
        &self,
        value: impl Into<RealMatrix<'q, S>>,
    ) -> UnitVector<'_, S> {
        let value = value.into().value_matrix();
        UnitVector::from_variable(
            self.manifold_parameter(SphereManifold::new(value.nrows()), &value),
        )
    }

    /// Creates a 2D rotation decision variable with an initial value of the
    /// identity.
    pub fn rotation2_decision_variable(&self) -> Rotation2<'_, S> {
        Rotation2::from_variable(&self.manifold_decision_variable(SO2Manifold))
    }

    /// Creates a 2D rotation [parameter](Self::real_parameter) from an angle in
    /// radians.
    pub fn rotation2_parameter(&self, angle: S) -> Rotation2<'_, S> {
        let value = DMatrix::from_column_slice(2, 1, &[angle.cos(), angle.sin()]);
        Rotation2::from_variable(&self.manifold_parameter(SO2Manifold, &value))
    }

    /// Creates a 3D rotation decision variable with an initial value of the
    /// identity.
    pub fn rotation3_decision_variable(&self) -> Rotation3<'_, S> {
        Rotation3::from_variable(&self.manifold_decision_variable(SO3Manifold))
    }

    /// Creates a 3D rotation [parameter](Self::real_parameter).
    pub fn rotation3_parameter(&self, value: UnitQuaternion<S>) -> Rotation3<'_, S> {
        let r = Rotation3::from_variable(
            &self.manifold_parameter(SO3Manifold, &Manifold::<S>::initial_value(&SO3Manifold)),
        );
        r.set_value(value);
        r
    }

    /// Creates a 2D pose decision variable with an initial value of the identity.
    pub fn pose2_decision_variable(&self) -> Pose2<'_, S> {
        let translation = self.real_decision_variable_matrix(2, 1);
        Pose2::new(translation, self.rotation2_decision_variable())
    }

    /// Creates a 2D pose [parameter](Self::real_parameter) from a 2×1 translation
    /// and an angle in radians.
    ///
    /// # Panics
    ///
    /// Panics if `translation` isn't 2×1.
    #[track_caller]
    pub fn pose2_parameter<'q>(
        &self,
        translation: impl Into<RealMatrix<'q, S>>,
        angle: S,
    ) -> Pose2<'_, S> {
        let t = self.real_parameter_matrix(2, 1, S::ZERO);
        let pose = Pose2::new(t, self.rotation2_parameter(angle));
        pose.set_value(translation, angle);
        pose
    }

    /// Creates a 3D pose decision variable with an initial value of the identity.
    pub fn pose3_decision_variable(&self) -> Pose3<'_, S> {
        let translation = self.real_decision_variable_matrix(3, 1);
        Pose3::new(translation, self.rotation3_decision_variable())
    }

    /// Creates a 3D pose [parameter](Self::real_parameter) from a 3×1 translation
    /// and a rotation.
    ///
    /// # Panics
    ///
    /// Panics if `translation` isn't 3×1.
    #[track_caller]
    pub fn pose3_parameter<'q>(
        &self,
        translation: impl Into<RealMatrix<'q, S>>,
        rotation: UnitQuaternion<S>,
    ) -> Pose3<'_, S> {
        let t = self.real_parameter_matrix(3, 1, S::ZERO);
        let pose = Pose3::new(t, self.rotation3_parameter(rotation));
        pose.set_value(translation, rotation);
        pose
    }

    /// Creates a 2D similarity transform decision variable with an initial value
    /// of the identity.
    pub fn similarity2_decision_variable(&self) -> Similarity2<'_, S> {
        let translation = self.real_decision_variable_matrix(2, 1);
        let rotation = self.rotation2_decision_variable();
        Similarity2::new(translation, rotation, self.real_decision_variable())
    }

    /// Creates a 2D similarity transform [parameter](Self::real_parameter) from a
    /// 2×1 translation, an angle in radians, and a scale.
    ///
    /// # Panics
    ///
    /// Panics if `translation` isn't 2×1 or `scale` isn't positive.
    #[track_caller]
    pub fn similarity2_parameter<'q>(
        &self,
        translation: impl Into<RealMatrix<'q, S>>,
        angle: S,
        scale: S,
    ) -> Similarity2<'_, S> {
        let t = self.real_parameter_matrix(2, 1, S::ZERO);
        let rotation = self.rotation2_parameter(angle);
        let similarity = Similarity2::new(t, rotation, self.real_parameter(S::ZERO));
        similarity.set_value(translation, angle, scale);
        similarity
    }

    /// Creates a 3D similarity transform decision variable with an initial value
    /// of the identity.
    pub fn similarity3_decision_variable(&self) -> Similarity3<'_, S> {
        let translation = self.real_decision_variable_matrix(3, 1);
        let rotation = self.rotation3_decision_variable();
        Similarity3::new(translation, rotation, self.real_decision_variable())
    }

    /// Creates a 3D similarity transform [parameter](Self::real_parameter) from a
    /// 3×1 translation, a rotation, and a scale.
    ///
    /// # Panics
    ///
    /// Panics if `translation` isn't 3×1 or `scale` isn't positive.
    #[track_caller]
    pub fn similarity3_parameter<'q>(
        &self,
        translation: impl Into<RealMatrix<'q, S>>,
        rotation: UnitQuaternion<S>,
        scale: S,
    ) -> Similarity3<'_, S> {
        let t = self.real_parameter_matrix(3, 1, S::ZERO);
        let r = self.rotation3_parameter(rotation);
        let similarity = Similarity3::new(t, r, self.real_parameter(S::ZERO));
        similarity.set_value(translation, rotation, scale);
        similarity
    }

    /// Creates a decision variable on a manifold, with an initial value of
    /// [`manifold.initial_value()`](Manifold::initial_value).
    ///
    /// The solver keeps the point on the manifold by stepping along it instead
    /// of through the ambient space, so no equality constraint is needed.
    ///
    /// # Panics
    ///
    /// Panics if [`tangent_size()`](Manifold::tangent_size) is zero or
    /// [`retraction_taylor()`](Manifold::retraction_taylor) returns the wrong
    /// shape.
    #[track_caller]
    pub fn manifold_decision_variable(
        &self,
        manifold: impl Manifold<S> + 'static,
    ) -> ManifoldVariable<'_, S> {
        let manifold: Rc<dyn Manifold<S>> = Rc::new(manifold);
        let initial_value = manifold.initial_value();
        let (rows, cols) = initial_value.shape();

        // The solver sees points as column-major matrices
        let first_node = self.arena.next_id();
        let elements: Vec<_> = initial_value
            .iter()
            .map(|&value| Real::new(&self.arena, Node::Decision(value)))
            .collect();
        self.decision_variables
            .borrow_mut()
            .extend(first_node..first_node + elements.len());
        let x = RealMatrix::from_fn(rows, cols, |row, col| elements[col * rows + row]);
        let p = (0..manifold.tangent_size())
            .map(|_| Real::new(&self.arena, Node::Tangent))
            .collect();

        self.segments.borrow_mut().push(Segment {
            first_node,
            manifold: Rc::clone(&manifold),
        });
        self.structure_changed();
        ManifoldVariable::new(manifold, x, p)
    }

    /// Creates a [parameter](Self::real_parameter) on a manifold, whose value is
    /// the manifold's [`projection`](Manifold::projection) of `value`.
    ///
    /// # Panics
    ///
    /// Panics if `value` has the wrong shape,
    /// [`tangent_size()`](Manifold::tangent_size) is zero, or
    /// [`retraction_taylor()`](Manifold::retraction_taylor) returns the wrong
    /// shape.
    #[track_caller]
    pub fn manifold_parameter(
        &self,
        manifold: impl Manifold<S> + 'static,
        value: &DMatrix<S>,
    ) -> ManifoldVariable<'_, S> {
        let (rows, cols) = manifold.initial_value().shape();
        let x = self.real_parameter_matrix(rows, cols, S::ZERO);

        // p is always zero. Derivatives use it to represent small moves of the
        // point.
        let p = self.real_parameter_matrix(manifold.tangent_size(), 1, S::ZERO);

        let variable = ManifoldVariable::new(Rc::new(manifold), x, p);
        variable.set_value(value);
        variable
    }

    /// Sets a decision variable's initial value.
    ///
    /// # Panics
    ///
    /// Panics if `x` isn't a decision variable of this problem.
    #[track_caller]
    pub fn set_initial(&self, x: Real<'_, S>, value: S) {
        assert!(!x.is_constant(), "constants aren't decision variables");
        let id = x.node_in(&self.arena);
        assert!(
            !matches!(self.arena.node(id), Node::Parameter(_)),
            "parameters aren't decision variables; use set_value()"
        );
        self.arena.set_leaf_value(id, value);
    }

    /// Sets a parameter's value, or a decision variable's value like
    /// [`set_initial`](Self::set_initial).
    ///
    /// # Panics
    ///
    /// Panics if `x` isn't a parameter or decision variable of this problem.
    #[track_caller]
    pub fn set_value(&self, x: Real<'_, S>, value: S) {
        assert!(!x.is_constant(), "constants don't have settable values");
        self.arena.set_leaf_value(x.node_in(&self.arena), value);
    }

    /// Sets a matrix or view of parameters' or decision variables' values
    /// from any matrix convertible to a [`RealMatrix`].
    ///
    /// # Panics
    ///
    /// Panics if the shapes differ or an element of `x` isn't a parameter or
    /// decision variable of this problem.
    #[track_caller]
    pub fn set_value_matrix<'p, 'q>(
        &'p self,
        x: impl Into<RealMatrix<'p, S>>,
        values: impl Into<RealMatrix<'q, S>>,
    ) {
        let x = x.into();
        let values = values.into();
        assert!(
            (x.rows(), x.cols()) == (values.rows(), values.cols()),
            "matrix shape mismatch: {}×{} vs {}×{}",
            x.rows(),
            x.cols(),
            values.rows(),
            values.cols()
        );
        for (&x, value) in x.iter().zip(values.values()) {
            self.set_value(x, value);
        }
    }

    /// Sets a matrix or view of decision variables' initial values from any
    /// matrix convertible to a [`RealMatrix`], e.g., nested arrays or
    /// nalgebra matrices.
    ///
    /// # Panics
    ///
    /// Panics if the shapes differ or an element of `x` isn't a decision
    /// variable of this problem.
    #[track_caller]
    pub fn set_initial_matrix<'p, 'q>(
        &'p self,
        x: impl Into<RealMatrix<'p, S>>,
        values: impl Into<RealMatrix<'q, S>>,
    ) {
        let x = x.into();
        let values = values.into();
        assert!(
            (x.rows(), x.cols()) == (values.rows(), values.cols()),
            "matrix shape mismatch: {}×{} vs {}×{}",
            x.rows(),
            x.cols(),
            values.rows(),
            values.cols()
        );
        for (&x, value) in x.iter().zip(values.values()) {
            self.set_initial(x, value);
        }
    }

    /// Sets the cost function to minimize.
    #[track_caller]
    pub fn minimize(&self, cost: Real<'_, S>) {
        self.cost.set(Some(cost.node_in(&self.arena)));
        self.structure_changed();
    }

    /// Sets the objective function to maximize.
    #[track_caller]
    pub fn maximize(&self, objective: Real<'_, S>) {
        self.minimize(-objective);
    }

    /// Adds constraints, usually built with [`constrain!`](crate::constrain).
    ///
    /// # Panics
    ///
    /// Panics if the constraints use variables from another problem.
    #[track_caller]
    pub fn subject_to<'p>(&'p self, constraints: impl Into<Constraints<'p, S>>) {
        let (residuals, list) = match &constraints.into() {
            Constraints::Equality(c) => (c.residuals().to_vec(), &self.equality_constraints),
            Constraints::Inequality(c) => (c.residuals().to_vec(), &self.inequality_constraints),
        };
        let ids: Vec<_> = residuals.iter().map(|c| c.node_in(&self.arena)).collect();
        list.borrow_mut().extend(ids);
        self.structure_changed();
    }

    /// Adds a callback called at the start of each solver iteration, until
    /// [`clear_callbacks`](Self::clear_callbacks) removes it. Returning
    /// [`ControlFlow::Break`] stops the solver.
    ///
    /// Stored callbacks must be `'static`, since they live in the problem;
    /// use [`solve_with_callback`](Self::solve_with_callback) for a callback
    /// that borrows. Callbacks run in the order they were added, before the
    /// `solve_with_callback` callback and persistent callbacks, and the first
    /// one to break stops the rest from running.
    pub fn add_callback(
        &self,
        callback: impl FnMut(&IterationInfo<'_, S>) -> ControlFlow<()> + 'static,
    ) {
        self.callbacks.borrow_mut().push(Box::new(callback));
    }

    /// Adds a callback that [`clear_callbacks`](Self::clear_callbacks)
    /// doesn't remove. Persistent callbacks run after all other callbacks.
    pub fn add_persistent_callback(
        &self,
        callback: impl FnMut(&IterationInfo<'_, S>) -> ControlFlow<()> + 'static,
    ) {
        self.persistent_callbacks
            .borrow_mut()
            .push(Box::new(callback));
    }

    /// Removes the callbacks added with [`add_callback`](Self::add_callback).
    pub fn clear_callbacks(&self) {
        self.callbacks.borrow_mut().clear();
    }

    /// Returns the cost function's type, or [`ExpressionType::None`] without
    /// one.
    pub fn cost_function_type(&self) -> ExpressionType {
        self.cost()
            .map_or(ExpressionType::None, |cost| cost.expression_type())
    }

    /// Returns the most general equality constraint type, or
    /// [`ExpressionType::None`] without equality constraints.
    pub fn equality_constraint_type(&self) -> ExpressionType {
        self.constraint_type(&self.equality_constraints.borrow())
    }

    /// Returns the most general inequality constraint type, or
    /// [`ExpressionType::None`] without inequality constraints.
    pub fn inequality_constraint_type(&self) -> ExpressionType {
        self.constraint_type(&self.inequality_constraints.borrow())
    }

    fn constraint_type(&self, ids: &[usize]) -> ExpressionType {
        ids.iter()
            .map(|&id| self.arena.expression_type(id))
            .max()
            .unwrap_or(ExpressionType::None)
    }

    /// Solves the problem. Afterward, the decision variables hold the final
    /// iterate, even if solving failed.
    ///
    /// The solver is chosen from the problem structure: Newton's method
    /// without constraints, SQP with only equality constraints, and an
    /// interior-point method otherwise.
    pub fn solve(&self, options: &Options<S>) -> Result<SolveStatus, SolveError> {
        self.solve_impl(options, None)
    }

    /// Solves the problem, calling `callback` at the start of each iteration.
    /// Returning [`ControlFlow::Break`] stops the solver, which then returns
    /// [`SolveStatus::CallbackRequestedStop`].
    ///
    /// A panic in `callback` stops the solver, and the panic resumes once
    /// the C++ solver has returned.
    pub fn solve_with_callback(
        &self,
        options: &Options<S>,
        mut callback: impl FnMut(&IterationInfo<'_, S>) -> ControlFlow<()>,
    ) -> Result<SolveStatus, SolveError> {
        self.solve_impl(options, Some(&mut callback))
    }

    fn solve_impl(
        &self,
        options: &Options<S>,
        callback: Option<&mut IterationCallback<'_, S>>,
    ) -> Result<SolveStatus, SolveError> {
        // Build the C++ problem if its structure changed
        let mut built = self.built.borrow_mut();
        if built
            .as_ref()
            .is_none_or(|built| built.version != self.version.get())
        {
            let nodes = self.arena.nodes();
            let panic_payload = Rc::default();
            let handle = S::build(&RawProblem {
                nodes: &nodes,
                segments: &self.segments.borrow(),
                panic_payload: Rc::clone(&panic_payload),
                cost: self.cost.get(),
                equality_constraints: &self.equality_constraints.borrow(),
                inequality_constraints: &self.inequality_constraints.borrow(),
            })
            .unwrap_or_else(|e| panic!("Sleipnir threw an exception: {}", e.what()));
            let ids = |is_kind: fn(&Node<S>) -> bool| {
                (0..nodes.len()).filter(|&id| is_kind(&nodes[id])).collect()
            };
            *built = Some(Built {
                version: self.version.get(),
                handle,
                decision_variables: ids(|node| matches!(node, Node::Decision(_))),
                tangent_variables: ids(|node| matches!(node, Node::Tangent)),
                parameters: ids(|node| matches!(node, Node::Parameter(_))),
                panic_payload,
            });
        }
        let problem = built.as_mut().unwrap();

        let leaf_value = |id| match self.arena.node(id) {
            Node::Decision(value) | Node::Parameter(value) => value,
            _ => unreachable!("leaf IDs point at leaves"),
        };
        let decision_variables = problem.decision_variables.clone();
        let decision_values: Vec<_> = decision_variables
            .iter()
            .map(|&id| leaf_value(id))
            .collect();
        let parameter_values: Vec<_> = problem
            .parameters
            .iter()
            .map(|&id| leaf_value(id))
            .collect();
        let raw_options = RawOptions {
            tolerance: options.tolerance,
            max_iterations: options.max_iterations.min(i32::MAX as u32) as i32,
            timeout: options
                .timeout
                .map_or(f64::INFINITY, |timeout| timeout.as_secs_f64()),
            feasible_ipm: options.feasible_ipm,
            diagnostics: options.diagnostics,
            spy: options.spy,
        };

        // Take the stored callbacks so callbacks can add more without a
        // RefCell conflict
        let mut callbacks = std::mem::take(&mut *self.callbacks.borrow_mut());
        let mut persistent_callbacks = std::mem::take(&mut *self.persistent_callbacks.borrow_mut());
        let has_callback =
            !callbacks.is_empty() || callback.is_some() || !persistent_callbacks.is_empty();

        let mut values = vec![S::ZERO; decision_variables.len()];
        let mut panic_payload = None;
        let mut callback = callback;
        let mut on_iteration = |raw: &RawIteration<'_, S>| {
            let info = IterationInfo {
                iteration: raw.iteration as u32,
                x: raw.x,
                s: raw.s,
                y: raw.y,
                z: raw.z,
                g: &raw.g,
                h: &raw.h,
                a_e: &raw.a_e,
                a_i: &raw.a_i,
            };
            let run = || {
                for callback in callbacks.iter_mut() {
                    if callback(&info).is_break() {
                        return true;
                    }
                }
                if let Some(callback) = callback.as_mut()
                    && callback(&info).is_break()
                {
                    return true;
                }
                persistent_callbacks
                    .iter_mut()
                    .any(|callback| callback(&info).is_break())
            };
            match panic::catch_unwind(AssertUnwindSafe(run)) {
                Ok(stop) => stop,
                Err(payload) => {
                    panic_payload = Some(payload);
                    true
                }
            }
        };
        let status = S::solve(
            &mut problem.handle,
            &decision_values,
            &parameter_values,
            &raw_options,
            has_callback
                .then_some(&mut on_iteration as &mut dyn FnMut(&RawIteration<'_, S>) -> bool),
            &mut values,
        );

        // Restore the stored callbacks ahead of any added during the solve
        callbacks.append(&mut self.callbacks.borrow_mut());
        *self.callbacks.borrow_mut() = callbacks;
        persistent_callbacks.append(&mut self.persistent_callbacks.borrow_mut());
        *self.persistent_callbacks.borrow_mut() = persistent_callbacks;

        let status = match status {
            Ok(status) => status,
            Err(e) => {
                let payload = problem.panic_payload.take();
                // The solver didn't finish, so its problem can't be reused
                *built = None;
                drop(built);
                match payload {
                    Some(payload) => panic::resume_unwind(payload),
                    None => panic!("Sleipnir threw an exception: {}", e.what()),
                }
            }
        };

        for (&id, &value) in decision_variables.iter().zip(&values) {
            self.arena.set_leaf_value(id, value);
        }
        if let Some(payload) = panic_payload {
            panic::resume_unwind(payload);
        }

        SolveError::from_exit_status(status)
    }

    /// Returns the sensitivity of outputs to parameters at the last solve's
    /// solution, or `None` if the last solve didn't succeed or its solution isn't
    /// unique or has redundant constraints.
    ///
    /// The sensitivity is the derivative of the outputs with respect to the
    /// parameters when the problem is re-solved after each parameter change. Its
    /// element (i, j) is the derivative of output i with respect to parameter j.
    /// Outputs are expressions of the decision variables and parameters.
    /// [`ManifoldPoint`] documents the order of the outputs' and parameters'
    /// coordinates.
    ///
    /// To propagate measurement noise to an estimate, use
    /// [`covariance`](crate::covariance).
    ///
    /// Call this after solving and before changing the problem or its
    /// parameters' values.
    ///
    /// If some decision variables can change without affecting the cost or
    /// violating a constraint, the solution isn't unique, and this returns `None`
    /// whether or not the outputs depend on them. To make the solution unique,
    /// add constraints or cost terms that determine those variables.
    ///
    /// Where a parameter change would make an inequality constraint become active
    /// or inactive, the derivative doesn't exist, and the sensitivity is a smooth
    /// approximation.
    ///
    /// ```
    /// use sleipnir::{Options, Problem, constrain};
    ///
    /// let problem: Problem = Problem::new();
    /// let x = problem.real_decision_variable();
    /// let y = problem.real_decision_variable();
    /// let p = problem.real_parameter(2.0);
    ///
    /// // x = y = p/2
    /// problem.minimize(x * x + y * y);
    /// problem.subject_to(constrain!(x + y == p));
    /// problem.solve(&Options::default()).unwrap();
    ///
    /// let s = problem.sensitivity(&[[x], [y]], &p).unwrap();
    /// assert!((s[(0, 0)] - 0.5).abs() < 1e-8);
    /// assert!((s[(1, 0)] - 0.5).abs() < 1e-8);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if an element of `parameters` isn't a parameter, or an output or
    /// parameter belongs to another problem.
    #[track_caller]
    pub fn sensitivity<'p>(
        &'p self,
        outputs: &impl ManifoldPoint<'p, S>,
        parameters: &impl ManifoldPoint<'p, S>,
    ) -> Option<DMatrix<S>> {
        let parameters: Vec<_> = parameters
            .tangent_variables()
            .into_iter()
            .map(|p| p.node_in(&self.arena))
            .collect();
        assert!(
            parameters
                .iter()
                .all(|&id| matches!(self.arena.node(id), Node::Parameter(_))),
            "sensitivity is only defined with respect to parameters"
        );
        let outputs: Vec<_> = outputs
            .tangent_displacement()
            .into_iter()
            .map(|output| output.node_in(&self.arena))
            .collect();

        let mut built = self.built.borrow_mut();
        let problem = built
            .as_mut()
            .filter(|problem| problem.version == self.version.get())?;

        // Send only the nodes the outputs and parameters depend on
        let nodes = self.arena.nodes();
        let mut is_needed = vec![false; nodes.len()];
        for &id in outputs.iter().chain(&parameters) {
            is_needed[id] = true;
        }
        for id in (0..nodes.len()).rev() {
            if is_needed[id] {
                for operand in nodes[id].operands() {
                    is_needed[operand] = true;
                }
            }
        }
        let mut new_ids = vec![0; nodes.len()];
        let mut graph = Vec::new();
        for id in (0..nodes.len()).filter(|&id| is_needed[id]) {
            let leaves: &[usize] = match nodes[id] {
                Node::Decision(_) => &problem.decision_variables,
                Node::Tangent => &problem.tangent_variables,
                Node::Parameter(_) => &problem.parameters,
                _ => &[],
            };
            new_ids[id] = graph.len();
            graph.push((
                nodes[id].map_operands(|operand| new_ids[operand]),
                leaves.binary_search(&id).unwrap_or(0),
            ));
        }
        let renumber = |ids: &[usize]| ids.iter().map(|&id| new_ids[id]).collect::<Vec<_>>();

        let values = S::sensitivity(
            &mut problem.handle,
            &graph,
            &renumber(&outputs),
            &renumber(&parameters),
        )
        .unwrap_or_else(|e| panic!("Sleipnir threw an exception: {}", e.what()))?;
        Some(DMatrix::from_vec(outputs.len(), parameters.len(), values))
    }

    /// Decision variables in creation order. A decision variable on a manifold
    /// contributes its elements in column-major order.
    pub fn decision_variables(&self) -> Vec<Real<'_, S>> {
        self.handles(&self.decision_variables.borrow())
    }

    /// Cost function, if one was set.
    pub fn cost(&self) -> Option<Real<'_, S>> {
        self.cost.get().map(|id| Real(Repr::Node(&self.arena, id)))
    }

    /// Equality constraint functions cᵢ(x) = 0.
    pub fn equality_constraints(&self) -> Vec<Real<'_, S>> {
        self.handles(&self.equality_constraints.borrow())
    }

    /// Inequality constraint functions cᵢ(x) ≥ 0.
    pub fn inequality_constraints(&self) -> Vec<Real<'_, S>> {
        self.handles(&self.inequality_constraints.borrow())
    }

    #[cfg(test)]
    pub(crate) fn node_count(&self) -> usize {
        self.arena.next_id()
    }

    fn handles(&self, ids: &[usize]) -> Vec<Real<'_, S>> {
        ids.iter()
            .map(|&id| Real(Repr::Node(&self.arena, id)))
            .collect()
    }
}
