// Copyright (c) Sleipnir contributors

//! Finds the cheapest generator dispatch for the WSCC 9-bus system (MATPOWER's
//! case9) subject to the AC power flow equations.
//!
//! Bus voltages V are complex decision variables in rectangular form. The power
//! injected at each bus is S = V ∘ conj(Y V), where Y is the bus admittance
//! matrix, and it must equal generation minus load. Voltage magnitudes,
//! generator outputs, and line apparent power flows are limited. The cost is
//! each generator's quadratic fuel cost.
//!
//! Quantities are per unit on a 100 MVA base except where noted.
//!
//! The data is from MATPOWER's case9:
//! <https://github.com/MATPOWER/matpower/blob/master/data/case9.m>
//!
//! The problem is the standard AC OPF in section 6.1 of the MATPOWER User's
//! Manual (version 8.1), with Cartesian voltages as in section 6.1.1. Branches
//! use the π model in section 3.2 with no transformers, and the network
//! equations are in section 3.6:
//! <https://matpower.org/docs/MATPOWER-manual.pdf>
//!
//! MATPOWER's runopf('case9') solves the same problem.

use sleipnir::nalgebra::{Complex, DMatrix, DVector};
use sleipnir::{Options, Problem, constrain};

struct Generator {
    bus: usize,
    /// Minimum and maximum real power in MW.
    p_limits: [f64; 2],
    /// Minimum and maximum reactive power in MVAr.
    q_limits: [f64; 2],
    /// Cost c₂P² + c₁P + c₀ in $/h with P in MW, as [c₂, c₁, c₀].
    cost: [f64; 3],
}

struct Branch {
    from: usize,
    to: usize,
    /// Series resistance.
    r: f64,
    /// Series reactance.
    x: f64,
    /// Total line charging susceptance.
    b: f64,
    /// Apparent power limit in MVA.
    rating: f64,
}

const BASE_MVA: f64 = 100.0;

fn main() {
    // Real and reactive power load at each bus in MW and MVAr
    let loads = [
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (90.0, 30.0),
        (0.0, 0.0),
        (100.0, 35.0),
        (0.0, 0.0),
        (125.0, 50.0),
    ];
    let generators = [
        (0, [10.0, 250.0], [-300.0, 300.0], [0.11, 5.0, 150.0]),
        (1, [10.0, 300.0], [-300.0, 300.0], [0.085, 1.2, 600.0]),
        (2, [10.0, 270.0], [-300.0, 300.0], [0.1225, 1.0, 335.0]),
    ]
    .map(|(bus, p_limits, q_limits, cost)| Generator {
        bus,
        p_limits,
        q_limits,
        cost,
    });
    let branches = [
        (0, 3, 0.0, 0.0576, 0.0, 250.0),
        (3, 4, 0.017, 0.092, 0.158, 250.0),
        (4, 5, 0.039, 0.17, 0.358, 150.0),
        (2, 5, 0.0, 0.0586, 0.0, 300.0),
        (5, 6, 0.0119, 0.1008, 0.209, 150.0),
        (6, 7, 0.0085, 0.072, 0.149, 250.0),
        (7, 1, 0.0, 0.0625, 0.0, 250.0),
        (7, 8, 0.032, 0.161, 0.306, 250.0),
        (8, 3, 0.01, 0.085, 0.176, 250.0),
    ]
    .map(|(from, to, r, x, b, rating)| Branch {
        from,
        to,
        r,
        x,
        b,
        rating,
    });

    let n_bus = loads.len();
    let n_gen = generators.len();
    let n_branch = branches.len();

    // Each branch is a π model: a series admittance y between its buses and half
    // the line charging to ground at each end. The currents into branch k at its
    // ends are
    //
    //   [I_from,k]   [y + jb/2     −y   ] [V_f]
    //   [I_to,k  ] = [   −y     y + jb/2] [V_t]
    //
    // c_from and c_to select each branch's from and to bus voltages. The current
    // into the branch at each end is I_from = Y_from V and I_to = Y_to V, and the
    // bus admittance matrix Y sums the currents each branch draws from each bus,
    // so I = Y V.
    let zero = Complex::new(0.0, 0.0);
    let one = Complex::new(1.0, 0.0);
    let mut c_from = DMatrix::from_element(n_branch, n_bus, zero);
    let mut c_to = c_from.clone();
    let mut y_from = c_from.clone();
    let mut y_to = c_from.clone();
    for (k, branch) in branches.iter().enumerate() {
        let &Branch {
            from, to, r, x, b, ..
        } = branch;
        let y_series = Complex::new(r, x).inv();
        let y_shunt = Complex::new(0.0, b / 2.0);

        c_from[(k, from)] = one;
        c_to[(k, to)] = one;
        y_from[(k, from)] = y_series + y_shunt;
        y_from[(k, to)] = -y_series;
        y_to[(k, from)] = -y_series;
        y_to[(k, to)] = y_series + y_shunt;
    }
    let y_bus = c_from.transpose() * &y_from + c_to.transpose() * &y_to;

    // Maps generator outputs to the buses they inject into
    let mut c_gen = DMatrix::from_element(n_bus, n_gen, zero);
    for (g, generator) in generators.iter().enumerate() {
        c_gen[(generator.bus, g)] = one;
    }

    let s_load = DVector::from_iterator(
        n_bus,
        loads.iter().map(|&(p, q)| Complex::new(p, q) / BASE_MVA),
    );

    let problem: Problem = Problem::new();

    // Bus voltages start at 1∠0 p.u., and generator outputs start at zero
    let v = problem.complex_decision_variable_matrix(n_bus, 1);
    v.set_value(&DMatrix::from_element(n_bus, 1, one));
    let s_gen = problem.complex_decision_variable_matrix(n_gen, 1);

    // Generator fuel cost
    let cost = generators
        .iter()
        .zip(&s_gen)
        .map(|(generator, s)| {
            let [c2, c1, c0] = generator.cost;
            let p = s.re() * BASE_MVA;
            c2 * p * p + c1 * p + c0
        })
        .sum();
    problem.minimize(cost);

    // Bus 1's voltage angle is the zero reference
    problem.subject_to(constrain!(v[0].re() >= 0.0));
    problem.subject_to(constrain!(v[0].im() == 0.0));

    // Power balance at each bus
    problem.subject_to(constrain!(
        v.component_mul(&(&y_bus * &v).conj()) == &c_gen * &s_gen - &s_load
    ));

    // Voltage magnitudes are within 0.9 to 1.1 p.u.
    for v in &v {
        let v_abs2 = v.re() * v.re() + v.im() * v.im();
        problem.subject_to(constrain!(0.9 * 0.9 <= v_abs2 <= 1.1 * 1.1));
    }

    // Generator output limits
    for (generator, s) in generators.iter().zip(&s_gen) {
        let [p_min, p_max] = generator.p_limits.map(|p| p / BASE_MVA);
        let [q_min, q_max] = generator.q_limits.map(|q| q / BASE_MVA);
        problem.subject_to(constrain!(p_min <= s.re() <= p_max));
        problem.subject_to(constrain!(q_min <= s.im() <= q_max));
    }

    // Apparent power flowing into each end of each branch is within its rating
    let s_from = (&c_from * &v).component_mul(&(&y_from * &v).conj());
    let s_to = (&c_to * &v).component_mul(&(&y_to * &v).conj());
    for (k, branch) in branches.iter().enumerate() {
        let rating = branch.rating / BASE_MVA;
        for s in [s_from[k], s_to[k]] {
            problem.subject_to(constrain!(
                s.re() * s.re() + s.im() * s.im() <= rating * rating
            ));
        }
    }

    problem
        .solve(&Options {
            diagnostics: true,
            ..Default::default()
        })
        .unwrap();

    println!("cost = {:.2} $/h", cost.value());
    for (g, s) in s_gen.iter().enumerate() {
        let s = s.value() * BASE_MVA;
        println!(
            "generator {}: P = {:.2} MW, Q = {:.2} MVAr",
            g + 1,
            s.re,
            s.im
        );
    }
    for (i, v) in v.iter().enumerate() {
        println!(
            "bus {}: |V| = {:.4} p.u., ∠V = {:.3}°",
            i + 1,
            v.abs().value(),
            v.arg().value().to_degrees()
        );
    }
}
