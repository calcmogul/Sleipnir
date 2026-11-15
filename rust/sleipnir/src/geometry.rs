// Copyright (c) Sleipnir contributors

//! Fixed-size vector math on arrays of [`Real`]s, which the geometry types are
//! built from. Arrays are `Copy`, so those types are too.

use crate::{Real, RealMatrix, Scalar};

pub(crate) type Vector<'p, S, const N: usize> = [Real<'p, S>; N];

/// Returns the constant `x`.
pub(crate) fn c<'p, S: Scalar>(x: f64) -> Real<'p, S> {
    S::from_f64(x).into()
}

/// Returns a matrix's elements, which must form an N×1 column vector.
#[track_caller]
pub(crate) fn elements<'p, S: Scalar, const N: usize>(
    v: impl Into<RealMatrix<'p, S>>,
    name: &str,
) -> Vector<'p, S, N> {
    let v = v.into();
    assert!(
        (v.rows(), v.cols()) == (N, 1),
        "{name} must be {N}×1, got {}×{}",
        v.rows(),
        v.cols()
    );
    std::array::from_fn(|i| v[i])
}

pub(crate) fn zip<'p, S: Scalar, const N: usize>(
    a: Vector<'p, S, N>,
    b: Vector<'p, S, N>,
    f: impl Fn(Real<'p, S>, Real<'p, S>) -> Real<'p, S>,
) -> Vector<'p, S, N> {
    std::array::from_fn(|i| f(a[i], b[i]))
}

pub(crate) fn add<'p, S: Scalar, const N: usize>(
    a: Vector<'p, S, N>,
    b: Vector<'p, S, N>,
) -> Vector<'p, S, N> {
    zip(a, b, |a, b| a + b)
}

pub(crate) fn sub<'p, S: Scalar, const N: usize>(
    a: Vector<'p, S, N>,
    b: Vector<'p, S, N>,
) -> Vector<'p, S, N> {
    zip(a, b, |a, b| a - b)
}

pub(crate) fn scale<'p, S: Scalar, const N: usize>(
    a: Vector<'p, S, N>,
    k: Real<'p, S>,
) -> Vector<'p, S, N> {
    a.map(|a| a * k)
}

pub(crate) fn squared_norm<'p, S: Scalar>(a: &[Real<'p, S>]) -> Real<'p, S> {
    a.iter().map(|&a| a * a).sum()
}

pub(crate) fn cross3<'p, S: Scalar>(a: Vector<'p, S, 3>, b: Vector<'p, S, 3>) -> Vector<'p, S, 3> {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Returns each element minus its current value.
pub(crate) fn displacement<'p, S: Scalar>(
    elements: &[Real<'p, S>],
) -> impl Iterator<Item = Real<'p, S>> {
    elements.iter().map(|&x| x - x.value())
}

/// Returns a homogeneous transformation matrix with the rotation and scale `m`
/// and translation `t`.
pub(crate) fn homogeneous<'p, S: Scalar>(
    m: &RealMatrix<'p, S>,
    t: &[Real<'p, S>],
) -> RealMatrix<'p, S> {
    let n = t.len();
    RealMatrix::from_fn(n + 1, n + 1, |row, col| match (row < n, col < n) {
        (true, true) => m[(row, col)],
        (true, false) => t[row],
        (false, true) => c(0.0),
        (false, false) => c(1.0),
    })
}
