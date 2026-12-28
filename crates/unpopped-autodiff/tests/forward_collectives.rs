// SPDX-License-Identifier: MIT OR Apache-2.0
//! The tangent `unpopped_autodiff::forward` computes through the collectives whose result is linear in the contributed
//! values (sum reduce, sum scan, broadcast, shuffle), and through the product reduction and the maximum and minimum folds, must match a central difference of the original, both run by the
//! oracle on a block of two threads. A collective that is not linear is refused by name.

use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{ReduceOp, ScalarExpr as E, UnaryOp};
use unpopped::kernel::{
    Block, BufferRole, CollectiveKind, KernelFn, LocalDecl, Param, Place, ShuffleMode, Stmt,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_autodiff::{AutodiffError, forward};
use unpopped_vocab::ElementKind as K;

const STEP: f64 = 1e-6;
const X: [f64; 2] = [0.8, 1.7];
const DIRECTION: [f64; 2] = [0.7, -1.3];

fn me() -> E {
    E::Exec(ExecId::ThreadIdx(0))
}

fn lane(i: i128) -> E {
    E::ConstInt(i, K::U32)
}

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![me()],
    }
}

/// Thread `i` contributes `sin(x[i]) * x[i]` to `kind` over the block and writes what it receives to `y[i]`.
fn kernel(kind: CollectiveKind) -> KernelFn {
    let v = E::Mul(
        Box::new(E::Unary(UnaryOp::Sin, Box::new(E::Local(0)))),
        Box::new(E::Local(0)),
    );
    KernelFn::new(
        "collective",
        K::F64,
        vec![
            Param::buffer("x", K::F64, BufferRole::Read, Some(1)),
            Param::buffer("y", K::F64, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(K::F64); 3],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: at(0),
            },
            Stmt::Let { local: 1, init: v },
            Stmt::Collective {
                kind,
                value: E::Local(1),
                result: 2,
                scope: Scope::Block,
            },
            Stmt::Store {
                place: at(1),
                value: E::Local(2),
            },
        ]),
    )
    .with_launch(LaunchShape::new([2, 1, 1], [1, 1, 1]))
}

fn after(buffers: &[&[f64]], run: impl Fn(&mut [KernelArg])) -> Vec<Vec<f64>> {
    let mut args: Vec<_> = buffers
        .iter()
        .map(|v| KernelArg::Buffer(TypedBuffer::from_f64(&[v.len() as i64], v)))
        .collect();
    run(&mut args);
    args.iter()
        .map(|a| match a {
            KernelArg::Buffer(b) => b.to_f64_vec(),
            other => panic!("not a buffer: {other:?}"),
        })
        .collect()
}

/// The tangent of `k` against a central difference, on every output, and that the case tells a wrong tangent from a right one.
fn assert_tangent_matches(k: &KernelFn) {
    assert_tangent_matches_at(k, X);
}

fn assert_tangent_matches_at(k: &KernelFn, at_x: [f64; 2]) {
    let d = forward(k, &[0, 1]).expect("differentiable");
    let primal = |args: &mut [KernelArg]| {
        run_launch(k, args).expect("runs");
    };
    let moved = |s: f64| [at_x[0] + s * DIRECTION[0], at_x[1] + s * DIRECTION[1]];
    let value = |x: [f64; 2]| after(&[&x, &[0.0; 2]], primal)[1].clone();
    let (up, down) = (value(moved(STEP)), value(moved(-STEP)));
    let got = after(&[&at_x, &[0.0; 2], &DIRECTION, &[0.0; 2]], |args| {
        run_launch(&d, args).expect("the derivative runs");
    });
    assert_eq!(got[1], value(at_x), "primal");
    let mut discriminates = false;
    for i in 0..2 {
        let difference = (up[i] - down[i]) / (2.0 * STEP);
        assert!(
            (got[3][i] - difference).abs() <= 1e-5 * difference.abs().max(1.0),
            "output {i}: tangent {}, difference {difference}",
            got[3][i]
        );
        discriminates |= difference.abs() > 0.1;
    }
    assert!(discriminates, "the case does not discriminate");
}

#[test]
fn the_tangent_of_a_sum_reduction_matches_a_difference() {
    assert_tangent_matches(&kernel(CollectiveKind::Reduce(ReduceOp::Sum)));
}

#[test]
fn the_tangent_of_an_inclusive_sum_scan_matches_a_difference() {
    let scan = CollectiveKind::Scan {
        op: ReduceOp::Sum,
        exclusive: false,
    };
    assert_tangent_matches(&kernel(scan));
}

#[test]
fn the_tangent_of_an_exclusive_sum_scan_matches_a_difference() {
    let scan = CollectiveKind::Scan {
        op: ReduceOp::Sum,
        exclusive: true,
    };
    assert_tangent_matches(&kernel(scan));
}

#[test]
fn the_tangent_of_a_broadcast_matches_a_difference() {
    assert_tangent_matches(&kernel(CollectiveKind::Broadcast { lane: lane(1) }));
}

#[test]
fn the_tangent_of_a_shuffle_matches_a_difference() {
    let swap = CollectiveKind::Shuffle {
        mode: ShuffleMode::Xor,
        operand: lane(1),
    };
    assert_tangent_matches(&kernel(swap));
}

fn refusal(kind: CollectiveKind) -> String {
    match forward(&kernel(kind), &[0, 1]) {
        Err(AutodiffError::Unsupported(what)) => what,
        other => panic!("not refused: {other:?}"),
    }
}

#[test]
fn the_tangent_of_a_maximum_reduction_matches_a_difference() {
    // lane 1 holds the maximum here
    assert_tangent_matches(&kernel(CollectiveKind::Reduce(ReduceOp::Max)));
}

#[test]
fn the_tangent_of_a_minimum_reduction_matches_a_difference() {
    // lane 0 holds the minimum here
    assert_tangent_matches(&kernel(CollectiveKind::Reduce(ReduceOp::Min)));
}

/// `d/dx (sin x * x)`.
fn slope(x: f64) -> f64 {
    x.cos() * x + x.sin()
}

/// With equal contributions the oracle keeps the first lane, so the tangent is that lane's, for both extremes; a central
/// difference has a kink there and cannot say, so the rule itself is asserted.
#[test]
fn a_tie_takes_the_tangent_of_the_first_lane() {
    let tie = [1.2, 1.2];
    for op in [ReduceOp::Max, ReduceOp::Min] {
        let k = kernel(CollectiveKind::Reduce(op));
        let d = forward(&k, &[0, 1]).expect("differentiable");
        let got = after(&[&tie, &[0.0; 2], &DIRECTION, &[0.0; 2]], |args| {
            run_launch(&d, args).expect("the derivative runs");
        });
        let want = slope(tie[0]) * DIRECTION[0];
        assert!(
            slope(tie[0]) * DIRECTION[1] - want != 0.0,
            "the case does not discriminate"
        );
        assert_eq!(got[3], vec![want; 2], "{op:?}");
    }
}

#[test]
fn the_tangent_of_a_product_reduction_matches_a_difference() {
    assert_tangent_matches(&kernel(CollectiveKind::Reduce(ReduceOp::Prod)));
}

/// With one contribution zero the product rule leaves that lane's tangent times the other lane's value; with both zero the
/// tangent is zero. `sin x * x` is zero at `x = 0` with a zero slope, so the contribution here is `x` itself.
#[test]
fn a_product_with_zero_lanes_takes_no_quotient() {
    let mut k = kernel(CollectiveKind::Reduce(ReduceOp::Prod));
    k.body.0[1] = Stmt::Let {
        local: 1,
        init: E::Local(0),
    };
    let d = forward(&k, &[0, 1]).expect("differentiable");
    for (at_x, want) in [
        ([0.0, 1.7], DIRECTION[0] * 1.7),
        ([0.8, 0.0], DIRECTION[1] * 0.8),
        ([0.0, 0.0], 0.0),
    ] {
        let got = after(&[&at_x, &[0.0; 2], &DIRECTION, &[0.0; 2]], |args| {
            run_launch(&d, args).expect("the derivative runs");
        });
        assert_eq!(got[3], vec![want; 2], "at {at_x:?}");
    }
}

fn scan(op: ReduceOp, exclusive: bool) -> CollectiveKind {
    CollectiveKind::Scan { op, exclusive }
}

/// Both orders of the inputs, so that each lane is the winner in one of them.
#[test]
fn the_tangent_of_a_maximum_or_minimum_scan_matches_a_difference() {
    for op in [ReduceOp::Max, ReduceOp::Min] {
        for at_x in [X, [X[1], X[0]]] {
            assert_tangent_matches_at(&kernel(scan(op, false)), at_x);
        }
    }
}

/// An exclusive scan hands lane 0 the identity, a constant, and lane 1 lane 0's contribution.
#[test]
fn the_tangent_of_an_exclusive_extreme_scan_is_the_previous_winners() {
    for op in [ReduceOp::Max, ReduceOp::Min] {
        let d = forward(&kernel(scan(op, true)), &[0, 1]).expect("differentiable");
        let got = after(&[&X, &[0.0; 2], &DIRECTION, &[0.0; 2]], |args| {
            run_launch(&d, args).expect("the derivative runs");
        });
        assert_eq!(got[3], vec![0.0, slope(X[0]) * DIRECTION[0]], "{op:?}");
    }
}

#[test]
fn a_tie_in_a_scan_keeps_the_first_lanes_tangent() {
    let tie = [1.2, 1.2];
    for op in [ReduceOp::Max, ReduceOp::Min] {
        let d = forward(&kernel(scan(op, false)), &[0, 1]).expect("differentiable");
        let got = after(&[&tie, &[0.0; 2], &DIRECTION, &[0.0; 2]], |args| {
            run_launch(&d, args).expect("the derivative runs");
        });
        assert_eq!(got[3], vec![slope(tie[0]) * DIRECTION[0]; 2], "{op:?}");
    }
}

#[test]
fn the_tangent_of_a_product_scan_matches_a_difference() {
    assert_tangent_matches(&kernel(scan(ReduceOp::Prod, false)));
}

/// Lane 0 receives the identity, a constant, and lane 1 lane 0's contribution.
#[test]
fn the_tangent_of_an_exclusive_product_scan_is_the_previous_lanes() {
    let d = forward(&kernel(scan(ReduceOp::Prod, true)), &[0, 1]).expect("differentiable");
    let got = after(&[&X, &[0.0; 2], &DIRECTION, &[0.0; 2]], |args| {
        run_launch(&d, args).expect("the derivative runs");
    });
    assert_eq!(got[3], vec![0.0, slope(X[0]) * DIRECTION[0]]);
}

/// A NaN contribution makes the scan NaN from that lane on, and those lanes' tangents are zero, as the reduction's is.
#[test]
fn a_nan_lane_has_a_zero_scan_tangent() {
    let d = forward(&kernel(scan(ReduceOp::Max, false)), &[0, 1]).expect("differentiable");
    let at_x = [0.8, f64::NAN];
    let got = after(&[&at_x, &[0.0; 2], &DIRECTION, &[0.0; 2]], |args| {
        run_launch(&d, args).expect("the derivative runs");
    });
    assert_eq!(got[3], vec![slope(at_x[0]) * DIRECTION[0], 0.0]);
}
