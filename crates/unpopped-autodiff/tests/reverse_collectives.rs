// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reverse mode through the collectives whose result is linear in the contributed values (sum reduce, inclusive and
//! exclusive sum scan). Four threads of one block each contribute `sin(x[i]) * x[i]`, receive a result and write
//! `result * w[i]`. The gradient with respect to `x` and `w` of `sum SEED[i] * y[i]` is compared with central finite
//! differences of the original kernel, which the oracle runs on the same launch. Any other collective is refused by name.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{ReduceOp, ScalarExpr as E, UnaryOp};
use unpopped::kernel::{
    Block, BufferRole, CollectiveKind, KernelFn, LocalDecl, Param, Place, ShuffleMode, Stmt,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_autodiff::{AutodiffError, reverse};
use unpopped_vocab::ElementKind as K;

const THREADS: usize = 4;
const X: [f64; THREADS] = [0.4, 0.7, 0.9, -0.3];
const W: [f64; THREADS] = [1.1, -0.5, 0.8, 0.6];
const SEED: [f64; THREADS] = [1.3, -0.6, 0.5, 0.2];

fn me() -> E {
    E::Exec(ExecId::ThreadIdx(0))
}

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![me()],
    }
}

fn mul(a: E, b: E) -> E {
    E::Mul(Box::new(a), Box::new(b))
}

/// Thread `i` contributes `sin(x[i]) * x[i]` to `kind` over the block and writes `result * w[i]` to `y[i]`.
fn kernel(kind: CollectiveKind) -> KernelFn {
    let v = mul(E::Unary(UnaryOp::Sin, Box::new(E::Local(0))), E::Local(0));
    KernelFn::new(
        "collective",
        K::F64,
        vec![
            Param::buffer("x", K::F64, BufferRole::Read, Some(1)),
            Param::buffer("w", K::F64, BufferRole::Read, Some(1)),
            Param::buffer("y", K::F64, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(K::F64); 4],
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
            Stmt::Load {
                local: 3,
                place: at(1),
            },
            Stmt::Store {
                place: at(2),
                value: mul(E::Local(2), E::Local(3)),
            },
        ]),
    )
    .with_launch(LaunchShape::new([THREADS as u32, 1, 1], [1, 1, 1]))
}

fn buffer(values: &[f64]) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::from_f64_as(
        K::F64,
        &[values.len() as i64],
        values,
    ))
}

fn values(arg: &KernelArg) -> Vec<f64> {
    match arg {
        KernelArg::Buffer(b) => b.to_f64_vec(),
        other => panic!("not a buffer: {other:?}"),
    }
}

/// `sum_i SEED[i] * y[i]` of the original kernel.
fn objective(k: &KernelFn, x: &[f64], w: &[f64]) -> f64 {
    let mut args = [buffer(x), buffer(w), buffer(&[0.0; THREADS])];
    run_launch(k, &mut args).expect("the kernel runs");
    values(&args[2]).iter().zip(SEED).map(|(y, s)| y * s).sum()
}

/// The gradients of the objective with respect to `x` and `w`, by reverse mode.
fn pulled(k: &KernelFn) -> (Vec<f64>, Vec<f64>) {
    let d = reverse(k, &[0, 1, 2]).expect("reverse");
    let zero = [0.0; THREADS];
    let mut args = [
        buffer(&X),
        buffer(&W),
        buffer(&zero),
        buffer(&zero),
        buffer(&zero),
        buffer(&SEED),
    ];
    run_launch(&d, &mut args).expect("reverse runs");
    (values(&args[3]), values(&args[4]))
}

/// The same gradients by central differences of the original kernel.
fn differenced(k: &KernelFn) -> (Vec<f64>, Vec<f64>) {
    let h = 1e-6;
    let (mut gx, mut gw) = (vec![0.0; THREADS], vec![0.0; THREADS]);
    for i in 0..THREADS {
        let (mut up, mut down) = (X, X);
        up[i] += h;
        down[i] -= h;
        gx[i] = (objective(k, &up, &W) - objective(k, &down, &W)) / (2.0 * h);
        let (mut up, mut down) = (W, W);
        up[i] += h;
        down[i] -= h;
        gw[i] = (objective(k, &X, &up) - objective(k, &X, &down)) / (2.0 * h);
    }
    (gx, gw)
}

fn assert_matches_differences(kind: CollectiveKind) {
    let k = kernel(kind);
    let ((gx, gw), (fx, fw)) = (pulled(&k), differenced(&k));
    for (got, want) in gx.iter().chain(&gw).zip(fx.iter().chain(&fw)) {
        assert!(
            (got - want).abs() <= 1e-6 * want.abs().max(1.0),
            "{gx:?} {gw:?} against {fx:?} {fw:?}"
        );
    }
    assert!(
        fx.iter().chain(&fw).any(|v| v.abs() > 0.1),
        "the case does not discriminate"
    );
    // each lane's gradient differs from its neighbour's, so a lane-blind adjoint cannot match
    assert!(
        fx.windows(2).any(|p| (p[0] - p[1]).abs() > 1e-3),
        "the lanes do not differ"
    );
}

#[test]
fn a_sum_reduction_has_the_gradient_of_finite_differences() {
    assert_matches_differences(CollectiveKind::Reduce(ReduceOp::Sum));
}

#[test]
fn an_inclusive_sum_scan_has_the_gradient_of_finite_differences() {
    let scan = CollectiveKind::Scan {
        op: ReduceOp::Sum,
        exclusive: false,
    };
    assert_matches_differences(scan);
}

#[test]
fn an_exclusive_sum_scan_has_the_gradient_of_finite_differences() {
    let scan = CollectiveKind::Scan {
        op: ReduceOp::Sum,
        exclusive: true,
    };
    assert_matches_differences(scan);
}

fn refusal(k: &KernelFn) -> String {
    match reverse(k, &[0, 1, 2]) {
        Err(AutodiffError::Unsupported(what)) => what,
        other => panic!("not refused: {other:?}"),
    }
}

#[test]
fn a_maximum_reduction_is_refused_by_name() {
    let what = refusal(&kernel(CollectiveKind::Reduce(ReduceOp::Max)));
    assert!(what.contains("Reduce(Max)"), "{what}");
}

#[test]
fn a_collective_in_a_kernel_with_a_float_shared_allocation_is_refused_by_name() {
    let mut k = kernel(CollectiveKind::Reduce(ReduceOp::Sum));
    k.allocs.push(AllocDecl::new(
        "tile",
        MemorySpace::Shared,
        K::F64,
        Extent::Static(THREADS as u32),
    ));
    let what = refusal(&k);
    assert!(what.contains("`tile`"), "{what}");
}

#[test]
fn a_collective_inside_a_branch_is_refused_by_name() {
    let mut k = kernel(CollectiveKind::Reduce(ReduceOp::Sum));
    // the collective and everything that reads its result move into one branch
    let tail: Vec<Stmt> = k.body.0.drain(2..).collect();
    k.body.0.push(Stmt::If {
        cond: E::Const(1.0),
        then: Block(tail),
        els: Block(Vec::new()),
    });
    let what = refusal(&k);
    assert!(
        what.contains("Reduce(Sum)") && what.contains("control flow"),
        "{what}"
    );
}

#[test]
fn a_result_assigned_twice_is_refused_by_name() {
    let mut k = kernel(CollectiveKind::Reduce(ReduceOp::Sum));
    k.body.0.insert(
        3,
        Stmt::Assign {
            local: 2,
            value: E::Const(0.0),
        },
    );
    let what = refusal(&k);
    assert!(what.contains("more than once"), "{what}");
}

fn lane(i: i128) -> E {
    E::ConstInt(i, K::U32)
}

#[test]
fn the_gradient_of_a_broadcast_matches_differences() {
    for from in [0, 2] {
        assert_matches_differences(CollectiveKind::Broadcast { lane: lane(from) });
    }
}

/// Every mode, with operands that leave some lanes reading their own value (`Up`, `Down`, `Xor` past the end) and one
/// that two lanes read alike (`Idx` of a constant), so the adjoints of several lanes add up in one.
#[test]
fn the_gradient_of_a_shuffle_matches_differences() {
    let next = E::Add(Box::new(me()), Box::new(lane(1)));
    for (mode, operand) in [
        (ShuffleMode::Idx, next),
        (ShuffleMode::Idx, lane(1)),
        (ShuffleMode::Up, lane(1)),
        (ShuffleMode::Down, lane(3)),
        (ShuffleMode::Xor, lane(1)),
        (ShuffleMode::Xor, lane(5)),
    ] {
        assert_matches_differences(CollectiveKind::Shuffle { mode, operand });
    }
}

#[test]
fn a_lane_operand_that_reads_a_local_is_refused_by_name() {
    let kind = CollectiveKind::Broadcast { lane: E::Local(1) };
    match reverse(&kernel(kind), &[0, 1, 2]) {
        Err(e) => assert!(format!("{e}").contains("lane operand"), "{e}"),
        Ok(_) => panic!("not refused"),
    }
}
