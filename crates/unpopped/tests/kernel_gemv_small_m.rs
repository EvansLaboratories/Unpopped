// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Small-M GEMV** `y = A x`: one thread block per output row, the K dimension split over the block's threads, the partial
//! sums gathered in shared memory behind a barrier. The kernel carries the tile schedule it follows. All values are small
//! integers, so every `F32` sum is exact.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    BarrierKind, Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, Unroll, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped::schedule::{ScheduleSpec, TileDims, TileHierarchy};
use unpopped_vocab::ElementKind::{F32, I32};

const M: usize = 3;
const K: usize = 12;
const LANES: u32 = 4;

fn ci(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, I32)
}

fn id(e: ExecId) -> ScalarExpr {
    let spec = CastSpec {
        to: I32,
        round: RoundMode::NearestEven,
        sat: Saturation::Wrap,
    };
    ScalarExpr::Cast(Box::new(ScalarExpr::Exec(e)), spec)
}

fn local(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
}

fn shared(index: ScalarExpr) -> Place {
    Place::Alloc { alloc: 0, index }
}

fn at(buffer: u32, coords: Vec<ScalarExpr>) -> Place {
    Place::Logical { buffer, coords }
}

fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}

fn for_from(counter: u32, start: ScalarExpr, end: u32, step: u32, body: Vec<Stmt>) -> Stmt {
    Stmt::For {
        local: counter,
        start,
        end: ci(i128::from(end)),
        step: ci(i128::from(step)),
        unroll: Unroll::None,
        body: Block(body),
    }
}

fn zero(local: u32) -> Stmt {
    Stmt::Let {
        local,
        init: ScalarExpr::Const(0.0),
    }
}

/// One K step of a thread's partial sum.
fn accumulate() -> Vec<Stmt> {
    let row = || id(ExecId::BlockIdx(0));
    let product = ScalarExpr::Mul(Box::new(local(1)), Box::new(local(2)));
    vec![
        Stmt::Load {
            local: 1,
            place: at(0, vec![row(), local(0)]),
        },
        Stmt::Load {
            local: 2,
            place: at(1, vec![local(0)]),
        },
        Stmt::Assign {
            local: 3,
            value: add(local(3), product),
        },
    ]
}

/// Thread 0 sums the lanes' partials into `y[row]`.
fn gather_row() -> Stmt {
    let row = || id(ExecId::BlockIdx(0));
    let gather = vec![
        Stmt::Load {
            local: 5,
            place: shared(local(4)),
        },
        Stmt::Assign {
            local: 6,
            value: add(local(6), local(5)),
        },
    ];
    let first = ScalarExpr::Binary(
        unpopped::ir::BinaryOp::CmpEq,
        Box::new(id(ExecId::ThreadIdx(0))),
        Box::new(ci(0)),
    );
    Stmt::If {
        cond: first,
        then: Block(vec![
            zero(6),
            for_from(4, ci(0), LANES, 1, gather),
            Stmt::Store {
                place: at(2, vec![row()]),
                value: local(6),
            },
        ]),
        els: Block(vec![]),
    }
}

/// Parameters, locals, the shared partials, the schedule and the launch around `body`.
fn wrap(body: Block) -> KernelFn {
    let schedule = ScheduleSpec {
        tile: Some(TileHierarchy {
            cta: TileDims::new(1, 1, K as u32),
            warp: Some(TileDims::new(1, 1, LANES)),
            instr: None,
        }),
        ..ScheduleSpec::default()
    };
    KernelFn::new(
        "gemv_small_m",
        F32,
        vec![
            Param::buffer("a", F32, BufferRole::Read, Some(2)),
            Param::buffer("x", F32, BufferRole::Read, Some(1)),
            Param::buffer("y", F32, BufferRole::Write, Some(1)),
        ],
        [I32, F32, F32, F32, I32, F32, F32]
            .map(LocalDecl::scalar)
            .to_vec(),
        body,
    )
    .with_allocs(vec![AllocDecl::new(
        "partial",
        MemorySpace::Shared,
        F32,
        Extent::Static(LANES),
    )])
    .with_schedule(schedule)
    .with_launch(LaunchShape::new([LANES, 1, 1], [M as u32, 1, 1]))
}

/// Locals: 0 `k`, 1 `a`, 2 `x`, 3 the thread's partial sum, 4 the lane thread 0 gathers, 5 its partial, 6 the row sum.
/// `stride` is the K step of one thread; the correct kernel steps by the lane count.
fn gemv(stride: u32) -> KernelFn {
    let body = vec![
        zero(3),
        for_from(0, id(ExecId::ThreadIdx(0)), K as u32, stride, accumulate()),
        Stmt::Store {
            place: shared(id(ExecId::ThreadIdx(0))),
            value: local(3),
        },
        Stmt::Barrier {
            scope: Scope::Block,
            kind: BarrierKind::Full,
        },
        gather_row(),
    ];
    wrap(Block(body))
}

fn a_values() -> Vec<f32> {
    (0..M * K).map(|i| (i % 7) as f32 - 2.0).collect()
}

fn x_values() -> Vec<f32> {
    (0..K).map(|k| (k + 1) as f32).collect()
}

fn reference() -> Vec<f64> {
    let (a, x) = (a_values(), x_values());
    a.chunks(K)
        .map(|row| row.iter().zip(&x).map(|(a, x)| f64::from(a * x)).sum())
        .collect()
}

fn run(k: &KernelFn) -> Vec<f64> {
    check_kernel(k).expect("checks");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[M as i64, K as i64], &a_values())),
        KernelArg::Buffer(TypedBuffer::from_f32(&[K as i64], &x_values())),
        KernelArg::Buffer(TypedBuffer::from_f32(&[M as i64], &[0.0; M])),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(y) = &args[2] else {
        unreachable!()
    };
    y.to_f64_vec()
}

#[test]
fn every_row_matches_the_serial_dot_product() {
    assert_eq!(run(&gemv(LANES)), reference());
}

#[test]
fn threads_that_do_not_skip_each_others_columns_give_other_values() {
    // a stride of 1 makes thread t add the columns t..K, so columns are counted more than once
    assert_ne!(run(&gemv(1)), reference());
}
