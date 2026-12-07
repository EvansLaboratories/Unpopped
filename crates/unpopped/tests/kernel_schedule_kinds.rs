// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Two warp schedules of one kernel** (union row CUTLASS 54): two warps each reverse and scale their own 32 inputs
//! through a `Shared` staging area. Cooperative: both warps work at once, each in its own half. Ping-pong: one 32-slot
//! area that the warps take in turns, ordered by block barriers. Both give the same output; the selector is the
//! generator's argument.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    BarrierKind, Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{I32, U32};

const WARP: u32 = 32;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Cooperative,
    PingPong,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    None,
    /// The second warp never gets its turn.
    SecondWarpNeverRuns,
    /// Both warps use the shared area in the same turn.
    BothWarpsAtOnce,
}

fn c(v: u32) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}

fn sub(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Sub(Box::new(a), Box::new(b))
}

fn warp() -> ScalarExpr {
    ScalarExpr::Div(Box::new(tid()), Box::new(c(WARP)))
}

fn lane() -> ScalarExpr {
    sub(tid(), ScalarExpr::Mul(Box::new(warp()), Box::new(c(WARP))))
}

fn barrier() -> Stmt {
    Stmt::Barrier {
        scope: Scope::Block,
        kind: BarrierKind::Full,
    }
}

fn only_warp(w: u32, then: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond: ScalarExpr::Binary(BinaryOp::CmpEq, Box::new(warp()), Box::new(c(w))),
        then: Block(then),
        els: Block(vec![]),
    }
}

fn at(buffer: u32, index: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![index],
    }
}

fn staged(base: ScalarExpr, index: ScalarExpr) -> Place {
    Place::Alloc {
        alloc: 0,
        index: add(base, index),
    }
}

fn stage(local: u32, base: ScalarExpr) -> Vec<Stmt> {
    vec![
        Stmt::Load {
            local,
            place: at(0, tid()),
        },
        Stmt::Store {
            place: staged(base, lane()),
            value: ScalarExpr::Local(local),
        },
    ]
}

fn drain(local: u32, base: ScalarExpr) -> Vec<Stmt> {
    vec![
        Stmt::Load {
            local,
            place: staged(base, sub(c(WARP - 1), lane())),
        },
        Stmt::Store {
            place: at(1, tid()),
            value: ScalarExpr::Mul(
                Box::new(ScalarExpr::Local(local)),
                Box::new(ScalarExpr::ConstInt(3, I32)),
            ),
        },
    ]
}

fn body(kind: Kind, fault: Fault) -> Vec<Stmt> {
    if kind == Kind::Cooperative {
        let base = || ScalarExpr::Mul(Box::new(warp()), Box::new(c(WARP)));
        let mut out = stage(0, base());
        out.push(barrier());
        out.extend(drain(1, base()));
        return out;
    }
    let mut out = Vec::new();
    for turn in 0..2 {
        if turn == 1 && fault == Fault::SecondWarpNeverRuns {
            break;
        }
        let mut write = vec![only_warp(turn, stage(2 * turn, c(0)))];
        if fault == Fault::BothWarpsAtOnce {
            write.push(only_warp(1 - turn, stage(4, c(0))));
        }
        out.extend(write);
        out.push(barrier());
        out.push(only_warp(turn, drain(2 * turn + 1, c(0))));
        out.push(barrier());
    }
    out
}

fn kernel(kind: Kind, fault: Fault) -> KernelFn {
    let slots = match kind {
        Kind::Cooperative => 2 * WARP,
        Kind::PingPong => WARP,
    };
    KernelFn::new(
        "warp_schedule",
        I32,
        vec![
            Param::buffer("in", I32, BufferRole::Read, Some(1)),
            Param::buffer("out", I32, BufferRole::Write, Some(1)),
        ],
        (0..5).map(|_| LocalDecl::scalar(I32)).collect(),
        Block(body(kind, fault)),
    )
    .with_allocs(vec![AllocDecl::new(
        "staging",
        MemorySpace::Shared,
        I32,
        Extent::Static(slots),
    )])
    .with_launch(LaunchShape::new([2 * WARP, 1, 1], [1, 1, 1]).with_subgroup(WARP, WARP))
}

fn run(k: &KernelFn) -> Result<Vec<f64>, KernelTrap> {
    assert_eq!(check_kernel(k), Ok(()));
    let input: Vec<i32> = (0..64).map(|i| 100 + i).collect();
    let mut args = [
        KernelArg::Buffer(TypedBuffer::from_i32(&[64], &input)),
        KernelArg::Buffer(TypedBuffer::from_i32(&[64], &[0; 64])),
    ];
    run_launch(k, &mut args)?;
    let KernelArg::Buffer(out) = &args[1] else {
        unreachable!("a buffer")
    };
    Ok(out.to_f64_vec())
}

fn reference() -> Vec<f64> {
    (0..64)
        .map(|t| f64::from(3 * (100 + t / 32 * 32 + 31 - t % 32)))
        .collect()
}

#[test]
fn both_schedules_give_the_same_output() {
    for kind in [Kind::Cooperative, Kind::PingPong] {
        assert_eq!(run(&kernel(kind, Fault::None)), Ok(reference()), "{kind:?}");
    }
}

#[test]
fn a_warp_that_never_gets_its_turn_leaves_its_half_unwritten() {
    let got = run(&kernel(Kind::PingPong, Fault::SecondWarpNeverRuns)).expect("runs");
    assert_ne!(got, reference());
}

#[test]
fn two_warps_in_one_turn_race() {
    let got = run(&kernel(Kind::PingPong, Fault::BothWarpsAtOnce));
    assert!(got.is_err(), "{got:?}");
}
