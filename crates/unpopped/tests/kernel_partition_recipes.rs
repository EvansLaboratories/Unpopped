// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A binary partition of a warp is a recipe over existing statements** (ROADMAP CUDA 31): the ballot of the predicate names the
//! lanes whose predicate holds, its complement names the rest, and a `MaskedCollective` over the lane's own side reduces within the
//! partition. `check_kernel` admits the kernel; the reference interpreter runs the ballot and refuses the masked collective by
//! name (only an NVIDIA emitter lowers it), the same as it does for any masked collective. The unmasked ballot alone is the control.

use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{BinaryOp, ReduceOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, CollectiveKind, KernelFn, LocalDecl, Param, Stmt, VoteKind, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{I32, U32};

fn u(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, U32)
}
fn l(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
}
fn bin(op: BinaryOp, a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Binary(op, Box::new(a), Box::new(b))
}

/// Odd lanes of a warp: the predicate of the partition.
fn odd() -> ScalarExpr {
    bin(BinaryOp::BitAnd, ScalarExpr::Exec(ExecId::LaneId), u(1))
}

fn kernel(body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "partition",
        I32,
        vec![Param::buffer("out", I32, BufferRole::ReadWrite, Some(1))],
        vec![
            LocalDecl::scalar(U32),
            LocalDecl::scalar(U32),
            LocalDecl::scalar(U32),
        ],
        Block(body),
    )
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
}

fn ballot() -> Stmt {
    Stmt::Collective {
        kind: CollectiveKind::Vote(VoteKind::Ballot),
        value: odd(),
        result: 0,
        scope: Scope::Subgroup,
    }
}

/// The lane's own side: the ballot where its predicate holds, its complement where it does not.
fn own_side() -> Stmt {
    Stmt::Let {
        local: 1,
        init: ScalarExpr::Select(
            Box::new(odd()),
            Box::new(l(0)),
            Box::new(bin(BinaryOp::BitXor, l(0), u(0xFFFF_FFFF))),
        ),
    }
}

fn reduce_over_own_side() -> Stmt {
    Stmt::MaskedCollective {
        kind: CollectiveKind::Reduce(ReduceOp::Sum),
        value: u(1),
        result: 2,
        members: l(1),
    }
}

fn run(k: &KernelFn) -> Result<(), KernelTrap> {
    assert_eq!(check_kernel(k), Ok(()), "well formed");
    let mut args = vec![KernelArg::Buffer(TypedBuffer::new(
        I32,
        vec![64],
        vec![1],
        vec![0; 256],
    ))];
    run_launch(k, &mut args)
}

#[test]
fn the_ballot_alone_runs_and_the_masked_reduction_is_refused_by_name() {
    // control: the ballot and the side selection are ordinary statements and run
    assert_eq!(run(&kernel(vec![ballot(), own_side()])), Ok(()));
    // the same kernel with the masked reduction checks, and is refused by the interpreter by name
    let got = run(&kernel(vec![ballot(), own_side(), reduce_over_own_side()]));
    assert!(
        matches!(&got, Err(KernelTrap::Unsupported(what)) if what.contains("MaskedCollective")),
        "{got:?}"
    );
}
