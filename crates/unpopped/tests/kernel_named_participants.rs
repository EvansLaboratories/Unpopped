// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Synchronization whose participants a thread names** (`Stmt::MaskedSync`, `Stmt::MaskedCollective`), the split
//! cluster barrier (`BarrierKind::ClusterArrive` / `ClusterWait`) and the `Cluster`-scope `Collective`.
//! `check_kernel` admits them; only an NVIDIA emitter lowers them, so the reference interpreter refuses each by name.

use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{BinaryOp, ReduceOp, ScalarExpr};
use unpopped::kernel::{
    BarrierKind, Block, BufferRole, CollectiveKind, KernelError, KernelFn, LocalDecl, Module,
    Param, ShuffleMode, Stmt, VoteKind, check_kernel, check_module,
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
fn is_zero(id: ExecId) -> ScalarExpr {
    ScalarExpr::Binary(
        BinaryOp::CmpEq,
        Box::new(ScalarExpr::Exec(id)),
        Box::new(u(0)),
    )
}
fn when(cond: ScalarExpr, body: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond,
        then: Block(body),
        els: Block(vec![]),
    }
}

fn warp() -> LaunchShape {
    LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32)
}
fn cluster() -> LaunchShape {
    LaunchShape::new([32, 1, 1], [2, 1, 1])
        .with_subgroup(32, 32)
        .with_cluster([2, 1, 1])
}

/// A kernel with an `i32` output buffer and `U32` locals.
fn kernel(shape: LaunchShape, body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "participants",
        I32,
        vec![Param::buffer("out", I32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(U32), LocalDecl::scalar(U32)],
        Block(body),
    )
    .with_launch(shape)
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

fn refused_naming(k: &KernelFn, name: &str) {
    let got = run(k);
    assert!(
        matches!(got, Err(KernelTrap::Unsupported(what)) if what.contains(name)),
        "{name}: {got:?}"
    );
}

fn sync(members: ScalarExpr) -> Stmt {
    Stmt::MaskedSync { members }
}

fn masked(kind: CollectiveKind) -> Stmt {
    Stmt::MaskedCollective {
        kind,
        value: u(1),
        result: 0,
        members: u(0x5555_5555),
    }
}

fn split(kind: BarrierKind) -> Stmt {
    Stmt::Barrier {
        scope: Scope::Cluster,
        kind,
    }
}
fn arrive() -> Stmt {
    split(BarrierKind::ClusterArrive { relaxed: false })
}
fn wait() -> Stmt {
    split(BarrierKind::ClusterWait)
}

fn cluster_collective(kind: CollectiveKind) -> Stmt {
    Stmt::Collective {
        kind,
        value: u(1),
        result: 0,
        scope: Scope::Cluster,
    }
}

fn refused(k: &KernelFn) -> bool {
    matches!(
        check_kernel(k),
        Err(KernelError::ParticipantsUnsupported { .. })
    )
}

#[test]
fn a_masked_sync_checks_and_the_interpreter_refuses_it_by_name() {
    refused_naming(&kernel(warp(), vec![sync(u(3))]), "MaskedSync");
}

#[test]
fn the_admitted_masked_collectives_check_and_are_refused_by_name() {
    for kind in [
        CollectiveKind::Shuffle {
            mode: ShuffleMode::Xor,
            operand: u(2),
        },
        CollectiveKind::Reduce(ReduceOp::Sum),
        CollectiveKind::Scan {
            op: ReduceOp::Sum,
            exclusive: true,
        },
        CollectiveKind::Broadcast { lane: u(0) },
    ] {
        refused_naming(&kernel(warp(), vec![masked(kind)]), "MaskedCollective");
    }
}

#[test]
fn a_masked_vote_match_or_user_combine_is_refused() {
    for kind in [
        CollectiveKind::Vote(VoteKind::Any),
        CollectiveKind::MatchAny,
        CollectiveKind::MatchAll,
        CollectiveKind::ReduceWith { combine: 0 },
        CollectiveKind::ScanWith { combine: 0 },
    ] {
        assert!(
            refused(&kernel(warp(), vec![masked(kind.clone())])),
            "{kind:?}"
        );
    }
}

#[test]
fn a_member_mask_is_a_u32_over_at_most_32_lanes() {
    let signed = ScalarExpr::ConstInt(3, I32);
    assert!(matches!(
        check_kernel(&kernel(warp(), vec![sync(signed)])),
        Err(KernelError::TypeMismatch { .. })
    ));
    let wide = LaunchShape::new([64, 1, 1], [1, 1, 1]).with_subgroup(64, 64);
    assert!(refused(&kernel(wide, vec![sync(u(3))])));
}

#[test]
fn a_masked_sync_may_sit_under_thread_dependent_control_where_a_barrier_may_not() {
    let odd = is_zero(ExecId::ThreadIdx(0));
    let masked = kernel(warp(), vec![when(odd.clone(), vec![sync(u(1))])]);
    assert_eq!(check_kernel(&masked), Ok(()));
    let plain = kernel(warp(), vec![when(odd, vec![Stmt::barrier(Scope::Block)])]);
    assert_eq!(check_kernel(&plain), Err(KernelError::BarrierDivergent));
}

#[test]
fn a_masked_result_is_divergent() {
    let k = kernel(
        warp(),
        vec![
            masked(CollectiveKind::Reduce(ReduceOp::Sum)),
            when(l(0), vec![Stmt::barrier(Scope::Block)]),
        ],
    );
    assert_eq!(check_kernel(&k), Err(KernelError::BarrierDivergent));
}

#[test]
fn a_paired_split_cluster_barrier_checks_and_is_refused_by_name() {
    for relaxed in [false, true] {
        let k = kernel(
            cluster(),
            vec![
                split(BarrierKind::ClusterArrive { relaxed }),
                Stmt::barrier(Scope::Block),
                wait(),
                arrive(),
                wait(),
            ],
        );
        refused_naming(&k, "split cluster barrier");
    }
}

#[test]
fn an_unpaired_split_cluster_barrier_is_refused() {
    let always = u(1);
    let full = Stmt::barrier(Scope::Cluster);
    for (why, body) in [
        ("no wait", vec![arrive()]),
        ("no arrive", vec![wait()]),
        ("wait first", vec![wait(), arrive()]),
        ("two arrives", vec![arrive(), arrive(), wait()]),
        (
            "wait in a nested block",
            vec![arrive(), when(always.clone(), vec![wait()])],
        ),
        (
            "a full cluster barrier between",
            vec![arrive(), full.clone(), wait()],
        ),
        (
            "a nested full cluster barrier between",
            vec![arrive(), when(always.clone(), vec![full]), wait()],
        ),
        (
            "a return between",
            vec![arrive(), when(always, vec![Stmt::Return]), wait()],
        ),
    ] {
        assert!(refused(&kernel(cluster(), body)), "{why}");
    }
}

#[test]
fn a_split_cluster_barrier_needs_cluster_scope_a_cluster_launch_and_uniform_control() {
    let block_scope = Stmt::Barrier {
        scope: Scope::Block,
        kind: BarrierKind::ClusterWait,
    };
    assert!(refused(&kernel(cluster(), vec![arrive(), block_scope])));
    assert_eq!(
        check_kernel(&kernel(warp(), vec![arrive(), wait()])),
        Err(KernelError::BadBarrierScope)
    );
    for id in [ExecId::ThreadIdx(0), ExecId::BlockIdx(0)] {
        let k = kernel(cluster(), vec![when(is_zero(id), vec![arrive(), wait()])]);
        assert_eq!(
            check_kernel(&k),
            Err(KernelError::BarrierDivergent),
            "{id:?}"
        );
    }
}

#[test]
fn a_cluster_collective_checks_and_the_interpreter_refuses_it_by_name() {
    for kind in [
        CollectiveKind::Reduce(ReduceOp::Sum),
        CollectiveKind::Scan {
            op: ReduceOp::Max,
            exclusive: false,
        },
        CollectiveKind::Broadcast { lane: u(40) },
    ] {
        refused_naming(
            &kernel(cluster(), vec![cluster_collective(kind)]),
            "Cluster Collective",
        );
    }
}

#[test]
fn other_cluster_collectives_are_refused() {
    let shuffle = CollectiveKind::Shuffle {
        mode: ShuffleMode::Up,
        operand: u(1),
    };
    for kind in [
        shuffle,
        CollectiveKind::Vote(VoteKind::All),
        CollectiveKind::MatchAny,
    ] {
        let k = kernel(cluster(), vec![cluster_collective(kind)]);
        assert!(matches!(
            check_kernel(&k),
            Err(KernelError::CollectiveUnsupported { .. })
        ));
    }
    let sum = cluster_collective(CollectiveKind::Reduce(ReduceOp::Sum));
    assert_eq!(
        check_kernel(&kernel(warp(), vec![sum])),
        Err(KernelError::BadBarrierScope)
    );
}

#[test]
fn a_cluster_collective_under_a_block_dependent_branch_is_refused() {
    let sum = cluster_collective(CollectiveKind::Reduce(ReduceOp::Sum));
    let k = kernel(
        cluster(),
        vec![when(is_zero(ExecId::BlockIdx(0)), vec![sum])],
    );
    assert_eq!(check_kernel(&k), Err(KernelError::BarrierDivergent));
}

/// The cluster's blocks must all take the call that reaches a cluster barrier, as they must the barrier itself.
#[test]
fn a_call_that_reaches_a_cluster_barrier_under_a_block_dependent_branch_is_refused() {
    let callee = KernelFn::new(
        "sync_cluster",
        I32,
        vec![],
        vec![],
        Block(vec![Stmt::barrier(Scope::Cluster)]),
    );
    let call = Stmt::Call {
        callee: 1,
        args: vec![],
        result: None,
    };
    let straight = Module::new(vec![kernel(cluster(), vec![call.clone()]), callee.clone()]);
    assert_eq!(check_module(&straight, 0), Ok(()), "the control");
    let branched = Module::new(vec![
        kernel(
            cluster(),
            vec![when(is_zero(ExecId::BlockIdx(0)), vec![call])],
        ),
        callee,
    ]);
    assert_eq!(
        check_module(&branched, 0),
        Err(KernelError::BarrierDivergent)
    );
}
