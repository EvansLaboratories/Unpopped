// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`Stmt::StreamKShare`, `Stmt::WorkRequest` and `Stmt::GridRegisters`** (union rows CUDA 13, 15, 79 and 81, CuTe 57
//! and 58, CUTLASS 9, 50, 57 and 60, Mojo 5 and 9): how the blocks of a grid share work and registers. Only an NVIDIA
//! emitter lowers them, so these tests pin what `unpopped` itself owes: the checker's type, count and divergence rules,
//! and the reference interpreter refusing each by name.

use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, GridRegisterOp, KernelError, KernelFn, LocalDecl, Stmt, check_kernel,
};
use unpopped::oracle::kernel_eval::KernelTrap;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

fn kernel(body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "grid_work",
        ElementKind::U32,
        vec![],
        vec![LocalDecl::scalar(ElementKind::U32); 4],
        Block(body),
    )
    .with_launch(LaunchShape::new([4, 1, 1], [3, 1, 1]))
}

fn u(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, ElementKind::U32)
}

fn share(tiles: ScalarExpr) -> Stmt {
    Stmt::StreamKShare {
        tiles,
        iters_per_tile: u(16),
        first: 0,
        count: 1,
    }
}

fn request() -> Stmt {
    Stmt::WorkRequest {
        granted: 0,
        block: [1, 2, 3],
    }
}

fn registers(op: GridRegisterOp, regs_per_thread: u32) -> Stmt {
    Stmt::GridRegisters {
        op,
        regs_per_thread,
    }
}

fn when(cond: ScalarExpr, then: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond,
        then: Block(then),
        els: Block(vec![]),
    }
}

fn thread() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

#[test]
fn each_statement_checks() {
    for st in [
        share(u(7)),
        request(),
        registers(GridRegisterOp::Take { granted: 0 }, 64),
        registers(GridRegisterOp::Give, 64),
    ] {
        assert_eq!(check_kernel(&kernel(vec![st.clone()])), Ok(()), "{st:?}");
    }
}

#[test]
fn a_tile_count_that_is_not_a_u32_is_refused() {
    let k = kernel(vec![share(ScalarExpr::ConstInt(7, ElementKind::I32))]);
    assert!(matches!(
        check_kernel(&k),
        Err(KernelError::TypeMismatch { .. })
    ));
}

#[test]
fn a_register_count_outside_the_range_or_not_a_multiple_of_eight_is_refused() {
    for (regs, ok) in [
        (0, false),
        (8, true),
        (12, false),
        (232, true),
        (240, false),
    ] {
        let k = kernel(vec![registers(GridRegisterOp::Give, regs)]);
        let got = check_kernel(&k);
        assert_eq!(got.is_ok(), ok, "{regs}: {got:?}");
        if !ok {
            assert!(matches!(got, Err(KernelError::GridWorkUnsupported { .. })));
        }
    }
}

#[test]
fn a_request_and_a_register_move_need_the_whole_block() {
    for st in [request(), registers(GridRegisterOp::Give, 8)] {
        let k = kernel(vec![when(thread(), vec![st.clone()])]);
        assert_eq!(
            check_kernel(&k),
            Err(KernelError::BarrierDivergent),
            "{st:?}"
        );
    }
}

/// A role is a branch on the block index: the whole block takes it, so blocks may move different amounts.
#[test]
fn blocks_with_different_roles_may_move_different_amounts() {
    let k = kernel(vec![Stmt::If {
        cond: ScalarExpr::Exec(ExecId::BlockIdx(0)),
        then: Block(vec![registers(GridRegisterOp::Give, 64)]),
        els: Block(vec![registers(GridRegisterOp::Take { granted: 0 }, 128)]),
    }]);
    assert_eq!(check_kernel(&k), Ok(()));
}

#[test]
fn every_thread_of_a_block_gets_the_same_answer() {
    for st in [
        share(u(7)),
        request(),
        registers(GridRegisterOp::Take { granted: 0 }, 8),
    ] {
        let k = kernel(vec![
            st.clone(),
            when(ScalarExpr::Local(0), vec![Stmt::barrier(Scope::Block)]),
        ]);
        assert_eq!(check_kernel(&k), Ok(()), "{st:?}");
    }
}

#[test]
fn a_share_of_a_tile_count_that_differs_between_threads_differs_too() {
    let k = kernel(vec![
        share(ScalarExpr::Cast(
            Box::new(thread()),
            unpopped::ir::CastSpec {
                to: ElementKind::U32,
                round: unpopped::ir::RoundMode::NearestEven,
                sat: unpopped::ir::Saturation::Wrap,
            },
        )),
        when(ScalarExpr::Local(0), vec![Stmt::barrier(Scope::Block)]),
    ]);
    assert_eq!(check_kernel(&k), Err(KernelError::BarrierDivergent));
}

#[test]
fn the_reference_interpreter_refuses_each_by_name() {
    for (st, name) in [
        (share(u(7)), "Stmt::StreamKShare"),
        (request(), "Stmt::WorkRequest"),
        (registers(GridRegisterOp::Give, 8), "Stmt::GridRegisters"),
    ] {
        let refused = run_launch(&kernel(vec![st]), &mut []);
        assert!(
            matches!(refused, Err(KernelTrap::Unsupported(what)) if what.contains(name)),
            "{name}: {refused:?}"
        );
    }
}

/// Blocks in clusters of two.
fn clustered(body: Vec<Stmt>) -> KernelFn {
    let mut k = kernel(body);
    k.launch = Some(LaunchShape::new([4, 1, 1], [4, 1, 1]).with_cluster([2, 1, 1]));
    k
}

fn id(e: ExecId) -> ScalarExpr {
    ScalarExpr::Exec(e)
}

/// Each block gets its own answer, so a barrier the whole grid must reach may not depend on one.
#[test]
fn an_answer_differs_between_blocks() {
    let take = registers(GridRegisterOp::Take { granted: 0 }, 8);
    for (st, local) in [(request(), 0), (request(), 1), (take, 0), (share(u(7)), 0)] {
        for k in [kernel, clustered] {
            let k = k(vec![
                st.clone(),
                when(ScalarExpr::Local(local), vec![Stmt::barrier(Scope::Device)]),
            ]);
            assert_eq!(
                check_kernel(&k),
                Err(KernelError::BarrierDivergent),
                "{st:?} {local}"
            );
        }
    }
}

/// With clusters, a request takes over a whole cluster: its blocks learn together whether it was granted.
#[test]
fn the_blocks_of_a_cluster_agree_on_whether_a_request_was_granted() {
    let k = clustered(vec![
        request(),
        when(ScalarExpr::Local(0), vec![Stmt::barrier(Scope::Cluster)]),
    ]);
    assert_eq!(check_kernel(&k), Ok(()));
}

#[test]
fn each_block_of_a_cluster_gets_its_own_block_index() {
    for local in 1..4 {
        let k = clustered(vec![
            request(),
            when(
                ScalarExpr::Local(local),
                vec![Stmt::barrier(Scope::Cluster)],
            ),
        ]);
        assert_eq!(check_kernel(&k), Err(KernelError::BarrierDivergent));
    }
}

#[test]
fn a_request_in_a_cluster_needs_the_whole_cluster() {
    for who in [ExecId::BlockIdx(0), ExecId::ClusterCtaRank] {
        let one_block = vec![when(id(who), vec![request()])];
        assert_eq!(
            check_kernel(&clustered(one_block)),
            Err(KernelError::BarrierDivergent),
            "{who:?}"
        );
    }
    // without clusters one block may ask by itself
    let alone = kernel(vec![when(id(ExecId::BlockIdx(0)), vec![request()])]);
    assert_eq!(check_kernel(&alone), Ok(()));
}
