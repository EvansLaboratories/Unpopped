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
