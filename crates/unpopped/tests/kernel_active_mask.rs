// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`Stmt::ActiveMask`** (union row CUDA 29): the mask of the warp's lanes that are active where the statement stands. Only
//! an NVIDIA emitter lowers it, so these tests pin what `unpopped` itself owes: the checker's rules and the reference
//! interpreter refusing it by name.

use unpopped::exec::{LaunchShape, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{Block, KernelError, KernelFn, LocalDecl, Stmt, VoteKind, check_kernel};
use unpopped::oracle::kernel_eval::KernelTrap;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, U32, U64};

fn kernel(result: ElementKind, body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "active",
        U32,
        vec![],
        vec![
            LocalDecl::scalar(result),
            LocalDecl::scalar(U32),
            LocalDecl::scalar(U32),
        ],
        Block(body),
    )
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
}

fn mask() -> Stmt {
    Stmt::ActiveMask { result: 0 }
}

/// `if thread < 16 { then }`: the lanes of one warp take different paths.
fn divergent(then: Vec<Stmt>) -> Vec<Stmt> {
    let thread = ScalarExpr::Exec(unpopped::exec::ExecId::ThreadIdx(0));
    let cond = ScalarExpr::Binary(
        BinaryOp::CmpLt,
        Box::new(thread),
        Box::new(ScalarExpr::ConstInt(16, U32)),
    );
    vec![Stmt::If {
        cond,
        then: Block(then),
        els: Block(vec![]),
    }]
}

#[test]
fn it_is_admitted_under_a_divergent_branch_where_a_ballot_is_not() {
    assert_eq!(check_kernel(&kernel(U32, divergent(vec![mask()]))), Ok(()));
    let ballot = Stmt::Collective {
        kind: unpopped::kernel::CollectiveKind::Vote(VoteKind::Ballot),
        value: ScalarExpr::ConstInt(1, U32),
        result: 0,
        scope: Scope::Subgroup,
    };
    assert!(
        check_kernel(&kernel(U32, divergent(vec![ballot]))).is_err(),
        "control: a collective is refused under the same branch"
    );
}

#[test]
fn its_result_is_a_u32_and_needs_a_launch() {
    assert!(check_kernel(&kernel(U64, vec![mask()])).is_err());
    let mut k = kernel(U32, vec![mask()]);
    k.launch = None;
    assert_eq!(check_kernel(&k), Err(KernelError::ExecWithoutLaunch));
}

/// The mask differs between the paths that reach it, so a branch on it is not one the lanes take together.
#[test]
fn a_barrier_under_a_branch_on_the_mask_is_divergent() {
    let body = vec![
        mask(),
        Stmt::If {
            cond: ScalarExpr::Local(0),
            then: Block(vec![Stmt::barrier(Scope::Block)]),
            els: Block(vec![]),
        },
    ];
    assert_eq!(
        check_kernel(&kernel(U32, body)),
        Err(KernelError::BarrierDivergent)
    );
}

#[test]
fn the_reference_interpreter_refuses_it_by_name() {
    for body in [vec![mask()], divergent(vec![mask()])] {
        let refused = run_launch(&kernel(U32, body), &mut []);
        assert!(
            matches!(refused, Err(KernelTrap::Unsupported(what)) if what.contains("Stmt::ActiveMask")),
            "{refused:?}"
        );
    }
}
