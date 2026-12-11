// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Multicast `tcgen05.commit`** (`Stmt::Tcgen05CommitMulticast`, ROADMAP U95): the checker's rules, each with the form
//! that breaks it beside one that is admitted, and the interpreter's refusal by name. Only an NVIDIA emitter lowers the
//! statement, so there is no result to compare.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{Block, KernelError, KernelFn, Place, Stmt, check_kernel};
use unpopped::oracle::kernel_eval::KernelTrap;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, F32, U32, U64};

fn int(v: i128, t: ElementKind) -> ScalarExpr {
    ScalarExpr::ConstInt(v, t)
}

fn commit(alloc: u32, cta_mask: ScalarExpr, mask32: bool) -> Stmt {
    Stmt::Tcgen05CommitMulticast {
        bar: Place::Alloc {
            alloc,
            index: int(0, U32),
        },
        cta_mask,
        mask32,
    }
}

fn launch() -> LaunchShape {
    LaunchShape::new([128, 1, 1], [2, 1, 1]).with_subgroup(32, 32)
}

/// `st` run by thread 0, over an `mbarrier` word (0) and a 32-bit `Shared` word (1).
fn kernel(st: Stmt, launch: LaunchShape) -> KernelFn {
    let thread0 = ScalarExpr::Binary(
        BinaryOp::CmpEq,
        Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))),
        Box::new(int(0, U32)),
    );
    KernelFn::new(
        "commit_multicast",
        F32,
        vec![],
        vec![],
        Block(vec![Stmt::If {
            cond: thread0,
            then: Block(vec![st]),
            els: Block(vec![]),
        }]),
    )
    .with_launch(launch)
    .with_allocs(vec![
        AllocDecl::new("bar", MemorySpace::Shared, U64, Extent::Static(1)),
        AllocDecl::new("word", MemorySpace::Shared, U32, Extent::Static(1)),
    ])
}

fn clustered(st: Stmt) -> KernelFn {
    kernel(st, launch().with_cluster([2, 1, 1]))
}

#[test]
fn both_widths_are_admitted() {
    for mask32 in [false, true] {
        let k = clustered(commit(0, int(3, U32), mask32));
        assert_eq!(check_kernel(&k), Ok(()), "mask32 {mask32}");
    }
}

#[test]
fn a_mask_that_is_not_u32_is_refused() {
    assert_eq!(
        check_kernel(&clustered(commit(0, int(3, U64), false))),
        Err(KernelError::Tcgen05Unsupported {
            what: "a multicast mask that is not U32"
        })
    );
}

#[test]
fn a_launch_without_clusters_is_refused() {
    assert_eq!(
        check_kernel(&kernel(commit(0, int(3, U32), false), launch())),
        Err(KernelError::Tcgen05Unsupported {
            what: "a multicast commit in a launch that does not name clusters"
        })
    );
}

#[test]
fn a_barrier_that_is_not_64_bits_is_refused() {
    let k = clustered(commit(1, int(3, U32), false));
    let err = check_kernel(&k).expect_err("a 32-bit barrier");
    assert!(format!("{err:?}").contains("not 64 bits"), "{err:?}");
}

#[test]
fn the_interpreter_refuses_it_by_name() {
    let k = clustered(commit(0, int(3, U32), false));
    let err = run_launch(&k, &mut []).expect_err("the interpreter must refuse");
    assert!(
        matches!(err, KernelTrap::Unsupported(why) if why.contains("Tcgen05CommitMulticast")),
        "{err:?}"
    );
}
