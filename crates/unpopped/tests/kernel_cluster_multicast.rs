// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Operations that reach other blocks of a cluster** (`Stmt::MbarCluster`, `Stmt::CopyBulkMulticast`; ROADMAP U93,
//! U83): the checker's rules, each with the form that breaks it beside one that is admitted, and the interpreter's
//! refusal by name. Only an NVIDIA emitter lowers them, so there is no result to compare.

use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, MbarClusterOp, MbarClusterTarget, Param, Place, Stmt,
    check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, F32, U32, U64};

fn int(v: i128, t: ElementKind) -> ScalarExpr {
    ScalarExpr::ConstInt(v, t)
}

fn at(alloc: u32) -> Place {
    Place::Alloc {
        alloc,
        index: int(0, U32),
    }
}

fn clustered() -> LaunchShape {
    LaunchShape::new([32, 1, 1], [2, 1, 1]).with_cluster([2, 1, 1])
}

fn unclustered() -> LaunchShape {
    LaunchShape::new([32, 1, 1], [2, 1, 1])
}

/// `st` over an `mbarrier` word (0), a `Shared` tile (1), a 32-bit `Shared` word (2) and a read-only buffer.
fn kernel(st: Stmt, launch: LaunchShape) -> KernelFn {
    KernelFn::new(
        "cluster_multicast",
        F32,
        vec![Param::buffer("src", F32, BufferRole::Read, Some(1))],
        vec![],
        Block(vec![st]),
    )
    .with_launch(launch)
    .with_allocs(vec![
        AllocDecl::new("bar", MemorySpace::Shared, U64, Extent::Static(1)),
        AllocDecl::new("tile", MemorySpace::Shared, F32, Extent::Static(4)),
        AllocDecl::new("word", MemorySpace::Shared, U32, Extent::Static(1)),
    ])
}

fn mbar(op: MbarClusterOp, target: MbarClusterTarget) -> Stmt {
    Stmt::MbarCluster {
        bar: at(0),
        op,
        target,
    }
}

fn copy(cta_mask: ScalarExpr, mask32: bool) -> Stmt {
    Stmt::CopyBulkMulticast {
        dst: at(1),
        src: Place::Logical {
            buffer: 0,
            coords: vec![int(0, U32)],
        },
        elems: 4,
        bar: at(0),
        cta_mask,
        mask32,
    }
}

fn ops() -> [MbarClusterOp; 4] {
    [
        MbarClusterOp::Arrive { tx: None },
        MbarClusterOp::Arrive {
            tx: Some(int(16, U32)),
        },
        MbarClusterOp::ExpectTx {
            bytes: int(16, U32),
        },
        MbarClusterOp::CompleteTx {
            bytes: int(16, U32),
        },
    ]
}

#[test]
fn every_operation_is_admitted_for_one_block_and_for_a_mask() {
    for op in ops() {
        for target in [
            MbarClusterTarget::Block(int(1, U32)),
            MbarClusterTarget::Mask(int(3, U32)),
        ] {
            let st = mbar(op.clone(), target.clone());
            assert_eq!(
                check_kernel(&kernel(st, clustered())),
                Ok(()),
                "{op:?} {target:?}"
            );
        }
    }
}

fn mbar_refusal(k: &KernelFn) -> &'static str {
    match check_kernel(k) {
        Err(KernelError::MbarrierUnsupported { what }) => what,
        other => panic!("want an mbarrier refusal, got {other:?}"),
    }
}

#[test]
fn the_barrier_operation_refuses_what_it_cannot_spell() {
    let arrive = || MbarClusterOp::Arrive { tx: None };
    let one = || MbarClusterTarget::Block(int(1, U32));
    assert_eq!(
        mbar_refusal(&kernel(mbar(arrive(), one()), unclustered())),
        "an operation on other blocks in a launch that does not name clusters"
    );
    assert_eq!(
        mbar_refusal(&kernel(
            mbar(arrive(), MbarClusterTarget::Mask(int(3, U64))),
            clustered()
        )),
        "a multicast mask that is not U32"
    );
    assert_eq!(
        mbar_refusal(&kernel(
            mbar(
                MbarClusterOp::ExpectTx {
                    bytes: int(16, U64)
                },
                one()
            ),
            clustered()
        )),
        "a transaction count that is not U32"
    );
    let narrow = Stmt::MbarCluster {
        bar: at(2),
        op: arrive(),
        target: one(),
    };
    assert!(mbar_refusal(&kernel(narrow, clustered())).contains("not 64 bits"));
}

#[test]
fn the_multicast_copy_is_admitted_in_both_widths() {
    for mask32 in [false, true] {
        let k = kernel(copy(int(3, U32), mask32), clustered());
        assert_eq!(check_kernel(&k), Ok(()), "mask32 {mask32}");
    }
}

#[test]
fn the_multicast_copy_refuses_what_it_cannot_spell() {
    assert_eq!(
        check_kernel(&kernel(copy(int(3, U32), false), unclustered())),
        Err(KernelError::BulkCopyUnsupported {
            what: "a multicast copy in a launch that does not name clusters"
        })
    );
    assert_eq!(
        check_kernel(&kernel(copy(int(3, U64), false), clustered())),
        Err(KernelError::BulkCopyUnsupported {
            what: "a multicast mask that is not U32"
        })
    );
}

#[test]
fn the_interpreter_refuses_both_by_name() {
    let arrive = mbar(
        MbarClusterOp::Arrive { tx: None },
        MbarClusterTarget::Block(int(1, U32)),
    );
    for (st, name) in [
        (arrive, "MbarCluster"),
        (copy(int(3, U32), false), "CopyBulkMulticast"),
    ] {
        let mut args = [KernelArg::Buffer(TypedBuffer::new(
            F32,
            vec![4],
            vec![1],
            vec![0; 16],
        ))];
        let err = run_launch(&kernel(st, clustered()), &mut args)
            .expect_err("the interpreter must refuse");
        assert!(
            matches!(err, KernelTrap::Unsupported(why) if why.contains(name)),
            "{err:?}"
        );
    }
}
