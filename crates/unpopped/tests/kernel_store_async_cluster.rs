// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A store into another block's memory that completes on that block's `mbarrier`** (`Stmt::StoreAsyncCluster`), and
//! the arrival that follows a thread's asynchronous copies (`Stmt::AsyncCopyArrive`); ROADMAP U92: the checker's rules,
//! each with the form that breaks it beside one that is admitted, and the interpreter's refusal by name. Only an NVIDIA
//! emitter lowers them, so there is no result to compare.

use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{AtomicOp, Block, KernelError, KernelFn, Place, Stmt, check_kernel};
use unpopped::oracle::kernel_eval::KernelTrap;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, Bf16, F16, F32, F64, I32, I64, U32, U64};

fn int(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, U32)
}

fn value(t: ElementKind) -> ScalarExpr {
    match t {
        F16 | Bf16 | F32 | F64 => ScalarExpr::Cast(
            Box::new(ScalarExpr::Const(1.0)),
            CastSpec {
                to: t,
                round: RoundMode::NearestEven,
                sat: Saturation::Wrap,
            },
        ),
        _ => ScalarExpr::ConstInt(1, t),
    }
}

fn at(alloc: u32) -> Place {
    Place::Alloc {
        alloc,
        index: int(0),
    }
}

fn peer_block() -> Place {
    Place::ClusterPeer {
        alloc: 0,
        block: int(1),
        index: int(0),
    }
}

fn clustered() -> LaunchShape {
    LaunchShape::new([1, 1, 1], [2, 1, 1]).with_cluster([2, 1, 1])
}

/// `st` over a `Shared` array (0) of element type `t` and an `mbarrier` word (1).
fn kernel(st: Stmt, t: ElementKind, launch: LaunchShape) -> KernelFn {
    KernelFn::new("store_async", F32, vec![], vec![], Block(vec![st]))
        .with_launch(launch)
        .with_allocs(vec![
            AllocDecl::new("slot", MemorySpace::Shared, t, Extent::Static(4)),
            AllocDecl::new("bar", MemorySpace::Shared, U64, Extent::Static(1)),
        ])
}

fn store(dst: Place, t: ElementKind, op: Option<AtomicOp>, bar: Place) -> Stmt {
    Stmt::StoreAsyncCluster {
        dst,
        value: value(t),
        op,
        bar,
    }
}

const TYPES: [ElementKind; 8] = [U32, I32, U64, I64, F16, Bf16, F32, F64];
const OPS: [AtomicOp; 9] = [
    AtomicOp::Add,
    AtomicOp::Min,
    AtomicOp::Max,
    AtomicOp::Inc,
    AtomicOp::Dec,
    AtomicOp::And,
    AtomicOp::Or,
    AtomicOp::Xor,
    AtomicOp::Exchange,
];

/// The types PTX ISA 9.5 9.7.15.7 lists for `op` into another block.
fn reduction_types(op: AtomicOp) -> &'static [ElementKind] {
    match op {
        AtomicOp::Add => &[U32, I32, U64],
        AtomicOp::Min | AtomicOp::Max | AtomicOp::And | AtomicOp::Or | AtomicOp::Xor => &[U32, I32],
        AtomicOp::Inc | AtomicOp::Dec => &[U32],
        _ => &[],
    }
}

#[test]
fn a_plain_store_takes_32_and_64_bit_elements() {
    for t in TYPES {
        let k = kernel(store(peer_block(), t, None, at(1)), t, clustered());
        let narrow = matches!(t, F16 | Bf16);
        assert_eq!(check_kernel(&k).is_err(), narrow, "{t:?}");
    }
}

#[test]
fn a_reduction_takes_the_listed_types_only() {
    for op in OPS {
        for t in TYPES {
            let k = kernel(store(peer_block(), t, Some(op), at(1)), t, clustered());
            let listed = reduction_types(op).contains(&t);
            assert_eq!(check_kernel(&k).is_ok(), listed, "{op:?} {t:?}");
        }
    }
}

fn refusal(k: &KernelFn) -> String {
    format!("{:?}", check_kernel(k).expect_err("must be refused"))
}

#[test]
fn each_operand_rule_has_a_form_that_breaks_it() {
    let good = kernel(store(peer_block(), F32, None, at(1)), F32, clustered());
    assert_eq!(check_kernel(&good), Ok(()));

    let own = kernel(store(at(0), F32, None, at(1)), F32, clustered());
    assert!(refusal(&own).contains("not a ClusterPeer place"));

    let unclustered = LaunchShape::new([1, 1, 1], [2, 1, 1]);
    let k = kernel(store(peer_block(), F32, None, at(1)), F32, unclustered);
    assert!(check_kernel(&k).is_err());

    let mistyped = kernel(store(peer_block(), U32, None, at(1)), F32, clustered());
    assert!(matches!(
        check_kernel(&mistyped),
        Err(KernelError::TypeMismatch { .. })
    ));

    // the barrier word is 64 bits; the F32 array is not
    let bad_bar = kernel(store(peer_block(), F32, None, at(0)), F32, clustered());
    assert!(refusal(&bad_bar).contains("not 64 bits"));

    let peer_bar = kernel(
        store(peer_block(), F32, None, peer_block()),
        F32,
        clustered(),
    );
    assert!(refusal(&peer_bar).contains("not a Shared allocation place"));
}

#[test]
fn the_interpreter_refuses_it_by_name() {
    for op in [None, Some(AtomicOp::Add)] {
        let k = kernel(store(peer_block(), U32, op, at(1)), U32, clustered());
        assert_eq!(check_kernel(&k), Ok(()));
        match run_launch(&k, &mut []) {
            Err(KernelTrap::Unsupported(why)) => {
                assert!(why.contains("StoreAsyncCluster"), "{why}")
            }
            other => panic!("want a refusal by name, got {other:?}"),
        }
    }
}

#[test]
fn a_copy_arrival_names_this_blocks_own_barrier() {
    for noinc in [false, true] {
        let arrive = |bar| Stmt::AsyncCopyArrive { bar, noinc };
        let own = kernel(arrive(at(1)), F32, clustered());
        assert_eq!(check_kernel(&own), Ok(()));
        // another block's barrier, and a word that is not 64 bits
        let peer = kernel(arrive(peer_block()), F32, clustered());
        assert!(refusal(&peer).contains("not a Shared allocation place"));
        let narrow = kernel(arrive(at(0)), F32, clustered());
        assert!(refusal(&narrow).contains("not 64 bits"));
        match run_launch(&own, &mut []) {
            Err(KernelTrap::Unsupported(why)) => assert!(why.contains("AsyncCopyArrive"), "{why}"),
            other => panic!("want a refusal by name, got {other:?}"),
        }
    }
}
