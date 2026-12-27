// SPDX-License-Identifier: MIT OR Apache-2.0
//! The `.v2`, `.v4` and `.b128` forms of the store into another block's shared memory (`Stmt::StoreAsyncCluster` with a
//! packed value; ROADMAP U92). The shapes are those of PTX ISA 9.5 9.7.10.12: `.v2` takes 32- and 64-bit types, `.v4`
//! takes 32-bit types, `.b128` is 128 bits of any type, and the combine forms (`red.async`) have no vector form. Each
//! admitted shape sits beside the shape that breaks the rule. Only an NVIDIA emitter lowers it, so the interpreter refuses
//! it by name.

use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{AtomicOp, Block, KernelFn, Place, Stmt, check_kernel};
use unpopped::oracle::kernel_eval::KernelTrap;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, Bf16, F16, F32, F64, I8, I32, U8, U32, U64};

fn at(alloc: u32) -> Place {
    Place::Alloc {
        alloc,
        index: ScalarExpr::ConstInt(0, U32),
    }
}

fn peer() -> Place {
    Place::ClusterPeer {
        alloc: 0,
        block: ScalarExpr::ConstInt(1, U32),
        index: ScalarExpr::ConstInt(0, U32),
    }
}

fn lane(t: ElementKind) -> ScalarExpr {
    match t {
        F16 | Bf16 | F32 | F64 => ScalarExpr::Cast(
            Box::new(ScalarExpr::Const(1.0)),
            unpopped::ir::CastSpec {
                to: t,
                round: unpopped::ir::RoundMode::NearestEven,
                sat: unpopped::ir::Saturation::Wrap,
            },
        ),
        _ => ScalarExpr::ConstInt(1, t),
    }
}

fn packed(t: ElementKind, lanes: usize) -> ScalarExpr {
    ScalarExpr::Pack((0..lanes).map(|_| lane(t)).collect())
}

fn kernel(t: ElementKind, value: ScalarExpr, op: Option<AtomicOp>) -> KernelFn {
    let st = Stmt::StoreAsyncCluster {
        dst: peer(),
        value,
        op,
        bar: at(1),
    };
    KernelFn::new("store_async_vec", F32, vec![], vec![], Block(vec![st]))
        .with_launch(LaunchShape::new([1, 1, 1], [2, 1, 1]).with_cluster([2, 1, 1]))
        .with_allocs(vec![
            AllocDecl::new("slot", MemorySpace::Shared, t, Extent::Static(32)),
            AllocDecl::new("bar", MemorySpace::Shared, U64, Extent::Static(1)),
        ])
}

fn admitted(t: ElementKind, lanes: usize) -> bool {
    check_kernel(&kernel(t, packed(t, lanes), None)).is_ok()
}

#[test]
fn v2_takes_32_and_64_bit_types() {
    for t in [U32, I32, F32, U64, F64] {
        assert!(admitted(t, 2), "{t:?} x2");
    }
}

#[test]
fn v4_takes_32_bit_types_only() {
    for t in [U32, I32, F32] {
        assert!(admitted(t, 4), "{t:?} x4");
    }
    // four 64-bit lanes are 256 bits, no PTX form
    assert!(!admitted(U64, 4));
    assert!(!admitted(F64, 4));
}

#[test]
fn a_128_bit_store_takes_any_type() {
    for (t, lanes) in [(F16, 8), (Bf16, 8), (U8, 16), (I8, 16), (U32, 4), (U64, 2)] {
        assert!(admitted(t, lanes), "{t:?} x{lanes}");
    }
    // 64 bits of narrow lanes is neither a .v2 of 32/64-bit types nor 128 bits
    assert!(!admitted(F16, 4));
    assert!(!admitted(U8, 8));
    assert!(!admitted(F16, 2));
}

#[test]
fn a_combine_has_no_vector_form() {
    for op in [AtomicOp::Add, AtomicOp::Min, AtomicOp::Max] {
        let k = kernel(U32, packed(U32, 2), Some(op));
        let err = format!("{:?}", check_kernel(&k).expect_err("refused"));
        assert!(
            err.contains("red.async has no vector form"),
            "{op:?}: {err}"
        );
    }
    // control: the same combine on one element is admitted
    assert!(check_kernel(&kernel(U32, lane(U32), Some(AtomicOp::Add))).is_ok());
}

#[test]
fn the_lane_type_is_the_destinations() {
    // a packed value of another element type than the destination's is a type mismatch, not a quiet reinterpretation
    let k = kernel(F32, packed(U32, 4), None);
    assert!(check_kernel(&k).is_err());
}

#[test]
fn the_interpreter_refuses_a_vector_store_by_name() {
    let k = kernel(U32, packed(U32, 4), None);
    assert_eq!(check_kernel(&k), Ok(()));
    match run_launch(&k, &mut []) {
        Err(KernelTrap::Unsupported(why)) => assert!(why.contains("StoreAsyncCluster"), "{why}"),
        other => panic!("want a refusal by name, got {other:?}"),
    }
}
