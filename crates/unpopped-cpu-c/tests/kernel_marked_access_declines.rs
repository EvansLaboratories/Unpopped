// SPDX-License-Identifier: MIT OR Apache-2.0
//! A volatile or coherent access is lowered only by an NVIDIA emitter: cpu_c declines each by name, never as a plain
//! access, and the same kernel with a plain store (the control) lowers.

use unpopped::backend::Backend;
use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    AccessMark, Block, BufferRole, CacheOperator, KernelFn, L1Eviction, LocalDecl, Param, Place,
    Stmt, check_kernel,
};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;

fn kernel(st: Stmt) -> KernelFn {
    KernelFn::new(
        "marked",
        U32,
        vec![Param::buffer("b", U32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(U32)],
        Block(vec![st]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

#[test]
fn marked_accesses_decline_by_name_and_a_plain_store_lowers() {
    let at = || Place::Logical {
        buffer: 0,
        coords: vec![ScalarExpr::ConstInt(0, U32)],
    };
    let one = || ScalarExpr::ConstInt(1, U32);
    for mark in [
        AccessMark::Volatile,
        AccessMark::Coherent,
        AccessMark::Cache(CacheOperator::Global),
        AccessMark::Evict(L1Eviction::First),
    ] {
        let load = Stmt::MarkedLoad {
            local: 0,
            place: at(),
            mark,
        };
        let store = Stmt::MarkedStore {
            place: at(),
            value: one(),
            mark,
        };
        for (name, st) in [("MarkedLoad", load), ("MarkedStore", store)] {
            let k = kernel(st);
            assert_eq!(check_kernel(&k), Ok(()));
            let err = CpuC
                .lower_kernel(&k)
                .expect_err("a marked access is not lowered");
            assert!(format!("{err:?}").contains(name), "{mark:?}: {err:?}");
        }
    }
    let plain = Stmt::Store {
        place: at(),
        value: one(),
    };
    assert!(CpuC.lower_kernel(&kernel(plain)).is_ok());
}

#[test]
fn a_marked_masked_load_declines_by_name() {
    let st = Stmt::MarkedMaskedLoad {
        local: 0,
        place: Place::Logical {
            buffer: 0,
            coords: vec![ScalarExpr::ConstInt(0, U32)],
        },
        mask: ScalarExpr::ConstInt(1, U32),
        fill: ScalarExpr::ConstInt(0, U32),
        mark: AccessMark::Evict(L1Eviction::First),
    };
    let k = kernel(st);
    assert_eq!(check_kernel(&k), Ok(()));
    let err = CpuC
        .lower_kernel(&k)
        .expect_err("a marked masked load is not lowered");
    assert!(format!("{err:?}").contains("MarkedMaskedLoad"), "{err:?}");
}

#[test]
fn a_surface_store_declines_by_name() {
    let st = Stmt::SurfaceStore {
        buffer: 0,
        coords: vec![ScalarExpr::ConstInt(0, U32)],
        layer: None,
        value: vec![ScalarExpr::ConstInt(1, U32)],
        boundary: unpopped::kernel::SurfaceBoundary::Clamp,
    };
    let k = KernelFn::new(
        "surface",
        U32,
        vec![Param::buffer("img", U32, BufferRole::Write, Some(1))],
        vec![LocalDecl::scalar(U32)],
        Block(vec![st]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    assert_eq!(check_kernel(&k), Ok(()));
    let err = CpuC
        .lower_kernel(&k)
        .expect_err("a surface store is not lowered");
    assert!(format!("{err:?}").contains("SurfaceStore"), "{err:?}");
}

#[test]
fn an_atomic_with_an_l2_priority_declines_by_name() {
    use unpopped::exec::Scope;
    use unpopped::kernel::{AtomicOp, L2Eviction, MemoryOrder};
    let st = Stmt::AtomicRmwL2 {
        op: AtomicOp::Add,
        place: Place::Logical {
            buffer: 0,
            coords: vec![ScalarExpr::ConstInt(0, U32)],
        },
        value: ScalarExpr::ConstInt(1, U32),
        old: None,
        order: MemoryOrder::Relaxed,
        scope: Scope::Device,
        l2: L2Eviction::First.into(),
    };
    let k = kernel(st);
    assert_eq!(check_kernel(&k), Ok(()));
    let err = CpuC
        .lower_kernel(&k)
        .expect_err("an L2-hinted atomic is not lowered");
    assert!(format!("{err:?}").contains("AtomicRmwL2"), "{err:?}");
}

#[test]
fn an_asynchronous_release_declines_by_name() {
    use unpopped::exec::Scope;
    use unpopped::kernel::ReleaseAsyncKind;
    let st = Stmt::ReleaseAsyncGlobal {
        kind: ReleaseAsyncKind::Store,
        place: Place::Logical {
            buffer: 0,
            coords: vec![ScalarExpr::ConstInt(0, U32)],
        },
        value: vec![ScalarExpr::ConstInt(1, U32)],
        scope: Scope::Device,
    };
    let k = kernel(st);
    assert_eq!(check_kernel(&k), Ok(()));
    let err = CpuC
        .lower_kernel(&k)
        .expect_err("an asynchronous release is not lowered");
    assert!(format!("{err:?}").contains("ReleaseAsyncGlobal"), "{err:?}");
}
