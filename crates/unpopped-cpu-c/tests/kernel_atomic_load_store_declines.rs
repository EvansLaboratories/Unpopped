// SPDX-License-Identifier: MIT OR Apache-2.0
//! An atomic load or store with a memory order is lowered only by an NVIDIA emitter: cpu_c declines each by name, and the
//! same kernel with a plain store (the control) lowers.

use unpopped::backend::Backend;
use unpopped::exec::{LaunchShape, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, MemoryOrder, Param, Place, Stmt, check_kernel,
};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;

fn kernel(st: Stmt) -> KernelFn {
    KernelFn::new(
        "ordered",
        U32,
        vec![Param::buffer("b", U32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(U32)],
        Block(vec![st]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

#[test]
fn ordered_accesses_decline_by_name_and_a_plain_store_lowers() {
    let at = || Place::Logical {
        buffer: 0,
        coords: vec![ScalarExpr::ConstInt(0, U32)],
    };
    let one = || ScalarExpr::ConstInt(1, U32);
    let load = Stmt::AtomicLoad {
        local: 0,
        place: at(),
        order: MemoryOrder::Acquire,
        scope: Scope::Device,
    };
    let store = Stmt::AtomicStore {
        place: at(),
        value: one(),
        order: MemoryOrder::Release,
        scope: Scope::Device,
    };
    for (name, st) in [("AtomicLoad", load), ("AtomicStore", store)] {
        let k = kernel(st);
        assert_eq!(check_kernel(&k), Ok(()));
        let err = CpuC
            .lower_kernel(&k)
            .expect_err("an ordered access is not lowered");
        assert!(format!("{err:?}").contains(name), "{err:?}");
    }
    let plain = Stmt::Store {
        place: at(),
        value: one(),
    };
    assert!(CpuC.lower_kernel(&kernel(plain)).is_ok());
}
