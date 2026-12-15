// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The serial C ignores `Stmt::PrefetchBulk`**: it is a cache hint, and the serial C has no cache to fill. The kernel
//! lowers, and lowers to the same text as the kernel without it.

use unpopped::backend::Backend;
use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, Param, Place, Stmt};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind::U32;

fn kernel(body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "prefetch",
        U32,
        vec![
            Param::buffer("src", U32, BufferRole::Read, Some(1)),
            Param::buffer("out", U32, BufferRole::ReadWrite, Some(1)),
        ],
        vec![],
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

#[test]
fn a_bulk_prefetch_lowers_to_what_the_kernel_without_it_lowers_to() {
    let prefetch = Stmt::PrefetchBulk {
        src: Place::Logical {
            buffer: 0,
            coords: vec![ScalarExpr::ConstInt(0, U32)],
        },
        elems: 4,
    };
    let store = Stmt::Store {
        place: Place::Logical {
            buffer: 1,
            coords: vec![ScalarExpr::ConstInt(0, U32)],
        },
        value: ScalarExpr::ConstInt(7, U32),
    };
    let with = CpuC
        .lower_kernel(&kernel(vec![prefetch, store.clone()]))
        .expect("lowers");
    let without = CpuC.lower_kernel(&kernel(vec![store])).expect("lowers");
    assert_eq!(format!("{with:?}"), format!("{without:?}"));
}
