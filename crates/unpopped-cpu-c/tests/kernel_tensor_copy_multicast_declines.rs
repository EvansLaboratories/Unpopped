// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::CopyTensorMulticast` is declined by name by `unpopped-cpu-c`: only an NVIDIA emitter lowers it.

use unpopped::backend::Backend;
use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, Param, Place, Stmt, check_kernel};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind::{F32, U32, U64};

fn zero() -> ScalarExpr {
    ScalarExpr::ConstInt(0, U32)
}

fn at(alloc: u32) -> Place {
    Place::Alloc {
        alloc,
        index: zero(),
    }
}

#[test]
fn it_is_declined_by_name() {
    let copy = Stmt::CopyTensorMulticast {
        dst: at(1),
        src: 0,
        map: Place::Logical {
            buffer: 1,
            coords: vec![zero()],
        },
        coords: vec![zero()],
        bar: at(0),
        im2col_offsets: vec![],
        l2: None,
        cta_mask: ScalarExpr::ConstInt(1, U32),
        mask32: false,
    };
    let k = KernelFn::new(
        "tensor_multicast",
        F32,
        vec![
            Param::buffer("src", F32, BufferRole::Read, Some(1)),
            Param::buffer("map", U64, BufferRole::Read, Some(1)),
        ],
        vec![],
        Block(vec![copy]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]).with_cluster([1, 1, 1]))
    .with_allocs(vec![
        AllocDecl::new("bar", MemorySpace::Shared, U64, Extent::Static(1)),
        AllocDecl::new("tile", MemorySpace::Shared, F32, Extent::Static(4)),
    ]);
    assert_eq!(check_kernel(&k), Ok(()), "it is valid");
    let err = CpuC.lower_kernel(&k).expect_err("cpu-c must decline");
    let why = format!("{err:?}");
    assert!(why.contains("CopyTensorMulticast"), "{why}");
}
