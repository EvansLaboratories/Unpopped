// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::MbarCluster` and `Stmt::CopyBulkMulticast` (ROADMAP U93, U83) are declined by name by `unpopped-cpu-c`: only
//! an NVIDIA emitter lowers them.

use unpopped::backend::Backend;
use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelFn, MbarClusterOp, MbarClusterTarget, Param, Place, Stmt, check_kernel,
};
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
fn both_are_declined_by_name() {
    let arrive = Stmt::MbarCluster {
        bar: at(0),
        op: MbarClusterOp::Arrive { tx: None },
        target: MbarClusterTarget::Block(zero()),
    };
    let copy = Stmt::CopyBulkMulticast {
        dst: at(1),
        src: Place::Logical {
            buffer: 0,
            coords: vec![zero()],
        },
        elems: 4,
        bar: at(0),
        cta_mask: ScalarExpr::ConstInt(1, U32),
        mask32: false,
    };
    for (st, name) in [(arrive, "MbarCluster"), (copy, "CopyBulkMulticast")] {
        let k = KernelFn::new(
            "cluster_multicast",
            F32,
            vec![Param::buffer("src", F32, BufferRole::Read, Some(1))],
            vec![],
            Block(vec![st]),
        )
        .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]).with_cluster([1, 1, 1]))
        .with_allocs(vec![
            AllocDecl::new("bar", MemorySpace::Shared, U64, Extent::Static(1)),
            AllocDecl::new("tile", MemorySpace::Shared, F32, Extent::Static(4)),
        ]);
        assert_eq!(check_kernel(&k), Ok(()), "{name} is valid");
        let err = CpuC.lower_kernel(&k).expect_err("cpu-c must decline");
        let why = format!("{err:?}");
        assert!(why.contains(name), "{why}");
    }
}
