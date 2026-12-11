// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::CopyBulkReduce` and `Stmt::CopyBulkCluster` (ROADMAP U94) are declined by name by `unpopped-cpu-c`: only an
//! NVIDIA emitter lowers them.

use unpopped::backend::Backend;
use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{AtomicOp, Block, BufferRole, KernelFn, Param, Place, Stmt, check_kernel};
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
    let reduce = Stmt::CopyBulkReduce {
        dst: Place::Logical {
            buffer: 0,
            coords: vec![zero()],
        },
        src: at(1),
        elems: 4,
        op: AtomicOp::Add,
    };
    let cluster = Stmt::CopyBulkCluster {
        dst: Place::ClusterPeer {
            alloc: 1,
            block: zero(),
            index: zero(),
        },
        src: at(1),
        elems: 4,
        op: None,
        bar: at(0),
    };
    for (st, name) in [(reduce, "CopyBulkReduce"), (cluster, "CopyBulkCluster")] {
        let k = KernelFn::new(
            "bulk_peer",
            F32,
            vec![Param::buffer("dst", F32, BufferRole::ReadWrite, Some(1))],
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
