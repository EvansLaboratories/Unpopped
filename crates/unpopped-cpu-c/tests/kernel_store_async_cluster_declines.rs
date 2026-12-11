// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::StoreAsyncCluster` and `Stmt::AsyncCopyArrive` (ROADMAP U92) are declined by name by `unpopped-cpu-c`: only
//! an NVIDIA emitter lowers them.

use unpopped::backend::Backend;
use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, KernelFn, Place, Stmt, check_kernel};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind::{F32, U32, U64};

#[test]
fn it_is_declined_by_name() {
    let zero = || ScalarExpr::ConstInt(0, U32);
    let st = Stmt::StoreAsyncCluster {
        dst: Place::ClusterPeer {
            alloc: 1,
            block: zero(),
            index: zero(),
        },
        value: ScalarExpr::Const(1.0),
        op: None,
        bar: Place::Alloc {
            alloc: 0,
            index: zero(),
        },
    };
    let k = KernelFn::new("store_async", F32, vec![], vec![], Block(vec![st]))
        .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]).with_cluster([1, 1, 1]))
        .with_allocs(vec![
            AllocDecl::new("bar", MemorySpace::Shared, U64, Extent::Static(1)),
            AllocDecl::new("slot", MemorySpace::Shared, F32, Extent::Static(4)),
        ]);
    assert_eq!(check_kernel(&k), Ok(()));
    let err = CpuC.lower_kernel(&k).expect_err("cpu-c must decline");
    let why = format!("{err:?}");
    assert!(why.contains("StoreAsyncCluster"), "{why}");
}

#[test]
fn a_copy_arrival_is_declined_by_name() {
    let st = Stmt::AsyncCopyArrive {
        bar: Place::Alloc {
            alloc: 0,
            index: ScalarExpr::ConstInt(0, U32),
        },
        noinc: false,
    };
    let k = KernelFn::new("copy_arrive", F32, vec![], vec![], Block(vec![st]))
        .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
        .with_allocs(vec![AllocDecl::new(
            "bar",
            MemorySpace::Shared,
            U64,
            Extent::Static(1),
        )]);
    assert_eq!(check_kernel(&k), Ok(()));
    let err = CpuC.lower_kernel(&k).expect_err("cpu-c must decline");
    let why = format!("{err:?}");
    assert!(why.contains("AsyncCopyArrive"), "{why}");
}
