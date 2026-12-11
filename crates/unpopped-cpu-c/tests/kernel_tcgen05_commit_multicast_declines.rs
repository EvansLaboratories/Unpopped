// SPDX-License-Identifier: MIT OR Apache-2.0
//! The multicast `tcgen05.commit` (`Stmt::Tcgen05CommitMulticast`, ROADMAP U95) is declined by name by
//! `unpopped-cpu-c`: only an NVIDIA emitter lowers it.

use unpopped::backend::Backend;
use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, KernelFn, Place, Stmt, check_kernel};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind::{F32, U32, U64};

#[test]
fn the_multicast_commit_is_declined_by_name() {
    let k = KernelFn::new(
        "commit_multicast",
        F32,
        vec![],
        vec![],
        Block(vec![Stmt::Tcgen05CommitMulticast {
            bar: Place::Alloc {
                alloc: 0,
                index: ScalarExpr::ConstInt(0, U32),
            },
            cta_mask: ScalarExpr::ConstInt(1, U32),
            mask32: false,
        }]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]).with_cluster([1, 1, 1]))
    .with_allocs(vec![AllocDecl::new(
        "bar",
        MemorySpace::Shared,
        U64,
        Extent::Static(1),
    )]);
    assert_eq!(
        check_kernel(&k),
        Ok(()),
        "the kernel is valid; only the target declines it"
    );
    let err = CpuC.lower_kernel(&k).expect_err("cpu-c must decline");
    let why = format!("{err:?}");
    assert!(why.contains("Tcgen05CommitMulticast"), "{why}");
}
