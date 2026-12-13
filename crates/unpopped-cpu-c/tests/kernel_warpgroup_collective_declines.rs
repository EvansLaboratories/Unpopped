// SPDX-License-Identifier: MIT OR Apache-2.0
//! The CPU C emitter refuses a `Warpgroup` collective by name.

use unpopped::backend::Backend;
use unpopped::exec::{LaunchShape, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, CollectiveKind, KernelFn, LocalDecl, Stmt};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind::U32;

#[test]
fn a_warpgroup_broadcast_is_refused_by_name() {
    let kernel = |scope| {
        KernelFn::new(
            "warpgroup",
            U32,
            vec![],
            vec![LocalDecl::scalar(U32)],
            Block(vec![Stmt::Collective {
                kind: CollectiveKind::Broadcast {
                    lane: ScalarExpr::ConstInt(0, U32),
                },
                value: ScalarExpr::ConstInt(1, U32),
                result: 0,
                scope,
            }]),
        )
        .with_launch(LaunchShape::new([128, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
    };
    CpuC.lower_kernel(&kernel(Scope::Block))
        .expect("the block form lowers");
    let err = CpuC
        .lower_kernel(&kernel(Scope::Warpgroup))
        .expect_err("the warpgroup form is refused");
    assert!(err.to_string().contains("Warpgroup collective"), "{err}");
}
