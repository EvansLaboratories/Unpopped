// SPDX-License-Identifier: MIT OR Apache-2.0
//! `CollectiveKind::TransposeM8N8` is defined by the oracle; cpu_c declines it by name.

use unpopped::backend::Backend;
use unpopped::exec::{LaunchShape, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, CollectiveKind, KernelFn, LocalDecl, Param, Stmt, check_kernel,
};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind::U32;

fn kernel(kind: CollectiveKind) -> KernelFn {
    KernelFn::new(
        "transpose",
        U32,
        vec![Param::buffer("out", U32, BufferRole::Write, Some(1))],
        vec![LocalDecl::scalar(U32)],
        Block(vec![Stmt::Collective {
            kind,
            value: ScalarExpr::ConstInt(1, U32),
            result: 0,
            scope: Scope::Subgroup,
        }]),
    )
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]))
}

#[test]
fn it_declines_by_name_and_another_collective_lowers() {
    let k = kernel(CollectiveKind::TransposeM8N8);
    assert_eq!(check_kernel(&k), Ok(()));
    let err = CpuC.lower_kernel(&k).expect_err("cpu-c must decline");
    assert!(format!("{err:?}").contains("TransposeM8N8"), "{err:?}");
    assert!(CpuC.lower_kernel(&kernel(CollectiveKind::MatchAny)).is_ok());
}
