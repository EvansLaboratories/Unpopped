// SPDX-License-Identifier: MIT OR Apache-2.0
//! The C emitter refuses `Stmt::ActiveMask` by name: only an NVIDIA emitter lowers it, and nothing is printed in its place.

use unpopped::backend::Backend;
use unpopped::exec::LaunchShape;
use unpopped::kernel::{Block, KernelFn, LocalDecl, Stmt, check_kernel};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind;

#[test]
fn an_active_mask_read_is_refused_by_name() {
    let k = KernelFn::new(
        "active",
        ElementKind::U32,
        vec![],
        vec![LocalDecl::scalar(ElementKind::U32)],
        Block(vec![Stmt::ActiveMask { result: 0 }]),
    )
    .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]));
    assert_eq!(check_kernel(&k), Ok(()));
    let refused = CpuC.lower_kernel(&k).expect_err("an active-mask read");
    assert!(
        format!("{refused:?}").contains("Stmt::ActiveMask"),
        "{refused:?}"
    );
}
