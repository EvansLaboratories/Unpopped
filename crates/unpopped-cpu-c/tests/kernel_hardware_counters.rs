// SPDX-License-Identifier: MIT OR Apache-2.0
//! The C emitter refuses `Stmt::ReadCounter` by name: only an NVIDIA emitter lowers it.

use unpopped::backend::Backend;
use unpopped::exec::LaunchShape;
use unpopped::kernel::{Block, HardwareCounter, KernelFn, LocalDecl, Stmt, check_kernel};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind;

#[test]
fn a_counter_read_is_refused_by_name() {
    let k = KernelFn::new(
        "counter",
        ElementKind::U32,
        vec![],
        vec![LocalDecl::scalar(ElementKind::U32)],
        Block(vec![Stmt::ReadCounter {
            counter: HardwareCounter::SmId,
            result: 0,
        }]),
    )
    .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]));
    assert_eq!(check_kernel(&k), Ok(()));
    let refused = CpuC.lower_kernel(&k).expect_err("a counter read");
    assert!(
        format!("{refused:?}").contains("Stmt::ReadCounter"),
        "{refused:?}"
    );
}
