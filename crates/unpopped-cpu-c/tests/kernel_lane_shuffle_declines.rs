// SPDX-License-Identifier: MIT OR Apache-2.0
//! The CPU C emitter refuses a `LaneShuffle` by name.

use unpopped::backend::Backend;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, KernelFn, LocalDecl, Stmt};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind::I32;

#[test]
fn a_lane_shuffle_is_refused_by_name() {
    let kernel = KernelFn::new(
        "swap",
        I32,
        vec![],
        vec![LocalDecl::scalar(I32); 2],
        Block(vec![Stmt::LaneShuffle {
            values: vec![ScalarExpr::ConstInt(1, I32), ScalarExpr::ConstInt(2, I32)],
            lanes: vec![1, 0],
            results: vec![0, 1],
        }]),
    );
    let err = CpuC.lower_kernel(&kernel).expect_err("refused");
    assert!(err.to_string().contains("LaneShuffle"), "{err}");
}
