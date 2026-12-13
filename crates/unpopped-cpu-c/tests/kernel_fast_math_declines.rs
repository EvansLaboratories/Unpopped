// SPDX-License-Identifier: MIT OR Apache-2.0
//! The CPU C emitter refuses a fast-math function by name.

use unpopped::backend::Backend;
use unpopped::exec::LaunchShape;
use unpopped::kernel::{Block, KernelFn};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind::F32;

#[test]
fn a_fast_math_function_is_refused_by_name() {
    let k = KernelFn::new("fast", F32, vec![], vec![], Block(vec![]))
        .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    CpuC.lower_kernel(&k).expect("the plain function lowers");
    let err = CpuC
        .lower_kernel(&k.with_fast_math())
        .expect_err("fast math is refused");
    assert!(err.to_string().contains("KernelFn::fast_math"), "{err}");
}
