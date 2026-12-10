// SPDX-License-Identifier: MIT OR Apache-2.0
//! `tcgen05.cp` (`Stmt::Tcgen05Cp`, ROADMAP U86) is declined by name by `unpopped-cpu-c`: only an NVIDIA emitter lowers
//! it.

use unpopped::backend::Backend;
use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, KernelFn, Major, OperandLayout, Place, Stmt, Swizzle, Tcgen05CpShape, check_kernel,
};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind::{F32, U32};

#[test]
fn the_copy_into_tensor_memory_is_declined_by_name() {
    let zero = || ScalarExpr::ConstInt(0, U32);
    let k = KernelFn::new(
        "cp",
        F32,
        vec![],
        vec![],
        Block(vec![Stmt::Tcgen05Cp {
            shape: Tcgen05CpShape::L128B128,
            unpack: None,
            src: Place::Alloc {
                alloc: 0,
                index: zero(),
            },
            layout: OperandLayout::Canonical {
                major: Major::K,
                swizzle: Swizzle::None,
                lbo: Some(16),
                sbo: 128,
            },
            d: 1,
            d_col: zero(),
            two_block: false,
        }]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
    .with_allocs(vec![
        AllocDecl::new("source", MemorySpace::Shared, F32, Extent::Static(512)),
        AllocDecl::new("tmem", MemorySpace::Tensor, F32, Extent::Static(128 * 32)),
    ]);
    assert_eq!(
        check_kernel(&k),
        Ok(()),
        "the kernel is valid; only the target declines it"
    );
    let err = CpuC.lower_kernel(&k).expect_err("cpu-c must decline");
    let why = format!("{err:?}");
    assert!(why.contains("Tcgen05Cp"), "{why}");
}
