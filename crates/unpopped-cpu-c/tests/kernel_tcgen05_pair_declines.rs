// SPDX-License-Identifier: MIT OR Apache-2.0
//! The two-block `tcgen05.mma` (`Stmt::Tcgen05MmaPair`, ROADMAP U85) is declined by name by `unpopped-cpu-c`: only an
//! NVIDIA emitter lowers it.

use unpopped::backend::Backend;
use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{Block, KernelFn, OperandLayout, Place, Stmt, check_kernel};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind;

fn u(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, ElementKind::U32)
}

fn at(alloc: u32) -> Place {
    Place::Alloc { alloc, index: u(0) }
}

/// The two-block product at `rows x cols` inside thread 0's `if`, over `allocs` (`A`, `B`, tensor memory), in a launch
/// of 128 threads and two-block clusters.
fn product(rows: u32, cols: u32, input: ElementKind, allocs: Vec<AllocDecl>) -> KernelFn {
    let thread0 = ScalarExpr::Binary(
        BinaryOp::CmpEq,
        Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))),
        Box::new(u(0)),
    );
    KernelFn::new(
        "pair",
        ElementKind::F32,
        vec![],
        vec![],
        Block(vec![Stmt::If {
            cond: thread0,
            then: Block(vec![Stmt::Tcgen05MmaPair {
                n: cols,
                m: rows,
                ab: input,
                b_ty: None,
                acc: ElementKind::F32,
                a: at(0),
                b: at(1),
                d: 2,
                d_col: u(0),
                scale_d: u(0),
                a_layout: OperandLayout::RowMajor,
                b_layout: OperandLayout::RowMajor,
                negate_a: false,
                negate_b: false,
                a_tmem: None,
                block_scale: None,
                disable_output_lane: [0; 8],
            }]),
            els: Block(vec![]),
        }]),
    )
    .with_launch(
        LaunchShape::new([128, 1, 1], [2, 1, 1])
            .with_subgroup(32, 32)
            .with_cluster([2, 1, 1]),
    )
    .with_allocs(allocs)
}

fn decl(name: &str, space: MemorySpace, elem: ElementKind, len: u32) -> AllocDecl {
    AllocDecl::new(name, space, elem, Extent::Static(len))
}

#[test]
fn the_two_block_product_is_declined_by_name() {
    use ElementKind::{Bf16, F32};
    let k = product(
        128,
        16,
        Bf16,
        vec![
            decl("a", MemorySpace::Shared, Bf16, 64 * 16),
            decl("b", MemorySpace::Shared, Bf16, 8 * 16),
            decl("tmem", MemorySpace::Tensor, F32, 128 * 8),
        ],
    );
    assert_eq!(
        check_kernel(&k),
        Ok(()),
        "the kernel is valid; only the target declines it"
    );
    let err = CpuC.lower_kernel(&k).expect_err("cpu-c must decline");
    let why = format!("{err:?}");
    assert!(why.contains("Tcgen05MmaPair"), "{why}");
}
