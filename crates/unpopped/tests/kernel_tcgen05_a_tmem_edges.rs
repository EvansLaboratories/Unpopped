// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`tcgen05.mma` with `A` in tensor memory** (ROADMAP U7), round 30: the refusals whose message names the tensor-memory rule
//! itself (the general checks that follow say something similar), an FP8 input, a column that is not an integer, a plain A that is
//! not shared, and an allocation whose extent is a launch parameter. Only an NVIDIA emitter
//! prints the statement, so there is no result to compare. The `.ws` forms are not built (ROADMAP U117).

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, KernelError, KernelFn, OperandLayout, Place, Stmt, Tcgen05ATmem, Tcgen05BlockScale,
    Tcgen05ScaleKind, check_kernel,
};
use unpopped_vocab::ElementKind::{self, Bf16, F32, U32};

fn u(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, U32)
}

fn at(alloc: u32) -> Place {
    Place::Alloc { alloc, index: u(0) }
}

fn decl(name: &str, space: MemorySpace, elem: ElementKind, len: u32) -> AllocDecl {
    AllocDecl::new(name, space, elem, Extent::Static(len))
}

/// A `tcgen05.mma` with `A` from the `U32` tensor allocation 0 (128 lanes, 8 columns), `B` in `Shared` (1), `D` in
/// tensor memory (2), issued by thread 0.
fn product(ab: ElementKind) -> KernelFn {
    let thread0 = ScalarExpr::Binary(
        BinaryOp::CmpEq,
        Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))),
        Box::new(u(0)),
    );
    KernelFn::new(
        "a_tmem",
        F32,
        vec![],
        vec![],
        Block(vec![Stmt::If {
            cond: thread0,
            then: Block(vec![Stmt::Tcgen05Mma {
                n: 8,
                ab,
                acc: F32,
                a: at(0),
                b: at(1),
                d: 2,
                d_col: u(0),
                scale_d: u(0),
                a_layout: OperandLayout::RowMajor,
                b_layout: OperandLayout::RowMajor,
                m: 128,
                d_lane: 0,
                b_ty: None,
                negate_a: false,
                negate_b: false,
                disable_output_lane: [0; 4],
                block_scale: None,
                a_tmem: Some(Tcgen05ATmem {
                    alloc: 0,
                    col: u(0),
                }),
                collector_a: None,
            }]),
            els: Block(vec![]),
        }]),
    )
    .with_launch(LaunchShape::new([128, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
    .with_allocs(vec![
        decl("a", MemorySpace::Tensor, U32, 128 * 8),
        decl("b", MemorySpace::Shared, ab, 8 * 16),
        decl("d", MemorySpace::Tensor, F32, 128 * 8),
    ])
}

fn statement(k: &mut KernelFn) -> &mut Stmt {
    let Some(Stmt::If { then, .. }) = k.body.0.last_mut() else {
        panic!("the product is inside thread 0's `if`");
    };
    &mut then.0[0]
}

fn refusal(k: &KernelFn) -> &'static str {
    match check_kernel(k) {
        Err(KernelError::Tcgen05Unsupported { what }) => what,
        other => panic!("want a tcgen05 refusal, got {other:?}"),
    }
}

fn mma(k: &mut KernelFn) -> &mut Stmt {
    statement(k)
}

#[test]
fn an_fp8_input_is_not_a_tensor_memory_a() {
    let mut k = product(ElementKind::Fp8E4M3FN);
    k.allocs[1].elem = ElementKind::Fp8E4M3FN;
    assert!(refusal(&k).contains("f16 or bf16"), "{}", refusal(&k));
}

#[test]
fn the_m_and_scale_refusals_name_the_tensor_memory_rule() {
    let mut lane = product(Bf16);
    let Stmt::Tcgen05Mma { d_lane, .. } = mma(&mut lane) else {
        panic!("the product");
    };
    *d_lane = 16;
    assert!(refusal(&lane).contains("tensor-memory A with an m"));

    let mut scaled = product(Bf16);
    let Stmt::Tcgen05Mma { block_scale, .. } = mma(&mut scaled) else {
        panic!("the product");
    };
    *block_scale = Some(Tcgen05BlockScale {
        kind: Tcgen05ScaleKind::Mxf8f6f4,
        vec: 1,
        scale_ty: ElementKind::F8E8M0,
        sfa: 0,
        sfa_col: u(0),
        sfa_id: 0,
        sfb: 0,
        sfb_col: u(0),
        sfb_id: 0,
        k: 32,
        sfa_128_lane: false,
    });
    assert!(refusal(&scaled).contains("tensor-memory A in a block-scaled"));
}

#[test]
fn a_column_that_is_not_an_integer_is_refused() {
    let mut k = product(Bf16);
    let Stmt::Tcgen05Mma { a_tmem, .. } = mma(&mut k) else {
        panic!("the product");
    };
    a_tmem.as_mut().expect("tmem A").col = ScalarExpr::Const(1.0);
    assert!(refusal(&k).contains("not an integer"), "{}", refusal(&k));
}

#[test]
fn a_plain_a_in_tensor_memory_is_not_a_shared_tile() {
    let mut k = product(Bf16);
    let Stmt::Tcgen05Mma { a_tmem, .. } = mma(&mut k) else {
        panic!("the product");
    };
    *a_tmem = None;
    assert!(
        refusal(&k).contains("A tile that is not a Shared place"),
        "{}",
        refusal(&k)
    );
}

#[test]
fn a_launch_sized_tensor_allocation_is_refused_before_any_column_bound() {
    let mut k = product(Bf16);
    k.allocs[0].extent = Extent::Param(0);
    assert!(matches!(
        check_kernel(&k),
        Err(KernelError::AllocExtent { alloc: 0 })
    ));
}
