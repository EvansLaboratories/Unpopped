// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`tcgen05.mma` with `A` in tensor memory, and the `.collector::a` usage** (ROADMAP U7): the checker's rules, each with
//! the shape that breaks it beside one that is admitted, and the interpreter's refusal by name. Only an NVIDIA emitter
//! prints the statement, so there is no result to compare. The `.ws` forms are not built (ROADMAP U117).

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, KernelError, KernelFn, Major, OperandLayout, Place, Stmt, Swizzle, Tcgen05ATmem,
    Tcgen05BlockScale, Tcgen05CollectorOp, Tcgen05ScaleKind, check_kernel,
};
use unpopped::oracle::kernel_eval::KernelTrap;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, Bf16, F16, F32, U32};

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

#[test]
fn a_from_tensor_memory_is_admitted_for_f16_and_bf16() {
    for ab in [F16, Bf16] {
        check_kernel(&product(ab)).unwrap_or_else(|e| panic!("{ab:?}: {e:?}"));
    }
}

#[test]
fn every_collector_usage_is_admitted() {
    for op in [
        Tcgen05CollectorOp::Fill,
        Tcgen05CollectorOp::Use,
        Tcgen05CollectorOp::LastUse,
        Tcgen05CollectorOp::Discard,
    ] {
        let mut k = product(Bf16);
        let Stmt::Tcgen05Mma { collector_a, .. } = statement(&mut k) else {
            panic!("the product");
        };
        *collector_a = Some(op);
        check_kernel(&k).unwrap_or_else(|e| panic!("{op:?}: {e:?}"));
    }
}

#[test]
fn a_usage_without_tensor_memory_a_is_admitted() {
    let mut k = product(Bf16);
    k.allocs[0] = decl("a", MemorySpace::Shared, Bf16, 128 * 16);
    let Stmt::Tcgen05Mma {
        a_tmem,
        collector_a,
        ..
    } = statement(&mut k)
    else {
        panic!("the product");
    };
    (*a_tmem, *collector_a) = (None, Some(Tcgen05CollectorOp::LastUse));
    check_kernel(&k).expect("a shared A with a collector usage");
}

#[test]
fn the_forms_outside_the_dense_f16_one_block_shape_are_refused() {
    let mut m64 = product(Bf16);
    let Stmt::Tcgen05Mma { m, .. } = statement(&mut m64) else {
        panic!("the product");
    };
    *m = 64;
    assert!(refusal(&m64).contains("m other than 128"), "m 64");

    let mut tf32 = product(F32);
    tf32.allocs[1].elem = F32;
    assert!(refusal(&tf32).contains("f16 or bf16"), "tf32");

    let mut cells = product(Bf16);
    cells.allocs[0].elem = F32;
    assert!(refusal(&cells).contains("U32 words"), "F32 cells");

    let mut shared = product(Bf16);
    shared.allocs[0] = decl("a", MemorySpace::Shared, U32, 128 * 8);
    assert!(check_kernel(&shared).is_err(), "A from a shared allocation");

    let mut laid = product(Bf16);
    let Stmt::Tcgen05Mma { a_layout, .. } = statement(&mut laid) else {
        panic!("the product");
    };
    *a_layout = OperandLayout::Canonical {
        major: Major::K,
        swizzle: Swizzle::None,
        lbo: Some(128),
        sbo: 256,
    };
    assert!(
        refusal(&laid).contains("operand layout"),
        "an operand layout on A"
    );
}

/// Only an NVIDIA emitter prints these: the interpreter refuses each by name rather than running it.
#[test]
fn the_interpreter_refuses_both_by_name() {
    let tmem = product(Bf16);
    let mut usage = product(Bf16);
    let Stmt::Tcgen05Mma {
        a_tmem,
        collector_a,
        ..
    } = statement(&mut usage)
    else {
        panic!("the product");
    };
    (*a_tmem, *collector_a) = (None, Some(Tcgen05CollectorOp::Fill));
    usage.allocs[0] = decl("a", MemorySpace::Shared, Bf16, 128 * 16);
    for (tag, k) in [("a_tmem", tmem), ("collector", usage)] {
        match run_launch(&k, &mut []) {
            Err(KernelTrap::Unsupported(why)) => {
                assert!(
                    why.contains("tensor memory") || why.contains(".collector"),
                    "{tag}: {why}"
                );
            }
            other => panic!("{tag}: want a refusal by name, got {other:?}"),
        }
    }
}

fn set_col(k: &mut KernelFn, col: i128) {
    let Stmt::Tcgen05Mma { a_tmem, .. } = statement(k) else {
        panic!("the product");
    };
    a_tmem.as_mut().expect("A from tensor memory").col = u(col);
}

/// The allocation must hold `col + 8` columns: a constant `col` outside that is refused, one that fits is admitted.
#[test]
fn a_constant_column_must_leave_eight_columns_inside_the_allocation() {
    let mut low = product(Bf16);
    set_col(&mut low, 1);
    assert!(
        refusal(&low).contains("inside the allocation"),
        "col 1 of 8"
    );

    let mut far = product(Bf16);
    set_col(&mut far, 1000);
    assert!(refusal(&far).contains("inside the allocation"), "col 1000");

    let mut negative = product(Bf16);
    let Stmt::Tcgen05Mma { a_tmem, .. } = statement(&mut negative) else {
        panic!("the product");
    };
    a_tmem.as_mut().expect("tmem A").col = ScalarExpr::ConstInt(-8, ElementKind::I32);
    assert!(
        refusal(&negative).contains("inside the allocation"),
        "col -8"
    );

    let mut wide = product(Bf16);
    wide.allocs[0] = decl("a", MemorySpace::Tensor, U32, 128 * 16);
    set_col(&mut wide, 8);
    check_kernel(&wide).expect("col 8 of 16");
    set_col(&mut wide, 9);
    assert!(
        refusal(&wide).contains("inside the allocation"),
        "col 9 of 16"
    );

    let mut runtime = product(Bf16);
    let Stmt::Tcgen05Mma { a_tmem, .. } = statement(&mut runtime) else {
        panic!("the product");
    };
    a_tmem.as_mut().expect("tmem A").col = ScalarExpr::Exec(ExecId::ThreadIdx(0));
    check_kernel(&runtime).expect("a column that is not a constant is the emitter's bound");
}

#[test]
fn the_a_place_must_be_index_zero_of_the_same_allocation() {
    let mut other = product(Bf16);
    let Stmt::Tcgen05Mma { a, .. } = statement(&mut other) else {
        panic!("the product");
    };
    *a = Place::Alloc {
        alloc: 0,
        index: u(4),
    };
    assert!(
        refusal(&other).contains("index 0 of its own allocation"),
        "index 4"
    );

    let mut elsewhere = product(Bf16);
    let Stmt::Tcgen05Mma { a, .. } = statement(&mut elsewhere) else {
        panic!("the product");
    };
    *a = at(1);
    assert!(
        refusal(&elsewhere).contains("index 0 of its own allocation"),
        "another allocation"
    );
}

/// The three refusals no other test reached: a block-scaled product, an f16 accumulator, a `d_lane` other than 0.
#[test]
fn block_scaled_f16_accumulator_and_lane_offset_forms_are_refused() {
    let mut scaled = product(Bf16);
    let Stmt::Tcgen05Mma { block_scale, .. } = statement(&mut scaled) else {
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
    assert!(refusal(&scaled).contains("block-scaled"), "block-scaled");

    let mut f16_acc = product(Bf16);
    f16_acc.allocs[2] = decl("d", MemorySpace::Tensor, U32, 128 * 8);
    let Stmt::Tcgen05Mma { acc, .. } = statement(&mut f16_acc) else {
        panic!("the product");
    };
    *acc = F16;
    assert!(
        refusal(&f16_acc).contains("f32 accumulator"),
        "f16 accumulator"
    );

    let mut lane = product(Bf16);
    let Stmt::Tcgen05Mma { d_lane, .. } = statement(&mut lane) else {
        panic!("the product");
    };
    *d_lane = 16;
    assert!(refusal(&lane).contains("m other than 128"), "d_lane 16");
}

/// `Discard` is the instruction's default: spelling it does not turn a runnable product into an NVIDIA-only one.
#[test]
fn an_explicit_default_usage_is_not_refused_by_the_interpreter() {
    let mut k = product(Bf16);
    k.allocs[0] = decl("a", MemorySpace::Shared, Bf16, 128 * 16);
    let Stmt::Tcgen05Mma {
        a_tmem,
        collector_a,
        ..
    } = statement(&mut k)
    else {
        panic!("the product");
    };
    (*a_tmem, *collector_a) = (None, Some(Tcgen05CollectorOp::Discard));
    if let Err(KernelTrap::Unsupported(why)) = run_launch(&k, &mut []) {
        assert!(!why.contains(".collector"), "refused as a usage: {why}");
    }
}
