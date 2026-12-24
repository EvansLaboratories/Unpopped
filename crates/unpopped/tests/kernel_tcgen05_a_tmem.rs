// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`tcgen05.mma` with `A` in tensor memory, and the `.collector::a` usage** (ROADMAP U7): the checker's rules, each with
//! the shape that breaks it beside one that is admitted, and the interpreter's refusal by name. Only an NVIDIA emitter
//! prints the statement, so there is no result to compare. The `.ws` forms are not built (ROADMAP U117).

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, KernelError, KernelFn, Major, OperandLayout, Place, Stmt, Swizzle, Tcgen05ATmem,
    Tcgen05CollectorOp, check_kernel,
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
