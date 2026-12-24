// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A multiply given descriptor words** (`Stmt::MmaRawDescriptor`, ROADMAP U99): the checker's rules, each with the form
//! that breaks it beside one that is admitted, the effects it reports, and the interpreter's refusal by name. Only an
//! NVIDIA emitter lowers the statement, so there is no result to compare.

use unpopped::effects::effects;
use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, KernelError, KernelFn, Major, OperandLayout, Place, Stmt, Swizzle, check_kernel,
};
use unpopped::oracle::kernel_eval::KernelTrap;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, Bf16, F32, U32, U64};

fn u(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, U32)
}

fn word(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, U64)
}

fn tile(alloc: u32) -> Place {
    Place::Alloc { alloc, index: u(0) }
}

fn decl(name: &str, space: MemorySpace, elem: ElementKind, len: u32) -> AllocDecl {
    AllocDecl::new(name, space, elem, Extent::Static(len))
}

fn tcgen05() -> Stmt {
    Stmt::Tcgen05Mma {
        n: 8,
        ab: Bf16,
        acc: F32,
        a: tile(0),
        b: tile(1),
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
        a_tmem: None,
        collector_a: None,
    }
}

fn wgmma() -> Stmt {
    Stmt::Wgmma {
        n: 8,
        ab: Bf16,
        acc: F32,
        a: tile(0),
        b: tile(1),
        d: 2,
        scale_d: u(0),
        a_layout: OperandLayout::RowMajor,
        b_layout: OperandLayout::RowMajor,
        a_regs: None,
        b_ty: None,
        satfinite: false,
    }
}

fn raw(op: Stmt, a: Option<ScalarExpr>, b: Option<ScalarExpr>) -> Stmt {
    Stmt::MmaRawDescriptor {
        op: Box::new(op),
        a_desc: a,
        b_desc: b,
    }
}

fn thread0(body: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond: ScalarExpr::Binary(
            BinaryOp::CmpEq,
            Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))),
            Box::new(u(0)),
        ),
        then: Block(body),
        els: Block(vec![]),
    }
}

/// `body` over two `Shared` tiles (0, 1) and a `Tensor` (2) or `Private` (2) accumulator, in a warpgroup launch.
fn kernel(body: Vec<Stmt>, d: AllocDecl) -> KernelFn {
    KernelFn::new("raw", F32, vec![], vec![], Block(body))
        .with_launch(
            LaunchShape::new([128, 1, 1], [2, 1, 1])
                .with_subgroup(32, 32)
                .with_cluster([2, 1, 1]),
        )
        .with_allocs(vec![
            decl("a", MemorySpace::Shared, Bf16, 128 * 16),
            decl("b", MemorySpace::Shared, Bf16, 8 * 16),
            d,
        ])
}

fn on_tensor(body: Vec<Stmt>) -> KernelFn {
    kernel(
        vec![thread0(body)],
        decl("tmem", MemorySpace::Tensor, F32, 128 * 8),
    )
}

fn on_registers(body: Vec<Stmt>) -> KernelFn {
    kernel(body, decl("d", MemorySpace::Private, F32, 4))
}

fn refusal(k: &KernelFn) -> &'static str {
    match check_kernel(k) {
        Err(KernelError::Tcgen05Unsupported { what }) => what,
        other => panic!("want a refusal, got {other:?}"),
    }
}

#[test]
fn either_or_both_words_are_admitted_on_each_multiply() {
    for (a, b) in [
        (Some(word(1)), Some(word(2))),
        (Some(word(1)), None),
        (None, Some(word(2))),
    ] {
        assert_eq!(
            check_kernel(&on_tensor(vec![raw(tcgen05(), a.clone(), b.clone())])),
            Ok(()),
            "tcgen05 {a:?} {b:?}"
        );
        assert_eq!(
            check_kernel(&on_registers(vec![
                Stmt::WgmmaFence,
                raw(wgmma(), a.clone(), b.clone())
            ])),
            Ok(()),
            "wgmma {a:?} {b:?}"
        );
    }
}

#[test]
fn a_word_may_be_computed() {
    let sum = ScalarExpr::Binary(BinaryOp::Max, Box::new(word(1)), Box::new(word(2)));
    assert_eq!(
        check_kernel(&on_tensor(vec![raw(tcgen05(), Some(sum), None)])),
        Ok(())
    );
}

#[test]
fn some_word_is_needed() {
    assert!(refusal(&on_tensor(vec![raw(tcgen05(), None, None)])).contains("no descriptor"));
}

#[test]
fn a_word_is_64_bits() {
    for bad in [u(1), ScalarExpr::ConstInt(1, ElementKind::I64)] {
        let k = on_tensor(vec![raw(tcgen05(), Some(bad), None)]);
        assert!(refusal(&k).contains("not U64"));
    }
}

#[test]
fn only_a_multiply_takes_a_word() {
    let k = on_registers(vec![raw(Stmt::WgmmaFence, Some(word(1)), None)]);
    assert!(refusal(&k).contains("not a Wgmma or a Tcgen05Mma"));
}

#[test]
fn an_operand_with_a_word_names_no_layout() {
    let canonical = OperandLayout::Canonical {
        major: Major::K,
        swizzle: Swizzle::None,
        lbo: Some(16),
        sbo: 128,
    };
    let mut op = tcgen05();
    let Stmt::Tcgen05Mma { b_layout, .. } = &mut op else {
        panic!("a product");
    };
    *b_layout = canonical;
    // the layout is on B, so a word for B contradicts it
    let k = on_tensor(vec![raw(op, None, Some(word(1)))]);
    assert!(refusal(&k).contains("names a layout"));
}

#[test]
fn a_wgmma_with_a_in_registers_takes_no_word_for_a() {
    let mut op = wgmma();
    let Stmt::Wgmma { a_regs, .. } = &mut op else {
        panic!("a product");
    };
    *a_regs = Some(2);
    let k = on_registers(vec![Stmt::WgmmaFence, raw(op, Some(word(1)), None)]);
    assert!(refusal(&k).contains("in registers"));
}

#[test]
fn the_multiply_inside_is_checked_as_it_would_be_alone() {
    for mut op in [tcgen05(), wgmma()] {
        match &mut op {
            Stmt::Tcgen05Mma { n, .. } | Stmt::Wgmma { n, .. } => *n = 7,
            _ => unreachable!(),
        }
        let alone = if matches!(op, Stmt::Wgmma { .. }) {
            on_registers(vec![Stmt::WgmmaFence, op.clone()])
        } else {
            on_tensor(vec![op.clone()])
        };
        let wrapped = if matches!(op, Stmt::Wgmma { .. }) {
            on_registers(vec![Stmt::WgmmaFence, raw(op, Some(word(1)), None)])
        } else {
            on_tensor(vec![raw(op, Some(word(1)), None)])
        };
        let (a, b) = (check_kernel(&alone), check_kernel(&wrapped));
        assert!(a.is_err());
        assert_eq!(a, b);
    }
}

/// PTX: every `tcgen05` instruction of a kernel takes the same `.cta_group`; the multiply inside the wrapper counts.
#[test]
fn the_cta_group_of_the_multiply_inside_counts() {
    let shift = Stmt::Tcgen05Shift {
        d: 2,
        lane: u(0),
        col: u(0),
        two_block: true,
    };
    let k = on_tensor(vec![raw(tcgen05(), Some(word(1)), None), shift]);
    assert!(refusal(&k).contains("same cta_group"));
}

#[test]
fn it_reports_the_effects_of_the_multiply_inside() {
    for (alone, wrapped) in [
        (
            on_tensor(vec![tcgen05()]),
            on_tensor(vec![raw(tcgen05(), Some(word(1)), Some(word(2)))]),
        ),
        (
            on_registers(vec![wgmma()]),
            on_registers(vec![raw(wgmma(), Some(word(1)), Some(word(2)))]),
        ),
    ] {
        assert_eq!(effects(&alone), effects(&wrapped));
    }
}

#[test]
fn the_interpreter_refuses_it_by_name() {
    match run_launch(
        &on_tensor(vec![raw(tcgen05(), Some(word(1)), Some(word(2)))]),
        &mut [],
    ) {
        Err(KernelTrap::Unsupported(why)) => assert!(why.contains("MmaRawDescriptor"), "{why}"),
        other => panic!("want a refusal by name, got {other:?}"),
    }
}
