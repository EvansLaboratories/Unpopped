// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The sparse warpgroup multiply** (`Stmt::WgmmaSparse`, ROADMAP U7): the checker's rules, each with the form that
//! breaks it beside one that is admitted, the effects it reports, and the interpreter's refusal by name. Only an NVIDIA
//! emitter lowers the statement, so there is no result to compare.

use unpopped::effects::effects;
use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, KernelError, KernelFn, Major, OperandLayout, Place, Stmt, Swizzle, check_kernel,
};
use unpopped::oracle::kernel_eval::KernelTrap;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{
    self, B1, Bf16, F16, F32, Fp8E4M3FN, Fp8E5M2, I8, I32, U8, U32, U64,
};

fn u(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, U32)
}

fn tile(alloc: u32) -> Place {
    Place::Alloc { alloc, index: u(0) }
}

fn decl(name: &str, space: MemorySpace, elem: ElementKind, len: u32) -> AllocDecl {
    AllocDecl::new(name, space, elem, Extent::Static(len))
}

/// A K-major `Canonical` layout of a tile whose rows are `row_bytes` long: 8-row core matrices of 128 bytes.
fn canonical(row_bytes: u32) -> OperandLayout {
    OperandLayout::Canonical {
        major: Major::K,
        swizzle: Swizzle::None,
        lbo: Some(128),
        sbo: 8 * row_bytes,
    }
}

/// One sparse (or, through [`Case::dense`], dense) multiply and the allocations it uses.
#[derive(Clone, Copy)]
struct Case {
    ab: ElementKind,
    b_ty: Option<ElementKind>,
    acc: ElementKind,
    n: u32,
    sel: u32,
    regs: bool,
}

impl Case {
    fn new(ab: ElementKind, acc: ElementKind) -> Self {
        Self {
            ab,
            b_ty: None,
            acc,
            n: 8,
            sel: 0,
            regs: false,
        }
    }

    fn elem_bytes(self) -> u32 {
        match self.ab {
            F32 => 4,
            F16 | Bf16 => 2,
            _ => 1,
        }
    }

    fn fragment_len(self) -> u32 {
        match self.ab {
            F32 => 4,
            F16 | Bf16 => 8,
            _ => 16,
        }
    }

    fn op(self) -> Stmt {
        Stmt::Wgmma {
            n: self.n,
            ab: self.ab,
            acc: self.acc,
            a: tile(if self.regs { 3 } else { 0 }),
            b: tile(1),
            d: 2,
            scale_d: u(0),
            a_layout: if self.regs {
                OperandLayout::RowMajor
            } else {
                canonical(32)
            },
            b_layout: canonical(64),
            a_regs: self.regs.then_some(3),
            b_ty: self.b_ty,
            satfinite: false,
        }
    }

    fn stmt(self) -> Stmt {
        sparse(self.op(), u(0x4444_4444), self.sel)
    }

    /// `A` (packed), `B` (`n` rows of 64 bytes), the accumulator fragment and the register fragment of `A`.
    fn allocs(self) -> Vec<AllocDecl> {
        let es = self.elem_bytes();
        vec![
            decl("a", MemorySpace::Shared, self.ab, 64 * 32 / es),
            decl(
                "b",
                MemorySpace::Shared,
                self.b_ty.unwrap_or(self.ab),
                self.n * 64 / es,
            ),
            decl("d", MemorySpace::Private, self.acc, self.n / 2),
            decl("f", MemorySpace::Private, self.ab, self.fragment_len()),
        ]
    }

    fn kernel(self, body: Vec<Stmt>) -> KernelFn {
        KernelFn::new("sp", F32, vec![], vec![], Block(body))
            .with_launch(LaunchShape::new([128, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
            .with_allocs(self.allocs())
    }
}

fn sparse(op: Stmt, meta: ScalarExpr, sel: u32) -> Stmt {
    Stmt::WgmmaSparse {
        op: Box::new(op),
        meta,
        sel,
    }
}

fn admitted(c: Case) -> Result<(), KernelError> {
    check_kernel(&c.kernel(vec![Stmt::WgmmaFence, c.stmt()]))
}

fn refusal(k: &KernelFn) -> &'static str {
    match check_kernel(k) {
        Err(KernelError::WgmmaUnsupported { what }) => what,
        other => panic!("want a refusal, got {other:?}"),
    }
}

fn bf16() -> Case {
    Case::new(Bf16, F32)
}

/// `bf16()` with `edit` applied to its `Wgmma`.
fn edited(edit: impl FnOnce(&mut Stmt)) -> KernelFn {
    let c = bf16();
    let mut op = c.op();
    edit(&mut op);
    c.kernel(vec![sparse(op, u(0), 0)])
}

#[test]
fn every_type_the_isa_lists_is_admitted() {
    let mixed = |ab, bt, acc| Case {
        b_ty: Some(bt),
        ..Case::new(ab, acc)
    };
    for c in [
        Case::new(F16, F32),
        Case::new(F16, F16),
        bf16(),
        Case::new(F32, F32),
        Case::new(Fp8E4M3FN, F32),
        Case::new(Fp8E5M2, F16),
        mixed(Fp8E4M3FN, Fp8E5M2, F32),
        Case::new(I8, I32),
        Case::new(U8, I32),
        mixed(I8, U8, I32),
    ] {
        for regs in [false, true] {
            assert_eq!(
                admitted(Case { regs, ..c }),
                Ok(()),
                "{:?} {:?} {:?} regs {regs}",
                c.ab,
                c.b_ty,
                c.acc
            );
        }
    }
}

#[test]
fn the_b_row_is_twice_the_dense_one() {
    // the same `B` allocation holds a dense tile and half a sparse one
    for c in [bf16(), Case::new(F32, F32), Case::new(I8, I32)] {
        let mut k = c.kernel(vec![c.stmt()]);
        k.allocs[1].extent = Extent::Static(c.n * 32 / c.elem_bytes());
        assert_eq!(
            refusal(&k),
            "an operand layout that leaves the allocation",
            "{:?}",
            c.ab
        );
        let mut dense = c.op();
        let Stmt::Wgmma { b_layout, .. } = &mut dense else {
            unreachable!();
        };
        *b_layout = canonical(32);
        k.body = Block(vec![dense]);
        assert_eq!(check_kernel(&k), Ok(()), "{:?}", c.ab);
    }
}

#[test]
fn a_32_byte_swizzle_cannot_hold_the_b_row() {
    let k = edited(|op| {
        let Stmt::Wgmma { b_layout, .. } = op else {
            unreachable!();
        };
        *b_layout = OperandLayout::Canonical {
            major: Major::K,
            swizzle: Swizzle::B32,
            lbo: None,
            sbo: 256,
        };
    });
    assert_eq!(
        refusal(&k),
        "an operand layout that puts two elements of the tile at one place"
    );
}

#[test]
fn an_operand_in_memory_needs_a_canonical_layout() {
    let row_major =
        "a sparse product with a row-major operand (the hardware needs a Canonical layout)";
    let a = edited(|op| {
        let Stmt::Wgmma { a_layout, .. } = op else {
            unreachable!();
        };
        *a_layout = OperandLayout::RowMajor;
    });
    assert_eq!(refusal(&a), row_major);
    let b = edited(|op| {
        let Stmt::Wgmma { b_layout, .. } = op else {
            unreachable!();
        };
        *b_layout = OperandLayout::RowMajor;
    });
    assert_eq!(refusal(&b), row_major);
    assert_eq!(check_kernel(&edited(|_| {})), Ok(()));
}

#[test]
fn the_selector_depends_on_the_type() {
    let what = "a sparsity selector other than 0 or 1 for f16, bf16 and tf32, or other than 0 for the 8-bit types";
    for (ab, acc, max) in [
        (F16, F32, 1),
        (Bf16, F32, 1),
        (F32, F32, 1),
        (Fp8E4M3FN, F32, 0),
        (Fp8E5M2, F32, 0),
        (I8, I32, 0),
        (U8, I32, 0),
    ] {
        let at = |sel| Case {
            sel,
            ..Case::new(ab, acc)
        };
        assert_eq!(admitted(at(max)), Ok(()), "{ab:?}");
        let c = at(max + 1);
        assert_eq!(refusal(&c.kernel(vec![c.stmt()])), what, "{ab:?}");
    }
}

#[test]
fn an_integer_n_reaches_256() {
    for n in [8, 32, 48, 224, 240, 256] {
        let c = Case {
            n,
            ..Case::new(I8, I32)
        };
        assert_eq!(admitted(c), Ok(()), "n {n}");
    }
    let c = Case {
        n: 40,
        ..Case::new(I8, I32)
    };
    assert!(refusal(&c.kernel(vec![c.stmt()])).starts_with("an integer n of a sparse product"));
    // the floating-point types take every multiple of 8
    assert_eq!(admitted(Case { n: 40, ..bf16() }), Ok(()));
}

#[test]
fn the_metadata_is_a_u32_that_may_differ_from_thread_to_thread() {
    let c = bf16();
    let lane = ScalarExpr::Exec(ExecId::ThreadIdx(0));
    assert_eq!(
        check_kernel(&c.kernel(vec![sparse(c.op(), lane, 0)])),
        Ok(())
    );
    let wide = ScalarExpr::ConstInt(0, U64);
    assert_eq!(
        refusal(&c.kernel(vec![sparse(c.op(), wide, 0)])),
        "sparsity metadata that is not a U32"
    );
}

#[test]
fn it_wraps_a_wgmma_that_is_not_b1() {
    let c = bf16();
    assert_eq!(
        refusal(&c.kernel(vec![sparse(Stmt::WgmmaFence, u(0), 0)])),
        "a sparse product of a statement that is not a Wgmma"
    );
    assert_eq!(
        refusal(&c.kernel(vec![sparse(c.stmt(), u(0), 0)])),
        "a sparse product of a statement that is not a Wgmma"
    );
    let b1 = Case::new(B1, I32);
    assert_eq!(
        refusal(&b1.kernel(vec![b1.stmt()])),
        "a sparse b1 product (there is no such form)"
    );
}

#[test]
fn it_keeps_the_rules_of_the_dense_multiply() {
    // the accumulator type is still the input type's
    let c = Case::new(Bf16, F16);
    assert!(refusal(&c.kernel(vec![c.stmt()])).starts_with("an accumulator type"));
    // a warpgroup launch
    let c = bf16();
    let mut k = c.kernel(vec![c.stmt()]);
    k.launch = Some(LaunchShape::new([64, 1, 1], [1, 1, 1]).with_subgroup(32, 32));
    assert!(refusal(&k).starts_with("a launch block"));
}

#[test]
fn it_is_a_rendezvous_so_divergent_control_is_refused() {
    let c = bf16();
    let thread0 = Stmt::If {
        cond: ScalarExpr::Binary(
            BinaryOp::CmpEq,
            Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))),
            Box::new(u(0)),
        ),
        then: Block(vec![c.stmt()]),
        els: Block(vec![]),
    };
    assert_eq!(
        check_kernel(&c.kernel(vec![thread0])),
        Err(KernelError::BarrierDivergent)
    );
}

#[test]
fn it_reports_the_effects_of_the_multiply_it_wraps() {
    let c = bf16();
    assert_eq!(
        effects(&c.kernel(vec![c.stmt()])),
        effects(&c.kernel(vec![c.op()]))
    );
}

#[test]
fn the_interpreter_refuses_it_by_name() {
    let c = bf16();
    let k = c.kernel(vec![c.stmt()]);
    assert_eq!(check_kernel(&k), Ok(()), "the refusal is the interpreter's");
    match run_launch(&k, &mut []) {
        Err(KernelTrap::Unsupported(why)) => assert!(why.contains("WgmmaSparse"), "{why}"),
        other => panic!("want a refusal by name, got {other:?}"),
    }
}
