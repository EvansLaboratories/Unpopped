// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A value derived from a thread-dependent pointer is thread-dependent** (barrier-uniformity rule, `kernel_uniform`): the integer a
//! `PtrToInt` makes of a pointer local, and the predicate a `PtrCompare` makes of two, differ between threads when the pointer does.
//! A `Barrier` under control that tests such a value must be refused, as it is under any other divergent value; a pointer every
//! thread sets alike is the accepted control.

use unpopped::exec::{ExecId, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    BarrierKind, Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, PtrBase, PtrCompareOp,
    PtrExpr, Stmt, check_kernel,
};
use unpopped_vocab::ElementKind::{Bool, F32, U32, U64};

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn at(i: ScalarExpr) -> Stmt {
    Stmt::SetPtr {
        local: 0,
        value: PtrExpr::Base {
            base: PtrBase::Buffer(0),
            index: i,
        },
    }
}

fn barrier() -> Stmt {
    Stmt::Barrier {
        scope: Scope::Block,
        kind: BarrierKind::Full,
    }
}

/// `p = &out[index]; <define> ; if (<cond>) { barrier }`.
fn kernel(index: ScalarExpr, define: Stmt, cond: ScalarExpr) -> KernelFn {
    KernelFn::new(
        "k",
        F32,
        vec![Param::buffer("out", F32, BufferRole::Write, Some(1))],
        vec![
            LocalDecl::pointer(F32, MemorySpace::Global),
            LocalDecl::scalar(U64),
            LocalDecl::scalar(Bool),
        ],
        Block(vec![
            at(index),
            define,
            Stmt::If {
                cond,
                then: Block(vec![barrier()]),
                els: Block(vec![]),
            },
        ]),
    )
    .with_launch(LaunchShape::new([64, 1, 1], [1, 1, 1]))
}

fn to_int() -> Stmt {
    Stmt::PtrToInt { local: 1, from: 0 }
}

fn int_is_zero() -> ScalarExpr {
    ScalarExpr::Binary(
        BinaryOp::CmpEq,
        Box::new(ScalarExpr::Local(1)),
        Box::new(ScalarExpr::ConstInt(0, U64)),
    )
}

fn compare() -> Stmt {
    Stmt::PtrCompare {
        local: 2,
        op: PtrCompareOp::Eq,
        lhs: 0,
        rhs: 0,
    }
}

#[test]
fn a_barrier_under_a_test_of_a_thread_dependent_pointers_integer_is_refused() {
    // control: every thread points at element 0, so the integer is the same in every thread
    let uniform = kernel(ScalarExpr::ConstInt(0, U32), to_int(), int_is_zero());
    assert_eq!(
        check_kernel(&uniform),
        Ok(()),
        "a uniform pointer's integer is uniform"
    );
    // each thread points at its own element
    let divergent = kernel(tid(), to_int(), int_is_zero());
    assert_eq!(
        check_kernel(&divergent),
        Err(KernelError::BarrierDivergent),
        "the integer of a thread-dependent pointer is thread-dependent"
    );
}

#[test]
fn a_barrier_under_a_pointer_comparison_of_thread_dependent_pointers_is_refused() {
    let uniform = kernel(
        ScalarExpr::ConstInt(0, U32),
        compare(),
        ScalarExpr::Local(2),
    );
    assert_eq!(
        check_kernel(&uniform),
        Ok(()),
        "control: a uniform pointer's comparison"
    );
    // `lhs` and `rhs` are the same local, so the comparison is true everywhere; the rule is still about WHAT it reads, not its value
    let divergent = kernel(tid(), compare(), ScalarExpr::Local(2));
    assert_eq!(check_kernel(&divergent), Err(KernelError::BarrierDivergent));
}
