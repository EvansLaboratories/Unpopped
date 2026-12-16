// SPDX-License-Identifier: MIT OR Apache-2.0
//! A pointer made from a thread-dependent value by an offset or a select is thread-dependent, and so are the integer and the
//! comparison made of it, however many statements later the barrier's test reads them. Each form is refused when divergent and
//! accepted when every thread sets it alike.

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

fn k32(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, U32)
}

fn lt(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Binary(BinaryOp::CmpLt, Box::new(a), Box::new(b))
}

/// Locals: 0 and 1 are uniform pointers (elements 0 and 1), 2 is the pointer under test, 3 an integer, 4 a predicate, 5 an integer
/// computed from it. `made` defines local 2; `sink` defines 3, 4 or 5; `cond` is the barrier's test.
fn kernel(made: PtrExpr, sink: Vec<Stmt>, cond: ScalarExpr) -> KernelFn {
    let base = |local, i| Stmt::SetPtr {
        local,
        value: PtrExpr::Base {
            base: PtrBase::Buffer(0),
            index: k32(i),
        },
    };
    let mut body = vec![
        base(0, 0),
        base(1, 1),
        Stmt::SetPtr {
            local: 2,
            value: made,
        },
    ];
    body.extend(sink);
    body.push(Stmt::If {
        cond,
        then: Block(vec![Stmt::Barrier {
            scope: Scope::Block,
            kind: BarrierKind::Full,
        }]),
        els: Block(vec![]),
    });
    let p = || LocalDecl::pointer(F32, MemorySpace::Global);
    KernelFn::new(
        "k",
        F32,
        vec![Param::buffer("out", F32, BufferRole::Write, Some(1))],
        vec![
            p(),
            p(),
            p(),
            LocalDecl::scalar(U64),
            LocalDecl::scalar(Bool),
            LocalDecl::scalar(U64),
        ],
        Block(body),
    )
    .with_launch(LaunchShape::new([64, 1, 1], [1, 1, 1]))
}

fn int_zero() -> ScalarExpr {
    ScalarExpr::Binary(
        BinaryOp::CmpEq,
        Box::new(ScalarExpr::Local(3)),
        Box::new(ScalarExpr::ConstInt(0, U64)),
    )
}

fn forms() -> Vec<(&'static str, PtrExpr, PtrExpr)> {
    vec![
        (
            "offset",
            PtrExpr::Offset { from: 0, by: tid() },
            PtrExpr::Offset {
                from: 0,
                by: k32(0),
            },
        ),
        (
            "select",
            PtrExpr::Select {
                cond: lt(tid(), k32(8)),
                then: 0,
                els: 1,
            },
            PtrExpr::Select {
                cond: lt(k32(0), k32(1)),
                then: 0,
                els: 1,
            },
        ),
    ]
}

/// The sinks: the pointer's integer; the pointer compared with a uniform one; the integer carried through arithmetic.
fn sinks() -> Vec<(&'static str, Vec<Stmt>, ScalarExpr)> {
    vec![
        (
            "integer",
            vec![Stmt::PtrToInt { local: 3, from: 2 }],
            int_zero(),
        ),
        (
            "comparison",
            vec![Stmt::PtrCompare {
                local: 4,
                op: PtrCompareOp::Eq,
                lhs: 2,
                rhs: 0,
            }],
            ScalarExpr::Local(4),
        ),
        (
            "integer through arithmetic",
            vec![
                Stmt::PtrToInt { local: 3, from: 2 },
                Stmt::Let {
                    local: 5,
                    init: ScalarExpr::Add(
                        Box::new(ScalarExpr::Local(3)),
                        Box::new(ScalarExpr::ConstInt(1, U64)),
                    ),
                },
            ],
            ScalarExpr::Binary(
                BinaryOp::CmpEq,
                Box::new(ScalarExpr::Local(5)),
                Box::new(ScalarExpr::ConstInt(1, U64)),
            ),
        ),
    ]
}

#[test]
fn a_barrier_under_a_value_made_of_a_divergent_pointer_is_refused_in_every_form() {
    for (form, divergent, uniform) in forms() {
        for (sink, stmts, cond) in sinks() {
            let ok = kernel(uniform.clone(), stmts.clone(), cond.clone());
            assert_eq!(check_kernel(&ok), Ok(()), "control: {form}, {sink}");
            let bad = kernel(divergent.clone(), stmts, cond);
            assert_eq!(
                check_kernel(&bad),
                Err(KernelError::BarrierDivergent),
                "{form}, {sink}"
            );
        }
    }
}
