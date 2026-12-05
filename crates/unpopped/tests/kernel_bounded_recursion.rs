// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounded recursion (ROADMAP U49): a function that declares `max_depth` may lie on a cycle of calls.

use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, CallArg, KernelError, KernelFn, LocalDecl, Module, Param, Place, Stmt,
    check_module,
};
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::{TypedBuffer, run_module};
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn local(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
}

fn binary(op: BinaryOp, a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Binary(op, Box::new(a), Box::new(b))
}

/// `fact(n) = n <= 1 ? 1 : n * fact(n - 1)`, calling function `next`.
fn fact(next: u32) -> KernelFn {
    KernelFn::new(
        "fact",
        ElementKind::I32,
        vec![Param::scalar("n", U32, 0)],
        vec![
            LocalDecl::scalar(U32),
            LocalDecl::scalar(U32),
            LocalDecl::scalar(U32),
        ],
        Block(vec![
            Stmt::Let {
                local: 1,
                init: u(1),
            },
            Stmt::If {
                cond: binary(BinaryOp::CmpGt, local(0), u(1)),
                then: Block(vec![
                    Stmt::Call {
                        callee: next,
                        args: vec![CallArg::Scalar(ScalarExpr::Sub(
                            Box::new(local(0)),
                            Box::new(u(1)),
                        ))],
                        result: Some(2),
                    },
                    Stmt::Assign {
                        local: 1,
                        value: ScalarExpr::Mul(Box::new(local(0)), Box::new(local(2))),
                    },
                ]),
                els: Block(vec![]),
            },
        ]),
    )
    .with_result(1)
}

/// The entry: `out[0] = f1(n)`.
fn entry(n: i64) -> KernelFn {
    KernelFn::new(
        "entry",
        ElementKind::I32,
        vec![Param::buffer("out", U32, BufferRole::Write, Some(1))],
        vec![LocalDecl::scalar(U32)],
        Block(vec![
            Stmt::Call {
                callee: 1,
                args: vec![CallArg::Scalar(u(n))],
                result: Some(0),
            },
            Stmt::Store {
                place: Place::Logical {
                    buffer: 0,
                    coords: vec![u(0)],
                },
                value: local(0),
            },
        ]),
    )
}

fn run(m: &Module) -> Result<i128, KernelTrap> {
    let mut args = [KernelArg::Buffer(TypedBuffer::from_u32(&[1], &[0]))];
    run_module(m, 0, &mut args)?;
    let KernelArg::Buffer(b) = &args[0] else {
        panic!("a buffer")
    };
    Ok(b.to_i128_vec()[0])
}

#[test]
fn a_bounded_self_recursion_runs_and_traps_one_past_its_bound() {
    let m = |depth| Module::new(vec![entry(5), fact(1).with_max_depth(depth)]);
    assert_eq!(run(&m(5)), Ok(120));
    assert_eq!(
        run(&m(4)),
        Err(KernelTrap::DepthExceeded {
            function: 1,
            limit: 4
        })
    );
}

#[test]
fn a_mutual_recursion_needs_every_function_on_the_cycle_bounded() {
    let m = |a: KernelFn, b: KernelFn| Module::new(vec![entry(5), a, b]);
    let both = m(fact(2).with_max_depth(3), fact(1).with_max_depth(2));
    assert_eq!(run(&both), Ok(120));
    for unbounded in [
        m(fact(2), fact(1).with_max_depth(2)),
        m(fact(2).with_max_depth(3), fact(1)),
    ] {
        assert!(matches!(
            check_module(&unbounded, 0),
            Err(KernelError::CallCycle { .. })
        ));
    }
}

#[test]
fn a_bound_of_zero_or_above_the_ceiling_is_refused() {
    for (depth, needle) in [(0, "max_depth of 0"), (65, "more than 64")] {
        let m = Module::new(vec![entry(1), fact(1).with_max_depth(depth)]);
        match check_module(&m, 0) {
            Err(KernelError::CallUnsupported { what }) => assert!(what.contains(needle), "{what}"),
            other => panic!("{depth}: {other:?}"),
        }
    }
    let at_the_ceiling = Module::new(vec![entry(5), fact(1).with_max_depth(64)]);
    assert_eq!(run(&at_the_ceiling), Ok(120));
}
