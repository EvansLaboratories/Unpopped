// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The oracle runs an `ExternCall` through its declaration's reference kernel** (ROADMAP U11 step 2,
//! `docs/options-u11-extern-and-inline-asm.md`). Both evaluators: `run_module` (the recursive one, an unlaunched
//! entry) and `run_launch_module` (the resumable one, one frame stack per thread). The reference is the only
//! thing the oracle can run (it cannot execute asm), so a declaration with none traps with a typed `Unsupported`,
//! and the tests pin that the *reference* is what produced the number: change the reference and the answer changes.

use std::collections::BTreeSet;

use unpopped::effects::effects;
use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    BarrierKind, Block, BufferRole, Effects, ExternDecl, KernelError, KernelFn, LocalDecl, Module,
    Param, Place, Stmt, Unroll, check_module,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch_module;
use unpopped::oracle::run_module;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;

fn cu(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn local(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
}

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn slot(index: ScalarExpr) -> Place {
    Place::Logical {
        buffer: 0,
        coords: vec![index],
    }
}

fn ecall(decl: u32, args: Vec<ScalarExpr>, results: Vec<u32>) -> Stmt {
    Stmt::ExternCall {
        decl,
        args,
        results,
        places: vec![],
    }
}

fn store(index: ScalarExpr, value: ScalarExpr) -> Stmt {
    Stmt::Store {
        place: slot(index),
        value,
    }
}

fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}

fn sub(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Sub(Box::new(a), Box::new(b))
}

/// `main(a: U32 buffer)` with `locals` U32 locals; launched on four threads when `launched`.
fn main_fn(locals: usize, launched: bool, body: Vec<Stmt>) -> KernelFn {
    let k = KernelFn::new(
        "main",
        U32,
        vec![Param::buffer("a", U32, BufferRole::ReadWrite, Some(1))],
        (0..locals).map(|_| LocalDecl::scalar(U32)).collect(),
        Block(body),
    );
    if launched {
        k.with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]))
    } else {
        k
    }
}

/// `r(x: U32) -> U32 = x + by`.
fn plus(by: i64) -> KernelFn {
    KernelFn::new(
        "plus",
        U32,
        vec![Param::scalar("x", U32, 0)],
        vec![LocalDecl::scalar(U32), LocalDecl::scalar(U32)],
        Block(vec![Stmt::Let {
            local: 1,
            init: add(local(0), cu(by)),
        }]),
    )
    .with_result(1)
}

/// `r(x: U32, y: U32) -> U32 = x - y`.
fn minus() -> KernelFn {
    KernelFn::new(
        "minus",
        U32,
        vec![Param::scalar("x", U32, 0), Param::scalar("y", U32, 1)],
        vec![
            LocalDecl::scalar(U32),
            LocalDecl::scalar(U32),
            LocalDecl::scalar(U32),
        ],
        Block(vec![Stmt::Let {
            local: 2,
            init: sub(local(0), local(1)),
        }]),
    )
    .with_result(2)
}

fn inc_decl() -> ExternDecl {
    ExternDecl::new("inc", vec![U32], vec![U32], Effects::pure())
}

fn buffer(n: usize) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::new(
        U32,
        vec![n as i64],
        vec![1],
        vec![0; 4 * n],
    ))
}

fn words(a: &KernelArg) -> Vec<u32> {
    let KernelArg::Buffer(b) = a else {
        unreachable!("a buffer")
    };
    b.bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn run(m: &Module, n: usize) -> Result<Vec<u32>, KernelTrap> {
    let mut args = [buffer(n)];
    if m.fns[0].launch.is_some() {
        run_launch_module(m, 0, &mut args)?;
    } else {
        run_module(m, 0, &mut args)?;
    }
    Ok(words(&args[0]))
}

/// `main` stores `inc(4)` at slot 0, with the reference `plus(by)`.
fn inc_of_four(by: i64) -> Module {
    Module::new(vec![
        main_fn(
            1,
            false,
            vec![ecall(0, vec![cu(4)], vec![0]), store(cu(0), local(0))],
        ),
        plus(by),
    ])
    .with_externs(vec![inc_decl().with_reference(1)])
}

#[test]
fn the_reference_is_what_the_oracle_runs() {
    assert_eq!(run(&inc_of_four(1), 1), Ok(vec![5]));
    // control: another reference gives another answer, so the number came from the reference
    assert_eq!(run(&inc_of_four(2), 1), Ok(vec![6]));
}

#[test]
fn a_declaration_with_no_reference_traps_with_a_typed_unsupported() {
    let m = Module::new(vec![main_fn(
        1,
        false,
        vec![ecall(0, vec![cu(4)], vec![0]), store(cu(0), local(0))],
    )])
    .with_externs(vec![inc_decl()]);
    match run(&m, 1) {
        Err(KernelTrap::Unsupported(what)) => assert!(what.contains("no reference body"), "{what}"),
        other => panic!("expected the no-reference trap, got {other:?}"),
    }
    // the same trap in the resumable evaluator
    let launched = Module::new(vec![main_fn(
        1,
        true,
        vec![ecall(0, vec![tid()], vec![0]), store(tid(), local(0))],
    )])
    .with_externs(vec![inc_decl()]);
    match run(&launched, 4) {
        Err(KernelTrap::Unsupported(what)) => assert!(what.contains("no reference body"), "{what}"),
        other => panic!("expected the no-reference trap, got {other:?}"),
    }
}

#[test]
fn arguments_reach_the_reference_in_declaration_order() {
    // sub(10, 3) = 7; swapped arguments would wrap to 4294967289
    let m = Module::new(vec![
        main_fn(
            1,
            false,
            vec![
                ecall(0, vec![cu(10), cu(3)], vec![0]),
                store(cu(0), local(0)),
            ],
        ),
        minus(),
    ])
    .with_externs(vec![
        ExternDecl::new("sub", vec![U32, U32], vec![U32], Effects::pure()).with_reference(1),
    ]);
    assert_eq!(run(&m, 1), Ok(vec![7]));
}

#[test]
fn a_result_feeds_the_next_call() {
    // inc(inc(4)) = 6
    let m = Module::new(vec![
        main_fn(
            2,
            false,
            vec![
                ecall(0, vec![cu(4)], vec![0]),
                ecall(0, vec![local(0)], vec![1]),
                store(cu(0), local(1)),
            ],
        ),
        plus(1),
    ])
    .with_externs(vec![inc_decl().with_reference(1)]);
    assert_eq!(run(&m, 1), Ok(vec![6]));
}

#[test]
fn every_thread_of_a_launch_runs_its_own_call() {
    let m = Module::new(vec![
        main_fn(
            1,
            true,
            vec![ecall(0, vec![tid()], vec![0]), store(tid(), local(0))],
        ),
        plus(1),
    ])
    .with_externs(vec![inc_decl().with_reference(1)]);
    assert_eq!(run(&m, 4), Ok(vec![1, 2, 3, 4]));
}

#[test]
fn a_call_outside_a_module_run_is_refused_before_it_runs() {
    use unpopped::oracle::kernel_launch::run_launch;
    let k = main_fn(1, true, vec![ecall(0, vec![cu(1)], vec![0])]);
    assert!(matches!(
        run_launch(&k, &mut [buffer(4)]),
        Err(KernelTrap::Malformed(_))
    ));
}

/// `r(x: U32) -> (U32, U32) = (x + 1, x - 1)`.
fn both() -> KernelFn {
    let one = || Box::new(cu(1));
    KernelFn::new(
        "both",
        U32,
        vec![Param::scalar("x", U32, 0)],
        (0..3).map(|_| LocalDecl::scalar(U32)).collect(),
        Block(vec![
            Stmt::Let {
                local: 1,
                init: ScalarExpr::Add(Box::new(local(0)), one()),
            },
            Stmt::Let {
                local: 2,
                init: ScalarExpr::Sub(Box::new(local(0)), one()),
            },
        ]),
    )
    .with_result(1)
    .with_results([2])
}

/// Thread `t` stores `both(t + 10)` at slots `2t` and `2t + 1`.
fn tuple_module(launched: bool) -> Module {
    let t = || if launched { tid() } else { cu(0) };
    let two_t = || ScalarExpr::Add(Box::new(t()), Box::new(t()));
    let arg = ScalarExpr::Add(Box::new(t()), Box::new(cu(10)));
    let next = ScalarExpr::Add(Box::new(two_t()), Box::new(cu(1)));
    Module::new(vec![
        main_fn(
            2,
            launched,
            vec![
                ecall(0, vec![arg], vec![0, 1]),
                store(two_t(), local(0)),
                store(next, local(1)),
            ],
        ),
        both(),
    ])
    .with_externs(vec![
        ExternDecl::new("both", vec![U32], vec![U32, U32], Effects::pure()).with_reference(1),
    ])
}

#[test]
fn a_tuple_result_arrives_in_order_in_both_evaluators() {
    assert_eq!(run(&tuple_module(false), 2), Ok(vec![11, 9]));
    assert_eq!(
        run(&tuple_module(true), 8),
        Ok(vec![11, 9, 12, 10, 13, 11, 14, 12])
    );
}

/// `a[0] = inc(inc(a[0])) + 0` through `ScalarExpr::ExternPure`, with `decl` as the declaration.
fn pure_use(decl: ExternDecl, ty: unpopped_vocab::ElementKind) -> Module {
    let call = |x| ScalarExpr::ExternPure {
        decl: 0,
        ty,
        args: vec![x],
    };
    let body = vec![Stmt::Store {
        place: Place::Logical {
            buffer: 0,
            coords: vec![cu(0)],
        },
        value: add(call(call(cu(5))), cu(0)),
    }];
    let mut m = Module::new(vec![main_fn(0, false, body), plus(1)]);
    m.externs = vec![decl.with_reference(1)];
    m
}

#[test]
fn a_nested_pure_extern_in_an_expression_runs_its_reference() {
    let mut args = [buffer(1)];
    run_module(&pure_use(inc_decl(), U32), 0, &mut args).unwrap();
    assert_eq!(words(&args[0]), [7]);
}

#[test]
fn an_extern_pure_of_an_impure_declaration_or_another_type_is_refused() {
    let mut impure = inc_decl();
    impure.effects.pure = false;
    for m in [
        pure_use(impure, U32),
        pure_use(inc_decl(), unpopped_vocab::ElementKind::I32),
    ] {
        let got = run_module(&m, 0, &mut [buffer(1)]);
        assert!(format!("{got:?}").contains("ExternPure"), "{got:?}");
    }
}

fn inc_pure(x: ScalarExpr) -> ScalarExpr {
    ScalarExpr::ExternPure {
        decl: 0,
        ty: U32,
        args: vec![x],
    }
}

fn lt(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Binary(BinaryOp::CmpLt, Box::new(a), Box::new(b))
}

fn assign(to: u32, value: ScalarExpr) -> Stmt {
    Stmt::Assign { local: to, value }
}

/// `main` with `body`; `inc` is `x + 1` through its reference.
fn loop_module(locals: usize, body: Vec<Stmt>) -> Module {
    Module::new(vec![main_fn(locals, false, body), plus(1)])
        .with_externs(vec![inc_decl().with_reference(1)])
}

#[test]
fn a_pure_extern_in_a_while_condition_is_called_on_every_pass_also_after_continue() {
    // while inc(i) < 6 { i = i + 1; if i < 3 { continue; } n = n + 1; }  stores i * 10 + n
    let body = vec![
        Stmt::Let {
            local: 0,
            init: cu(0),
        },
        Stmt::Let {
            local: 1,
            init: cu(0),
        },
        Stmt::While {
            cond: lt(inc_pure(local(0)), cu(6)),
            body: Block(vec![
                assign(0, add(local(0), cu(1))),
                Stmt::If {
                    cond: lt(local(0), cu(3)),
                    then: Block(vec![Stmt::Continue]),
                    els: Block(vec![]),
                },
                assign(1, add(local(1), cu(1))),
            ]),
        },
        store(cu(0), add(add(local(0), sub(local(1), local(1))), cu(0))),
    ];
    let mut args = [buffer(1)];
    run_module(&loop_module(2, body), 0, &mut args).unwrap();
    assert_eq!(words(&args[0]), [5]);
}

#[test]
fn pure_externs_in_for_bounds_are_called() {
    // for i in inc(0) .. inc(3) step inc(0): a[i] = 7   so slots 1, 2, 3
    let body = vec![Stmt::For {
        local: 0,
        start: inc_pure(cu(0)),
        end: inc_pure(cu(3)),
        step: inc_pure(cu(0)),
        unroll: Unroll::None,
        body: Block(vec![store(local(0), cu(7))]),
    }];
    let mut args = [buffer(5)];
    run_module(&loop_module(1, body), 0, &mut args).unwrap();
    assert_eq!(words(&args[0]), [0, 7, 7, 7, 0]);
}

#[test]
fn effects_list_a_pure_extern_that_only_a_loop_header_holds() {
    let loops = [
        Stmt::While {
            cond: inc_pure(cu(0)),
            body: Block(vec![Stmt::Break]),
        },
        Stmt::For {
            local: 0,
            start: cu(0),
            end: inc_pure(cu(0)),
            step: cu(1),
            unroll: Unroll::None,
            body: Block(vec![]),
        },
    ];
    for st in loops {
        let k = main_fn(1, false, vec![st]);
        assert_eq!(effects(&k).externs, BTreeSet::from([0]));
    }
}

/// `a[inc(0)] = 7`, then `x = a[inc(0)]` under mask `inc(0) < 2`, then `a[inc(2)] = x + 1`.
#[test]
fn pure_externs_in_addresses_and_masks_are_called() {
    let body = vec![
        store(inc_pure(cu(0)), cu(7)),
        Stmt::MaskedLoad {
            local: 0,
            place: slot(inc_pure(cu(0))),
            mask: lt(inc_pure(cu(0)), cu(2)),
            fill: inc_pure(cu(90)),
        },
        store(inc_pure(cu(2)), add(local(0), cu(1))),
        Stmt::MaskedStore {
            place: slot(inc_pure(cu(3))),
            value: cu(5),
            mask: lt(inc_pure(cu(0)), cu(1)),
        },
    ];
    let mut args = [buffer(5)];
    run_module(&loop_module(1, body), 0, &mut args).unwrap();
    // slot 1 = 7, slot 3 = 7 + 1, and the last store's mask (1 < 1) is false
    assert_eq!(words(&args[0]), [0, 7, 0, 8, 0]);
}

/// The effects analysis looks in the same places as the rewrite: one statement per position, each the only use.
#[test]
fn effects_list_a_pure_extern_that_only_an_address_or_a_mask_holds() {
    let only = [
        store(inc_pure(cu(0)), cu(1)),
        Stmt::Load {
            local: 0,
            place: slot(inc_pure(cu(0))),
        },
        Stmt::MaskedStore {
            place: slot(cu(0)),
            value: cu(1),
            mask: lt(inc_pure(cu(0)), cu(1)),
        },
    ];
    for st in only {
        let k = main_fn(1, false, vec![st]);
        assert_eq!(effects(&k).externs, BTreeSet::from([0]));
    }
}

/// `while inc(x) < 3 { barrier; break; }` in a launched kernel: the barrier is refused when `x` differs between threads.
#[test]
fn a_barrier_in_a_loop_with_a_pure_extern_condition_follows_the_arguments() {
    let module = |x: ScalarExpr| {
        let body = vec![Stmt::While {
            cond: lt(inc_pure(x), cu(3)),
            body: Block(vec![
                Stmt::Barrier {
                    scope: Scope::Block,
                    kind: BarrierKind::Full,
                },
                Stmt::Break,
            ]),
        }];
        Module::new(vec![main_fn(0, true, body), plus(1)])
            .with_externs(vec![inc_decl().with_reference(1)])
    };
    assert_eq!(check_module(&module(cu(0)), 0), Ok(()));
    assert_eq!(
        check_module(&module(tid()), 0),
        Err(KernelError::BarrierDivergent)
    );
}
