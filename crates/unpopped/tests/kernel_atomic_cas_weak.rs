// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Compare-and-exchange: memory order across blocks, and the weak form** (ROADMAP U4; ir-union row Mojo 61).
//! `AtomicCasWeak` may fail although the value matched, and says so in a `stored` local; the reference interpreter does
//! that once per thread and statement.

use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    AtomicOp, Block, BufferRole, KernelFn, LocalDecl, MemoryOrder, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch_with_limit;
use unpopped_vocab::ElementKind;

use MemoryOrder::{Acquire, Relaxed, Release};

const I32: ElementKind = ElementKind::I32;
const U32: ElementKind = ElementKind::U32;
const DEV: Scope = Scope::Device;

fn c(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), I32)
}

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::ConstInt(0, U32)],
    }
}

fn block_is(t: i64) -> ScalarExpr {
    ScalarExpr::Binary(
        BinaryOp::CmpEq,
        Box::new(ScalarExpr::Exec(ExecId::BlockIdx(0))),
        Box::new(ScalarExpr::ConstInt(i128::from(t), U32)),
    )
}

fn when(cond: ScalarExpr, then: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond,
        then: Block(then),
        els: Block(vec![]),
    }
}

/// Buffers: 0 `data`, 1 `flag`, 2 `out`.
fn produce(order: MemoryOrder) -> Vec<Stmt> {
    vec![
        Stmt::Store {
            place: at(0),
            value: c(42),
        },
        Stmt::AtomicRmw {
            op: AtomicOp::Exchange,
            place: at(1),
            value: c(1),
            old: None,
            order,
            scope: DEV,
        },
    ]
}

fn kernel(grid: u32, body: Vec<Stmt>) -> KernelFn {
    let params = vec![
        Param::buffer("data", I32, BufferRole::ReadWrite, Some(1)),
        Param::buffer("flag", I32, BufferRole::ReadWrite, Some(1)),
        Param::buffer("out", I32, BufferRole::ReadWrite, Some(1)),
    ];
    let locals = vec![LocalDecl::scalar(I32), LocalDecl::scalar(I32)];
    let launch = LaunchShape::new([1, 1, 1], [grid, 1, 1]).with_subgroup(4, 4);
    KernelFn::new("semaphore", I32, params, locals, Block(body)).with_launch(launch)
}

fn buf() -> KernelArg {
    KernelArg::Buffer(TypedBuffer::new(I32, vec![4], vec![1], vec![0; 16]))
}

fn run(k: &KernelFn) -> Result<i32, KernelTrap> {
    assert_eq!(check_kernel(k), Ok(()), "well formed");
    let mut args = vec![buf(), buf(), buf()];
    run_launch_with_limit(k, &mut args, 20_000)?;
    let KernelArg::Buffer(out) = &args[2] else {
        unreachable!()
    };
    Ok(i32::from_le_bytes(out.bytes[..4].try_into().unwrap()))
}

/// Store the data, set the flag with a `Relaxed` exchange, then a compare-exchange of `order` expecting 0.
fn produce_then_fail(order: MemoryOrder) -> Vec<Stmt> {
    let mut body = produce(Relaxed);
    body.push(Stmt::AtomicCas {
        place: at(1),
        expected: c(0),
        desired: c(2),
        old: None,
        order,
        scope: DEV,
    });
    body
}

/// Spin until the flag is 1, then copy the data out.
fn consume() -> Vec<Stmt> {
    let seen = ScalarExpr::Binary(
        BinaryOp::CmpEq,
        Box::new(ScalarExpr::Local(0)),
        Box::new(c(1)),
    );
    vec![
        Stmt::While {
            cond: c(1),
            body: Block(vec![
                Stmt::AtomicCas {
                    place: at(1),
                    expected: c(1),
                    desired: c(1),
                    old: Some(0),
                    order: Acquire,
                    scope: DEV,
                },
                when(seen, vec![Stmt::Break]),
            ]),
        },
        Stmt::Load {
            local: 1,
            place: at(0),
        },
        Stmt::Store {
            place: at(2),
            value: ScalarExpr::Local(1),
        },
    ]
}

#[test]
fn compare_exchange_order_across_blocks() {
    for order in [Release, MemoryOrder::AcqRel, MemoryOrder::SeqCst] {
        let k = kernel(
            2,
            vec![
                when(block_is(0), produce_then_fail(order)),
                when(block_is(1), consume()),
            ],
        );
        assert_eq!(run(&k), Err(KernelTrap::DataRace), "{order:?}");
    }
}

fn local(l: u32) -> ScalarExpr {
    ScalarExpr::Local(l)
}

/// A weak compare-exchange of `flag[0]` with `old` in local 0 and `stored` in local 2.
fn weak(expected: ScalarExpr, desired: ScalarExpr, order: MemoryOrder) -> Stmt {
    Stmt::AtomicCasWeak {
        place: at(1),
        expected,
        desired,
        old: Some(0),
        stored: 2,
        order,
        failure: Relaxed,
        scope: DEV,
    }
}

fn weak_kernel(threads: u32, body: Vec<Stmt>) -> KernelFn {
    let params = vec![
        Param::buffer("data", I32, BufferRole::ReadWrite, Some(1)),
        Param::buffer("flag", I32, BufferRole::ReadWrite, Some(1)),
        Param::buffer("out", I32, BufferRole::ReadWrite, Some(1)),
    ];
    let locals = vec![
        LocalDecl::scalar(I32),
        LocalDecl::scalar(I32),
        LocalDecl::scalar(ElementKind::Bool),
    ];
    let launch = LaunchShape::new([threads, 1, 1], [1, 1, 1]).with_subgroup(4, 4);
    KernelFn::new("weak", I32, params, locals, Block(body)).with_launch(launch)
}

/// The three buffers' first four words after a run.
fn words(k: &KernelFn) -> [Vec<i32>; 3] {
    assert_eq!(check_kernel(k), Ok(()), "well formed");
    let mut args = vec![buf(), buf(), buf()];
    run_launch_with_limit(k, &mut args, 20_000).expect("runs");
    [0, 1, 2].map(|i: usize| {
        let KernelArg::Buffer(b) = &args[i] else {
            unreachable!()
        };
        b.bytes
            .chunks(4)
            .map(|w| i32::from_le_bytes(w.try_into().unwrap()))
            .collect()
    })
}

fn out_tid() -> Place {
    Place::Logical {
        buffer: 2,
        coords: vec![ScalarExpr::Exec(ExecId::ThreadIdx(0))],
    }
}

/// `out[tid] = stored ? 1 : 100 + old`.
fn record() -> Stmt {
    let lost = ScalarExpr::Add(Box::new(c(100)), Box::new(local(0)));
    Stmt::If {
        cond: local(2),
        then: Block(vec![Stmt::Store {
            place: out_tid(),
            value: c(1),
        }]),
        els: Block(vec![Stmt::Store {
            place: out_tid(),
            value: lost,
        }]),
    }
}

#[test]
fn a_weak_compare_exchange_may_fail_although_the_value_matches() {
    let k = weak_kernel(4, vec![weak(c(0), c(1), Relaxed), record()]);
    let [_, flag, out] = words(&k);
    assert_eq!(flag[0], 0, "each thread's first try is spurious");
    assert_eq!(
        out,
        vec![100; 4],
        "old equals expected, so only `stored` tells"
    );
}

#[test]
fn a_mismatch_is_not_stored_and_hands_back_the_value() {
    let k = weak_kernel(4, vec![weak(c(7), c(1), Relaxed), record()]);
    let [_, flag, out] = words(&k);
    assert_eq!((flag[0], out), (0, vec![100; 4]));
}

/// `local1 = 0; loop { weak(flag, local1, local1 + 1); if stored break; local1 = old }`.
fn weak_increment(order: MemoryOrder) -> Vec<Stmt> {
    let next = ScalarExpr::Add(Box::new(local(1)), Box::new(c(1)));
    vec![
        Stmt::Let {
            local: 1,
            init: c(0),
        },
        Stmt::While {
            cond: c(1),
            body: Block(vec![
                weak(local(1), next, order),
                when(local(2), vec![Stmt::Break]),
                Stmt::Assign {
                    local: 1,
                    value: local(0),
                },
            ]),
        },
    ]
}

#[test]
fn a_retry_loop_counts_every_thread() {
    let k = weak_kernel(4, weak_increment(Relaxed));
    let [_, flag, _] = words(&k);
    assert_eq!(flag[0], 4);
}

/// Block 0 stores the data and then `publish`es the flag; block 1 spins on it and copies the data.
fn handoff(publish: Vec<Stmt>) -> KernelFn {
    let mut first = vec![Stmt::Store {
        place: at(0),
        value: c(42),
    }];
    first.extend(publish);
    let mut k = weak_kernel(
        1,
        vec![
            when(block_is(0), first),
            when(block_is(1), {
                let mut spin = consume();
                // local 1 takes the data
                spin.truncate(3);
                spin
            }),
        ],
    );
    k.launch = Some(LaunchShape::new([1, 1, 1], [2, 1, 1]).with_subgroup(4, 4));
    k
}

#[test]
fn weak_compare_exchange_order_across_blocks() {
    let flag_up = Stmt::AtomicRmw {
        op: AtomicOp::Exchange,
        place: at(1),
        value: c(1),
        old: None,
        order: Relaxed,
        scope: DEV,
    };
    let once = handoff(vec![weak(c(0), c(1), Release), flag_up]);
    assert_eq!(run(&once), Err(KernelTrap::DataRace));
    assert_eq!(run(&handoff(weak_increment(Release))), Ok(42));
}

#[test]
fn a_barrier_under_stored_is_divergent() {
    let k = weak_kernel(
        4,
        vec![
            weak(c(0), c(1), Relaxed),
            when(local(2), vec![Stmt::barrier(Scope::Block)]),
        ],
    );
    assert!(check_kernel(&k).is_err());
}

#[test]
fn a_float_element_and_a_non_bool_flag_are_refused() {
    let mut k = weak_kernel(1, vec![weak(c(0), c(1), Relaxed)]);
    assert_eq!(check_kernel(&k), Ok(()));
    let wrong_flag = Stmt::AtomicCasWeak {
        place: at(1),
        expected: c(0),
        desired: c(1),
        old: None,
        stored: 0,
        order: Relaxed,
        failure: Relaxed,
        scope: DEV,
    };
    k.body = Block(vec![wrong_flag]);
    assert!(check_kernel(&k).is_err());
}

/// A weak compare-exchange expecting 99 (never the flag's value, so it always fails) with the two orders given.
fn failing(order: MemoryOrder, failure: MemoryOrder) -> Stmt {
    Stmt::AtomicCasWeak {
        place: at(1),
        expected: c(99),
        desired: c(5),
        old: Some(0),
        stored: 2,
        order,
        failure,
        scope: DEV,
    }
}

/// Block 0 stores the data and raises the flag with a `Release` exchange; block 1 spins on a failing weak
/// compare-exchange of the given orders until it sees the flag, then copies the data out.
fn failure_handoff(order: MemoryOrder, failure: MemoryOrder) -> KernelFn {
    let seen = ScalarExpr::Binary(BinaryOp::CmpEq, Box::new(local(0)), Box::new(c(1)));
    let raise = Stmt::AtomicRmw {
        op: AtomicOp::Exchange,
        place: at(1),
        value: c(1),
        old: None,
        order: Release,
        scope: DEV,
    };
    let consume = vec![
        Stmt::While {
            cond: c(1),
            body: Block(vec![failing(order, failure), when(seen, vec![Stmt::Break])]),
        },
        Stmt::Load {
            local: 1,
            place: at(0),
        },
        Stmt::Store {
            place: at(2),
            value: local(1),
        },
    ];
    let mut k = weak_kernel(
        1,
        vec![
            when(
                block_is(0),
                vec![
                    Stmt::Store {
                        place: at(0),
                        value: c(42),
                    },
                    raise,
                ],
            ),
            when(block_is(1), consume),
        ],
    );
    k.launch = Some(LaunchShape::new([1, 1, 1], [2, 1, 1]).with_subgroup(4, 4));
    k
}

/// The load of a failed exchange acquires by the failure order, whatever the order when it stores.
#[test]
fn the_failure_order_decides_what_a_failed_exchange_acquires() {
    for failure in [Acquire, MemoryOrder::SeqCst] {
        assert_eq!(
            run(&failure_handoff(Relaxed, failure)),
            Ok(42),
            "{failure:?}"
        );
    }
    // an acquire order when it stores does not help a load that failed
    assert_eq!(
        run(&failure_handoff(Acquire, Relaxed)),
        Err(KernelTrap::DataRace)
    );
    assert_eq!(
        run(&failure_handoff(MemoryOrder::AcqRel, Relaxed)),
        Err(KernelTrap::DataRace)
    );
}

#[test]
fn a_failure_order_that_releases_is_refused() {
    for failure in [Release, MemoryOrder::AcqRel] {
        let k = weak_kernel(1, vec![failing(Relaxed, failure)]);
        assert!(check_kernel(&k).is_err(), "{failure:?}");
    }
    for failure in [Relaxed, Acquire, MemoryOrder::SeqCst] {
        let k = weak_kernel(1, vec![failing(Relaxed, failure)]);
        assert_eq!(check_kernel(&k), Ok(()), "{failure:?}");
    }
}

/// Block 1 spins on a weak compare-exchange of the flag (`Acquire` on success, `failure` on failure) and reads `data` after
/// every attempt, the failed ones included; block 0 publishes `data` with a `Release` exchange. The first attempt that finds
/// the flag set fails spuriously, once per thread and statement, so a read after it has only what the failure order gave.
fn spin_reading_each_attempt(failure: MemoryOrder) -> Stmt {
    Stmt::While {
        cond: c(1),
        body: Block(vec![
            Stmt::AtomicCasWeak {
                place: at(1),
                expected: c(1),
                desired: c(1),
                old: Some(0),
                stored: 2,
                order: Acquire,
                failure,
                scope: DEV,
            },
            Stmt::Load {
                local: 1,
                place: at(0),
            },
            when(
                ScalarExpr::Local(2),
                vec![
                    Stmt::Store {
                        place: at(2),
                        value: ScalarExpr::Local(1),
                    },
                    Stmt::Break,
                ],
            ),
        ]),
    }
}

fn weak_spin_reading_each_attempt(failure: MemoryOrder) -> KernelFn {
    let consume = vec![spin_reading_each_attempt(failure)];
    let params = vec![
        Param::buffer("data", I32, BufferRole::ReadWrite, Some(1)),
        Param::buffer("flag", I32, BufferRole::ReadWrite, Some(1)),
        Param::buffer("out", I32, BufferRole::ReadWrite, Some(1)),
    ];
    let locals = vec![
        LocalDecl::scalar(I32),
        LocalDecl::scalar(I32),
        LocalDecl::scalar(ElementKind::Bool),
    ];
    let launch = LaunchShape::new([1, 1, 1], [2, 1, 1]).with_subgroup(4, 4);
    KernelFn::new(
        "weak_spin",
        I32,
        params,
        locals,
        Block(vec![
            when(block_is(0), produce(Release)),
            when(block_is(1), consume),
        ]),
    )
    .with_launch(launch)
}

/// A spurious failure is a failure: it takes the failure order's acquire effect, not the statement's. With a `Relaxed`
/// failure order the read after it races the publisher; with `Acquire` it does not, and the retry then stores.
#[test]
fn a_spurious_failure_takes_the_failure_order_not_the_success_order() {
    assert_eq!(
        run(&weak_spin_reading_each_attempt(Relaxed)),
        Err(KernelTrap::DataRace),
        "a Relaxed failure acquires nothing"
    );
    assert_eq!(
        run(&weak_spin_reading_each_attempt(Acquire)),
        Ok(42),
        "an Acquire failure acquires what the Release exchange published"
    );
}
