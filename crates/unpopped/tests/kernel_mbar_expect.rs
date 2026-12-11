// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`MbarExpectTx`, `MbarTestWait` and `MbarInitFence` in the launch interpreter** (ROADMAP U89). Each behaviour has a
//! program that shows it and a control that does not: bytes announced without an arrival hold the phase open until they
//! are completed; a polling thread sees `true` only once the phase has completed, and is then ordered after the
//! producer's writes; a `false` answer orders nothing.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}
fn bar() -> Place {
    Place::Alloc {
        alloc: 0,
        index: u(0),
    }
}
fn data(i: i64) -> Place {
    Place::Alloc {
        alloc: 1,
        index: u(i),
    }
}
/// Run `body` in thread `t` only.
fn on(t: i64, body: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond: ScalarExpr::Binary(
            BinaryOp::CmpEq,
            Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))),
            Box::new(u(t)),
        ),
        then: Block(body),
        els: Block(vec![]),
    }
}
fn init(count: i64) -> Stmt {
    Stmt::MbarInit {
        bar: bar(),
        count: u(count),
    }
}
fn arrive(tx: Option<i64>) -> Stmt {
    Stmt::MbarArrive {
        bar: bar(),
        tx: tx.map(u),
    }
}
fn wait(parity: i64) -> Stmt {
    Stmt::MbarWait {
        bar: bar(),
        parity: u(parity),
    }
}
fn put(i: i64, v: i64) -> Stmt {
    Stmt::Store {
        place: data(i),
        value: u(v),
    }
}
/// `out[0] = data[0] + data[1]` (both elements are written before it by the scenarios that read two).
fn publish() -> Vec<Stmt> {
    vec![
        Stmt::Load {
            local: 0,
            place: data(0),
        },
        Stmt::Load {
            local: 1,
            place: data(1),
        },
        Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![u(0)],
            },
            value: ScalarExpr::Add(
                Box::new(ScalarExpr::Local(0)),
                Box::new(ScalarExpr::Local(1)),
            ),
        },
    ]
}

/// A block of `threads` threads with the barrier (Shared `u64`) as allocation 0 and two `u32` cells as allocation 1.
fn kernel(threads: u32, body: Vec<Stmt>) -> KernelFn {
    let mut k = KernelFn::new(
        "mbar",
        U32,
        vec![Param::buffer("out", U32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(U32), LocalDecl::scalar(U32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([threads, 1, 1], [1, 1, 1]));
    k.allocs = vec![
        AllocDecl::new(
            "bar",
            MemorySpace::Shared,
            ElementKind::U64,
            Extent::Static(1),
        ),
        AllocDecl::new("cells", MemorySpace::Shared, U32, Extent::Static(2)),
    ];
    k
}

fn run(k: &KernelFn) -> Result<u32, KernelTrap> {
    assert_eq!(check_kernel(k), Ok(()));
    let mut args = [KernelArg::Buffer(TypedBuffer::new(
        U32,
        vec![1],
        vec![1],
        vec![0; 4],
    ))];
    run_launch(k, &mut args)?;
    let KernelArg::Buffer(b) = &args[0] else {
        unreachable!("a buffer")
    };
    Ok(u32::from_le_bytes(b.bytes[..4].try_into().unwrap()))
}

/// Thread 0 initialises, everyone meets at a block barrier, then `rest` runs.
fn after_init(count: i64, mut rest: Vec<Stmt>) -> Vec<Stmt> {
    let mut body = vec![
        on(0, vec![init(count), put(0, 0), put(1, 0)]),
        Stmt::barrier(Scope::Block),
    ];
    body.append(&mut rest);
    body
}

/// Thread 0 (the consumer, first in the schedule) waits for `parity` then publishes the two cells.
fn consumer(parity: i64) -> Stmt {
    let mut then = vec![wait(parity)];
    then.extend(publish());
    on(0, then)
}

/// The local `kernel` does not declare: the `Bool` a `MbarTestWait` writes.
const DONE: u32 = 2;

fn expect(bytes: i64) -> Stmt {
    Stmt::MbarExpectTx {
        bar: bar(),
        bytes: u(bytes),
    }
}
fn complete(bytes: i64) -> Stmt {
    Stmt::MbarCompleteTx {
        bar: bar(),
        bytes: u(bytes),
    }
}
fn test_wait() -> Stmt {
    Stmt::MbarTestWait {
        bar: bar(),
        parity: u(0),
        result: DONE,
    }
}
fn with_flag(threads: u32, body: Vec<Stmt>) -> KernelFn {
    let mut k = kernel(threads, body);
    k.locals.push(LocalDecl::scalar(ElementKind::Bool));
    k
}
/// Poll until the phase completes.
fn poll() -> Vec<Stmt> {
    let leave = Stmt::If {
        cond: ScalarExpr::Local(DONE),
        then: Block(vec![Stmt::Break]),
        els: Block(vec![]),
    };
    vec![Stmt::While {
        cond: ScalarExpr::Binary(BinaryOp::CmpEq, Box::new(u(0)), Box::new(u(0))),
        body: Block(vec![test_wait(), leave]),
    }]
}

#[test]
fn expected_bytes_hold_the_phase_open_until_they_are_completed() {
    let program = |tail: Vec<Stmt>| {
        let producer = [vec![put(0, 21), put(1, 21), expect(4), arrive(None)], tail].concat();
        kernel(2, after_init(1, vec![consumer(0), on(1, producer)]))
    };
    assert_eq!(run(&program(vec![complete(4)])), Ok(42));
    assert_eq!(run(&program(vec![])), Err(KernelTrap::MbarrierDeadlock));
}

#[test]
fn a_poll_that_sees_the_phase_complete_is_ordered_after_the_producer() {
    let consumer = [poll(), publish()].concat();
    let k = with_flag(
        2,
        after_init(
            1,
            vec![
                on(0, consumer),
                on(1, vec![put(0, 21), put(1, 21), arrive(None)]),
            ],
        ),
    );
    assert_eq!(run(&k), Ok(42));
}

#[test]
fn a_false_answer_orders_nothing() {
    // the consumer asks once, gets `false`, and reads anyway
    let consumer = [vec![test_wait()], publish()].concat();
    let k = with_flag(
        2,
        after_init(
            1,
            vec![
                on(0, consumer),
                on(1, vec![put(0, 21), put(1, 21), arrive(None)]),
            ],
        ),
    );
    assert_eq!(run(&k), Err(KernelTrap::DataRace));
}

#[test]
fn the_answer_needs_a_bool_local() {
    let mut k = with_flag(1, after_init(1, vec![test_wait()]));
    assert_eq!(check_kernel(&k), Ok(()));
    k.locals[DONE as usize] = LocalDecl::scalar(U32);
    assert!(check_kernel(&k).is_err());
}

#[test]
fn an_init_fence_changes_nothing_in_the_interpreter() {
    let k = kernel(
        2,
        after_init(
            1,
            vec![
                Stmt::MbarInitFence,
                consumer(0),
                on(1, vec![put(0, 21), put(1, 21), arrive(None)]),
            ],
        ),
    );
    assert_eq!(run(&k), Ok(42));
}
