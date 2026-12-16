// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`Stmt::MbarArriveDrop` in the launch interpreter** (union row CUDA 21: `mbarrier.arrive_drop`). It is an arrival
//! that also lowers the arrival count every later phase expects; it counts threads only.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{Block, KernelFn, LocalDecl, Module, Place, Stmt, check_module};
use unpopped::oracle::kernel_eval::KernelTrap;
use unpopped::oracle::kernel_launch::run_launch_module;
use unpopped_vocab::ElementKind::{U32, U64};

fn cu(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn bar() -> Place {
    Place::Alloc {
        alloc: 0,
        index: cu(0),
    }
}

fn init(count: i64) -> Stmt {
    Stmt::MbarInit {
        bar: bar(),
        count: cu(count),
    }
}

fn arrive() -> Stmt {
    Stmt::MbarArrive {
        bar: bar(),
        tx: None,
    }
}

fn drop_arrive() -> Stmt {
    Stmt::MbarArriveDrop { bar: bar() }
}

fn wait(parity: i64) -> Stmt {
    Stmt::MbarWait {
        bar: bar(),
        parity: cu(parity),
    }
}

/// One thread running `body` over one 64-bit `Shared` element.
fn run(body: Vec<Stmt>) -> Result<(), KernelTrap> {
    let k = KernelFn::new("main", U32, vec![], vec![], Block(body))
        .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
        .with_allocs(vec![AllocDecl::new(
            "bar",
            MemorySpace::Shared,
            U64,
            Extent::Static(1),
        )]);
    let m = Module::new(vec![k]);
    assert_eq!(check_module(&m, 0), Ok(()));
    run_launch_module(&m, 0, &mut [])
}

#[test]
fn a_dropped_arrival_lowers_the_count_of_every_later_phase() {
    // count 2: the drop is the first arrival, the next arrival completes phase 0, and the one after
    // completes phase 1 on its own, because the expected count is now 1
    let dropped = vec![init(2), drop_arrive(), arrive(), wait(0), arrive(), wait(1)];
    assert_eq!(run(dropped), Ok(()));
}

#[test]
fn the_control_without_a_drop_still_waits_for_the_second_arrival() {
    let kept = vec![init(2), arrive(), arrive(), wait(0), arrive(), wait(1)];
    assert!(matches!(run(kept), Err(KernelTrap::MbarrierDeadlock)));
}

#[test]
fn dropping_the_last_expected_arrival_leaves_nothing_to_arrive() {
    let r = run(vec![init(1), drop_arrive(), arrive()]);
    assert!(
        matches!(&r, Err(KernelTrap::MbarrierMisuse { what }) if what.contains("none pending")),
        "{r:?}"
    );
}

#[test]
fn a_drop_on_a_barrier_never_initialised_is_a_misuse() {
    let r = run(vec![drop_arrive()]);
    assert!(matches!(r, Err(KernelTrap::MbarrierMisuse { .. })), "{r:?}");
}

#[test]
fn a_drop_with_no_arrival_pending_is_a_misuse() {
    // count 1: the first drop leaves no arrival expected, so a second has none pending
    let r = run(vec![init(1), drop_arrive(), drop_arrive()]);
    assert!(
        matches!(&r, Err(KernelTrap::MbarrierMisuse { what }) if what.contains("none pending")),
        "{r:?}"
    );
}

#[test]
fn a_drop_that_is_the_last_arrival_completes_the_phase() {
    // count 2: one arrival, then the drop is the last expected one, so phase 0 is done and waiting on it returns
    assert_eq!(run(vec![init(2), arrive(), drop_arrive(), wait(0)]), Ok(()));
    // the control: with one arrival short the phase is not done
    assert!(matches!(
        run(vec![init(2), drop_arrive(), wait(0)]),
        Err(KernelTrap::MbarrierDeadlock)
    ));
}

fn on(t: i64, body: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond: ScalarExpr::Binary(
            BinaryOp::CmpEq,
            Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))),
            Box::new(cu(t)),
        ),
        then: Block(body),
        els: Block(vec![]),
    }
}

/// Thread 0 writes a `Shared` word and drops; thread 1 waits on the barrier and reads the word.
fn publish_through_a_drop(read_after_wait: bool) -> Result<(), KernelTrap> {
    let data = Place::Alloc {
        alloc: 1,
        index: cu(0),
    };
    let mut reader = Vec::new();
    if read_after_wait {
        reader.push(wait(0));
    }
    reader.push(Stmt::Load {
        local: 0,
        place: data.clone(),
    });
    let body = vec![
        on(0, vec![init(1)]),
        Stmt::barrier(Scope::Block),
        on(
            0,
            vec![
                Stmt::Store {
                    place: data,
                    value: cu(7),
                },
                drop_arrive(),
            ],
        ),
        on(1, reader),
    ];
    let k = KernelFn::new(
        "main",
        U32,
        vec![],
        vec![LocalDecl::scalar(U32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([2, 1, 1], [1, 1, 1]))
    .with_allocs(vec![
        AllocDecl::new("bar", MemorySpace::Shared, U64, Extent::Static(1)),
        AllocDecl::new("data", MemorySpace::Shared, U32, Extent::Static(1)),
    ]);
    let m = Module::new(vec![k]);
    assert_eq!(check_module(&m, 0), Ok(()));
    run_launch_module(&m, 0, &mut [])
}

#[test]
fn a_drop_publishes_what_the_dropping_thread_wrote() {
    assert_eq!(publish_through_a_drop(true), Ok(()));
}

#[test]
fn the_control_that_reads_without_waiting_races() {
    assert!(
        matches!(
            publish_through_a_drop(false),
            Err(KernelTrap::DataRace { .. })
        ),
        "{:?}",
        publish_through_a_drop(false)
    );
}
