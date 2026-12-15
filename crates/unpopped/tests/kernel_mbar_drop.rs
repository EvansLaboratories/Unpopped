// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`Stmt::MbarArriveDrop` in the launch interpreter** (union row CUDA 21: `mbarrier.arrive_drop`). It is an arrival
//! that also lowers the arrival count every later phase expects; it counts threads only.

use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, KernelFn, Module, Place, Stmt, check_module};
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
