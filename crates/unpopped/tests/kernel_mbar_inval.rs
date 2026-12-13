// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`Stmt::MbarInval` in the launch interpreter** (union row Triton 57: `mbarrier.inval`). An invalidated barrier
//! behaves as one that was never initialised, until it is initialised again.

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

fn init() -> Stmt {
    Stmt::MbarInit {
        bar: bar(),
        count: cu(1),
    }
}

fn arrive() -> Stmt {
    Stmt::MbarArrive {
        bar: bar(),
        tx: None,
    }
}

fn inval() -> Stmt {
    Stmt::MbarInval { bar: bar() }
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

fn misused(body: Vec<Stmt>) -> String {
    match run(body) {
        Err(KernelTrap::MbarrierMisuse { what }) => what.to_string(),
        other => panic!("expected an mbarrier misuse, got {other:?}"),
    }
}

#[test]
fn an_invalidated_barrier_can_be_initialised_again() {
    assert_eq!(run(vec![init(), arrive(), inval()]), Ok(()));
    assert_eq!(run(vec![init(), inval(), init(), arrive()]), Ok(()));
}

#[test]
fn a_use_after_inval_or_an_inval_of_nothing_is_a_misuse() {
    assert!(misused(vec![init(), inval(), arrive()]).contains("before it was initialised"));
    assert!(misused(vec![inval()]).contains("before it was initialised"));
    assert!(misused(vec![init(), inval(), inval()]).contains("before it was initialised"));
}
