// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`Stmt::ReadCounter`** (union rows CUDA 90, CuTe 28, Mojo 2, Slang 56, ThunderKittens 44): the multiprocessor id, the cycle counter
//! and the global timer. Only an NVIDIA emitter lowers it, so these tests pin what `unpopped` itself owes: the checker's
//! type and divergence rules, and the reference interpreter refusing it by name.

use unpopped::exec::{LaunchShape, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, HardwareCounter, KernelError, KernelFn, LocalDecl, Stmt, check_kernel,
};
use unpopped::oracle::kernel_eval::KernelTrap;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const ALL: [HardwareCounter; 4] = [
    HardwareCounter::SmId,
    HardwareCounter::SmCount,
    HardwareCounter::Clock,
    HardwareCounter::GlobalTimer,
];

fn kernel(counter: HardwareCounter, local: ElementKind) -> KernelFn {
    KernelFn::new(
        "counter",
        ElementKind::U32,
        vec![],
        vec![LocalDecl::scalar(local)],
        Block(vec![Stmt::ReadCounter { counter, result: 0 }]),
    )
    .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]))
}

#[test]
fn each_counter_has_its_own_result_type() {
    for counter in ALL {
        let right = counter.result_type();
        let wrong = if right == ElementKind::U32 {
            ElementKind::U64
        } else {
            ElementKind::U32
        };
        assert_eq!(check_kernel(&kernel(counter, right)), Ok(()), "{counter:?}");
        assert!(
            check_kernel(&kernel(counter, wrong)).is_err(),
            "{counter:?}"
        );
    }
}

#[test]
fn a_barrier_under_a_branch_on_a_counter_is_divergent() {
    let mut k = kernel(HardwareCounter::SmId, ElementKind::U32);
    k.body.0.push(Stmt::If {
        cond: ScalarExpr::Local(0),
        then: Block(vec![Stmt::barrier(Scope::Block)]),
        els: Block(vec![]),
    });
    assert_eq!(check_kernel(&k), Err(KernelError::BarrierDivergent));
}

#[test]
fn the_reference_interpreter_refuses_it_by_name() {
    for counter in ALL {
        let refused = run_launch(&kernel(counter, counter.result_type()), &mut []);
        assert!(
            matches!(refused, Err(KernelTrap::Unsupported(what)) if what.contains("Stmt::ReadCounter")),
            "{counter:?}: {refused:?}"
        );
    }
}

/// A shader clock is used as a difference of two reads: both are `U64`, so the elapsed count is one too (Slang row 56).
#[test]
fn two_clock_reads_subtract_to_an_elapsed_count() {
    let read = |result| Stmt::ReadCounter {
        counter: HardwareCounter::Clock,
        result,
    };
    let elapsed = ScalarExpr::Sub(
        Box::new(ScalarExpr::Local(1)),
        Box::new(ScalarExpr::Local(0)),
    );
    let mut k = kernel(HardwareCounter::Clock, ElementKind::U64);
    k.locals = vec![LocalDecl::scalar(ElementKind::U64); 3];
    k.body = Block(vec![
        read(0),
        read(1),
        Stmt::Let {
            local: 2,
            init: elapsed,
        },
    ]);
    assert_eq!(check_kernel(&k), Ok(()));
}
