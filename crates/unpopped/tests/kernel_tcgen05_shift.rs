// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`tcgen05.shift`** (`Stmt::Tcgen05Shift`, ROADMAP U98): the checker's rules, each with the form that breaks it
//! beside one that is admitted, and what the interpreter runs, traps on and refuses. Which cells move where is a unit
//! test beside the interpreter.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{Block, KernelError, KernelFn, Stmt, check_kernel};
use unpopped::oracle::kernel_eval::KernelTrap;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{F32, U32};

fn u(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, U32)
}

fn shift(lane: i128, col: i128, two_block: bool) -> Stmt {
    Stmt::Tcgen05Shift {
        d: 0,
        lane: u(lane),
        col: u(col),
        two_block,
    }
}

fn thread0(body: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond: ScalarExpr::Binary(
            BinaryOp::CmpEq,
            Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))),
            Box::new(u(0)),
        ),
        then: Block(body),
        els: Block(vec![]),
    }
}

/// `body` over 32 columns of tensor memory (0), one warp per block, with two-block clusters.
fn kernel(body: Vec<Stmt>) -> KernelFn {
    KernelFn::new("shift", F32, vec![], vec![], Block(body))
        .with_launch(
            LaunchShape::new([32, 1, 1], [2, 1, 1])
                .with_subgroup(32, 32)
                .with_cluster([2, 1, 1]),
        )
        .with_allocs(vec![AllocDecl::new(
            "tmem",
            MemorySpace::Tensor,
            F32,
            Extent::Static(128 * 32),
        )])
}

/// `body` run by thread 0 between the warp's allocation of the tensor memory and its release.
fn allocated(body: Vec<Stmt>) -> KernelFn {
    kernel(vec![
        Stmt::Tcgen05Alloc { d: 0, ncols: 32 },
        thread0(body),
        Stmt::Tcgen05Dealloc { d: 0, ncols: 32 },
    ])
}

fn refusal(k: &KernelFn) -> &'static str {
    match check_kernel(k) {
        Err(KernelError::Tcgen05Unsupported { what }) => what,
        other => panic!("want a tcgen05 refusal, got {other:?}"),
    }
}

#[test]
fn a_shift_is_admitted_with_one_block_and_with_two() {
    for two_block in [false, true] {
        let k = kernel(vec![thread0(vec![shift(0, 0, two_block)])]);
        assert_eq!(check_kernel(&k), Ok(()), "two_block {two_block}");
    }
}

#[test]
fn the_allocation_must_be_tensor_memory_of_at_least_8_columns() {
    for (columns, admitted) in [(4, false), (8, true)] {
        let mut k = kernel(vec![thread0(vec![shift(0, 0, false)])]);
        k.allocs[0].extent = Extent::Static(128 * columns);
        if admitted {
            assert_eq!(check_kernel(&k), Ok(()));
        } else {
            assert!(refusal(&k).contains("fewer than 8 columns"));
        }
    }
    let mut k = kernel(vec![thread0(vec![shift(0, 0, false)])]);
    k.allocs[0].space = MemorySpace::Shared;
    assert!(refusal(&k).contains("not a Tensor allocation"));
}

#[test]
fn the_lane_and_the_column_are_integers() {
    for which in 0..2 {
        let mut st = shift(0, 0, false);
        let Stmt::Tcgen05Shift { lane, col, .. } = &mut st else {
            panic!("a shift");
        };
        *(if which == 0 { lane } else { col }) = ScalarExpr::Const(0.0);
        assert!(refusal(&kernel(vec![thread0(vec![st])])).contains("not an integer"));
    }
}

#[test]
fn two_blocks_need_an_even_cluster_and_one_block_does_not() {
    for two_block in [false, true] {
        let mut k = kernel(vec![thread0(vec![shift(0, 0, two_block)])]);
        k.launch.as_mut().expect("a launch").cluster = None;
        if two_block {
            assert!(refusal(&k).contains("even number"));
        } else {
            assert_eq!(check_kernel(&k), Ok(()));
        }
    }
}

/// PTX: every `tcgen05` instruction of a kernel takes the same `.cta_group`.
#[test]
fn the_cta_group_of_two_shifts_must_agree() {
    for (first, second) in [(false, true), (true, false)] {
        let k = kernel(vec![thread0(vec![shift(0, 0, first), shift(0, 0, second)])]);
        assert!(refusal(&k).contains("same cta_group"), "{first} {second}");
    }
}

#[test]
fn the_interpreter_runs_a_shift_of_allocated_tensor_memory() {
    for (lane, col) in [(0, 0), (32, 8), (96, 24)] {
        let k = allocated(vec![shift(lane, col, false)]);
        assert_eq!(check_kernel(&k), Ok(()));
        run_launch(&k, &mut []).unwrap_or_else(|e| panic!("lane {lane} col {col}: {e:?}"));
    }
}

#[test]
fn a_lane_that_is_not_a_multiple_of_32_below_128_traps() {
    for lane in [1, 16, 128] {
        match run_launch(&allocated(vec![shift(lane, 0, false)]), &mut []) {
            Err(KernelTrap::TmemMisuse { what }) => assert!(what.contains("lane"), "{what}"),
            other => panic!("lane {lane}: want a trap, got {other:?}"),
        }
    }
}

#[test]
fn a_strip_that_runs_past_the_last_column_traps() {
    assert!(matches!(
        run_launch(&allocated(vec![shift(0, 25, false)]), &mut []),
        Err(KernelTrap::AllocOutOfBounds { alloc: 0 })
    ));
}

#[test]
fn a_shift_of_tensor_memory_that_is_not_allocated_traps() {
    assert!(matches!(
        run_launch(&kernel(vec![thread0(vec![shift(0, 0, false)])]), &mut []),
        Err(KernelTrap::TmemMisuse { .. })
    ));
}

/// Two threads that shift the same strip with nothing between them race.
#[test]
fn two_threads_shifting_one_strip_race() {
    let k = kernel(vec![
        Stmt::Tcgen05Alloc { d: 0, ncols: 32 },
        Stmt::barrier(Scope::Block),
        shift(0, 0, false),
    ]);
    assert!(matches!(
        run_launch(&k, &mut []),
        Err(KernelTrap::DataRace { .. })
    ));
}

#[test]
fn the_interpreter_refuses_the_two_block_form_by_name() {
    match run_launch(&kernel(vec![thread0(vec![shift(0, 0, true)])]), &mut []) {
        Err(KernelTrap::Unsupported(why)) => assert!(why.contains("Tcgen05Shift"), "{why}"),
        other => panic!("want a refusal by name, got {other:?}"),
    }
}
