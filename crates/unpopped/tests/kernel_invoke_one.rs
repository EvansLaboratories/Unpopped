// SPDX-License-Identifier: MIT OR Apache-2.0
//! `invoke_one` as a front end writes it: `if (LaneId == 0)`, accepted only where every lane of the subgroup reaches it.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped::kernel_invoke::{InvokeOneDecline, check_invoke_one, invoke_one};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, U32};

/// Lanes per subgroup, and the threads of the one block: three subgroups.
const N: u32 = 4;
const THREADS: u32 = 12;

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn cu(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, ElementKind::U32)
}

fn bin(op: BinaryOp, a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Binary(op, Box::new(a), Box::new(b))
}

/// `out[tid] = tid + 1`.
fn call() -> Stmt {
    invoke_one(Block(vec![Stmt::Store {
        place: Place::Logical {
            buffer: 0,
            coords: vec![tid()],
        },
        value: ScalarExpr::Add(Box::new(tid()), Box::new(cu(1))),
    }]))
}

fn kernel(body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "invoke_one",
        U32,
        vec![Param::buffer("out", U32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(U32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([THREADS, 1, 1], [1, 1, 1]).with_subgroup(N, N))
}

fn when(cond: ScalarExpr, then: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond,
        then: Block(then),
        els: Block(vec![]),
    }
}

fn run(k: &KernelFn) -> Vec<u32> {
    let buf = TypedBuffer::new(
        U32,
        vec![i64::from(THREADS)],
        vec![1],
        vec![0u8; 4 * THREADS as usize],
    );
    let mut args = vec![KernelArg::Buffer(buf)];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(b) = &args[0] else {
        unreachable!()
    };
    b.bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// What "one thread of each subgroup runs it, the first" leaves in `out`.
fn reference() -> Vec<u32> {
    (0..THREADS)
        .map(|t| if t % N == 0 { t + 1 } else { 0 })
        .collect()
}

#[test]
fn one_lane_of_each_subgroup_runs_the_body() {
    let k = kernel(vec![call()]);
    assert_eq!(check_invoke_one(&k, &call()), Ok(()));
    assert_eq!(run(&k), reference());
}

#[test]
fn without_the_lane_condition_every_lane_runs_the_body() {
    let Stmt::If { then, .. } = call() else {
        unreachable!("invoke_one is an If")
    };
    assert_ne!(run(&kernel(then.0)), reference());
}

#[test]
fn a_call_under_a_condition_every_lane_of_a_subgroup_agrees_on_is_accepted() {
    // `tid / 4 == 1`: the second subgroup, all of it
    let warp = ScalarExpr::Div(Box::new(tid()), Box::new(cu(i128::from(N))));
    let k = kernel(vec![when(bin(BinaryOp::CmpEq, warp, cu(1)), vec![call()])]);
    assert_eq!(check_invoke_one(&k, &call()), Ok(()));
    let mut want = vec![0; THREADS as usize];
    want[4] = 5;
    assert_eq!(run(&k), want);
}

fn divergent() -> Result<(), InvokeOneDecline> {
    Err(InvokeOneDecline::Kernel(KernelError::BarrierDivergent))
}

#[test]
fn a_call_only_some_lanes_reach_is_declined() {
    // lanes 1.. of the first subgroup: lane 0 is not among them, so the lowering would run nothing
    let k = kernel(vec![when(bin(BinaryOp::CmpLt, cu(0), tid()), vec![call()])]);
    assert_eq!(check_invoke_one(&k, &call()), divergent());
}

#[test]
fn a_call_inside_another_is_declined() {
    let outer = invoke_one(Block(vec![call()]));
    assert_eq!(check_invoke_one(&kernel(vec![outer]), &call()), divergent());
}

#[test]
fn one_bad_site_of_two_is_enough() {
    let k = kernel(vec![
        call(),
        when(bin(BinaryOp::CmpLt, cu(0), tid()), vec![call()]),
    ]);
    assert_eq!(check_invoke_one(&k, &call()), divergent());
}

#[test]
fn a_call_after_some_lanes_returned_is_declined() {
    let k = kernel(vec![
        when(bin(BinaryOp::CmpEq, tid(), cu(0)), vec![Stmt::Return]),
        call(),
    ]);
    assert_eq!(
        check_invoke_one(&k, &call()),
        Err(InvokeOneDecline::Kernel(KernelError::CollectiveAfterReturn))
    );
}

#[test]
fn a_kernel_without_the_call_is_not_reported_as_checked() {
    assert_eq!(
        check_invoke_one(&kernel(vec![]), &call()),
        Err(InvokeOneDecline::NotInKernel)
    );
}
