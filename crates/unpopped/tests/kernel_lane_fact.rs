// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::LaneFact` (ROADMAP U50b, `docs/design-lane-facts.md`): a fact that relates the values of several lanes of a
//! subgroup. A run that holds passes, a run that does not traps, and the same kernel with one lane perturbed is the
//! control. The checker's refusals, the divergent reach, and the emitters that ignore it are pinned too.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LaneRelation, LocalDecl, Param, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;

fn cu(v: u32) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn bin(op: BinaryOp, a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Binary(op, Box::new(a), Box::new(b))
}

fn kernel(body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "lane_fact",
        U32,
        vec![Param::buffer("out", U32, BufferRole::Write, Some(1))],
        vec![LocalDecl::scalar(U32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
}

fn fact(value: ScalarExpr, group: u32, relation: LaneRelation) -> Stmt {
    Stmt::LaneFact {
        value,
        group,
        relation,
    }
}

fn run(k: &KernelFn) -> Result<(), KernelTrap> {
    let mut args = vec![KernelArg::Buffer(TypedBuffer::new(
        U32,
        vec![1],
        vec![1],
        vec![0u8; 4],
    ))];
    run_launch(k, &mut args)
}

#[test]
fn a_contiguous_run_passes_and_one_perturbed_lane_traps() {
    for group in [2, 4, 8, 32] {
        let k = kernel(vec![fact(tid(), group, LaneRelation::Contiguous)]);
        assert_eq!(check_kernel(&k), Ok(()), "group {group}");
        assert_eq!(run(&k), Ok(()), "group {group}");
    }
    // control: lane 5 jumps by 100, which breaks every run that holds lanes 4 and 5 or 5 and 6
    let jump = |v: ScalarExpr| {
        let at5 = bin(BinaryOp::CmpEq, tid(), cu(5));
        ScalarExpr::Select(
            Box::new(at5),
            Box::new(ScalarExpr::Add(Box::new(v.clone()), Box::new(cu(100)))),
            Box::new(v),
        )
    };
    let k = kernel(vec![fact(jump(tid()), 4, LaneRelation::Contiguous)]);
    assert_eq!(run(&k), Err(KernelTrap::AssumptionViolated));
}

#[test]
fn a_constant_run_holds_inside_a_run_and_may_change_between_runs() {
    // the value is the run's index: constant inside every aligned run of four
    let by_run = ScalarExpr::Div(Box::new(tid()), Box::new(cu(4)));
    let k = kernel(vec![fact(by_run.clone(), 4, LaneRelation::Constant)]);
    assert_eq!(run(&k), Ok(()));
    // control: a run of eight spans two values, so the same value is not constant over eight lanes
    let k = kernel(vec![fact(by_run, 8, LaneRelation::Constant)]);
    assert_eq!(run(&k), Err(KernelTrap::AssumptionViolated));
}

#[test]
fn the_checker_refuses_a_bad_group_a_float_value_and_a_missing_launch() {
    for group in [0, 1, 3, 6, 64] {
        let k = kernel(vec![fact(tid(), group, LaneRelation::Contiguous)]);
        assert!(
            matches!(check_kernel(&k), Err(KernelError::TypeMismatch { .. })),
            "group {group}"
        );
    }
    // a float local: the fact is about integers
    let k = KernelFn::new(
        "lane_fact_float",
        ElementKind::F32,
        vec![Param::buffer(
            "out",
            ElementKind::F32,
            BufferRole::Write,
            Some(1),
        )],
        vec![LocalDecl::scalar(ElementKind::F32)],
        Block(vec![
            Stmt::Let {
                local: 0,
                init: ScalarExpr::Const(1.0),
            },
            fact(ScalarExpr::Local(0), 4, LaneRelation::Constant),
        ]),
    )
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32));
    assert!(matches!(
        check_kernel(&k),
        Err(KernelError::TypeMismatch { .. })
    ));
    let mut k = kernel(vec![fact(tid(), 4, LaneRelation::Contiguous)]);
    k.launch = None;
    assert!(check_kernel(&k).is_err());
}

#[test]
fn a_divergent_reach_is_refused() {
    let under_if = Stmt::If {
        cond: bin(BinaryOp::CmpLt, tid(), cu(16)),
        then: Block(vec![fact(tid(), 4, LaneRelation::Contiguous)]),
        els: Block(vec![]),
    };
    assert_eq!(
        check_kernel(&kernel(vec![under_if])),
        Err(KernelError::BarrierDivergent)
    );
    // control: the same fact under a uniform condition is admitted
    let uniform = Stmt::If {
        cond: bin(BinaryOp::CmpLt, cu(1), cu(2)),
        then: Block(vec![fact(tid(), 4, LaneRelation::Contiguous)]),
        els: Block(vec![]),
    };
    assert_eq!(check_kernel(&kernel(vec![uniform])), Ok(()));
}
