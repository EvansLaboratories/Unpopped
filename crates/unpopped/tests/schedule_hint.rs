// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::ScheduleHint` (ROADMAP U55, `docs/options-u55-scheduling-hints.md`): a non-semantic scheduling hint. The oracle runs a kernel with
//! hints to the same bytes as without them (the hint orders nothing and means nothing), `check_kernel` refuses only a group of no
//! instructions, a hint is accepted in divergent control, and the statement round-trips through serde.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, ScheduleHint, Stmt, Unroll,
    check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{F32, U32};

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn at(buffer: u32, i: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![i],
    }
}

/// `out[t] = in[t] + 1`, with `hints` interleaved.
fn kernel(hints: Vec<Stmt>) -> KernelFn {
    let mut body = vec![Stmt::Load {
        local: 0,
        place: at(0, tid()),
    }];
    body.extend(hints.iter().cloned());
    body.push(Stmt::Store {
        place: at(1, tid()),
        value: ScalarExpr::Add(
            Box::new(ScalarExpr::Local(0)),
            Box::new(ScalarExpr::Const(1.0)),
        ),
    });
    body.extend(hints);
    KernelFn::new(
        "hint",
        F32,
        vec![
            Param::buffer("in", F32, BufferRole::Read, Some(1)),
            Param::buffer("out", F32, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(F32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([8, 1, 1], [1, 1, 1]))
}

fn run(k: &KernelFn) -> Vec<u8> {
    assert_eq!(check_kernel(k), Ok(()), "well formed");
    let data: Vec<f32> = (0..8).map(|i| i as f32 * 1.5).collect();
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[8], &data)),
        KernelArg::Buffer(TypedBuffer::from_f32(&[8], &[0.0; 8])),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[1] else {
        unreachable!()
    };
    o.bytes.clone()
}

fn hint(h: ScheduleHint) -> Stmt {
    Stmt::ScheduleHint { hint: h }
}

#[test]
fn a_kernel_with_hints_computes_the_same_bytes_as_without_them() {
    let plain = run(&kernel(vec![]));
    for hints in [
        vec![hint(ScheduleHint::Barrier { mask: 0 })],
        vec![hint(ScheduleHint::Barrier { mask: 0x7f })],
        vec![
            hint(ScheduleHint::Barrier { mask: 0xffff_ffff }),
            hint(ScheduleHint::GroupBarrier {
                mask: 0x7f,
                size: 4,
                id: 2,
            }),
        ],
    ] {
        assert_eq!(run(&kernel(hints.clone())), plain, "{hints:?}");
    }
}

#[test]
fn a_hint_is_accepted_in_divergent_control_and_a_group_of_no_instructions_is_refused() {
    // divergent control: only some threads reach it; a hint has no uniformity requirement
    let divergent = Stmt::If {
        cond: ScalarExpr::Binary(
            unpopped::ir::BinaryOp::CmpLt,
            Box::new(tid()),
            Box::new(ScalarExpr::ConstInt(3, U32)),
        ),
        then: Block(vec![hint(ScheduleHint::Barrier { mask: 1 })]),
        els: Block(vec![]),
    };
    assert_eq!(check_kernel(&kernel(vec![divergent])), Ok(()));
    // accepted control and the refusal beside it
    assert_eq!(
        check_kernel(&kernel(vec![hint(ScheduleHint::GroupBarrier {
            mask: 1,
            size: 1,
            id: 0
        })])),
        Ok(())
    );
    assert!(matches!(
        check_kernel(&kernel(vec![hint(ScheduleHint::GroupBarrier {
            mask: 1,
            size: 0,
            id: 0
        })])),
        Err(KernelError::ScheduleHint { .. })
    ));
}

#[test]
fn a_hint_round_trips_through_serde() {
    let k = kernel(vec![hint(ScheduleHint::GroupBarrier {
        mask: 0x7f,
        size: 2,
        id: 9,
    })]);
    let text = serde_json::to_string(&k).unwrap();
    assert!(text.contains("ScheduleHint"), "{text}");
    assert_eq!(serde_json::from_str::<KernelFn>(&text).unwrap(), k);
}

fn loop_hint(stages: Option<u32>) -> Stmt {
    hint(ScheduleHint::Loop {
        stages,
        flatten: true,
        disallow_acc_multi_buffer: true,
        disable_licm: true,
    })
}

/// `out[t] = in[t] + 1` stored by the one iteration of a loop that carries `hints`.
fn looped(hints: Vec<Stmt>) -> KernelFn {
    let mut k = kernel(vec![]);
    let mut body = hints;
    body.append(&mut k.body.0);
    k.locals.push(LocalDecl::scalar(U32));
    k.body = Block(vec![Stmt::For {
        local: 1,
        start: ScalarExpr::ConstInt(0, U32),
        end: ScalarExpr::ConstInt(1, U32),
        step: ScalarExpr::ConstInt(1, U32),
        body: Block(body),
        unroll: Unroll::None,
    }]);
    k
}

#[test]
fn a_loop_hint_changes_no_result_and_round_trips() {
    let hinted = looped(vec![loop_hint(Some(3)), loop_hint(None)]);
    assert_eq!(run(&hinted), run(&looped(vec![])));
    let json = serde_json::to_string(&hinted).expect("serializes");
    let back: KernelFn = serde_json::from_str(&json).expect("loads");
    assert_eq!(back, hinted);
}

#[test]
fn a_warp_specialize_hint_changes_no_result_and_round_trips() {
    let ws = || hint(ScheduleHint::LoopWarpSpecialize);
    let hinted = looped(vec![ws(), loop_hint(Some(2)), ws()]);
    assert_eq!(check_kernel(&hinted), Ok(()));
    assert_eq!(run(&hinted), run(&looped(vec![])));
    let back: KernelFn = serde_json::from_str(&serde_json::to_string(&hinted).unwrap()).unwrap();
    assert_eq!(back, hinted);
}

#[test]
fn a_warp_specialize_hint_outside_a_loop_is_refused() {
    let k = kernel(vec![hint(ScheduleHint::LoopWarpSpecialize)]);
    assert!(
        matches!(check_kernel(&k), Err(KernelError::ScheduleHint { .. })),
        "{:?}",
        check_kernel(&k)
    );
}

#[test]
fn a_loop_hint_outside_a_loop_or_with_no_stage_is_refused() {
    for k in [
        kernel(vec![loop_hint(None)]),
        looped(vec![loop_hint(Some(0))]),
    ] {
        assert!(
            matches!(check_kernel(&k), Err(KernelError::ScheduleHint { .. })),
            "{:?}",
            check_kernel(&k)
        );
    }
}

#[test]
fn an_interleave_changes_no_byte_and_needs_two_phases() {
    let interleave = |phases| vec![hint(ScheduleHint::Interleave { phases })];
    assert_eq!(run(&kernel(interleave(2))), run(&kernel(vec![])));
    assert_eq!(check_kernel(&kernel(interleave(8))), Ok(()));
    for phases in [0, 1] {
        assert!(
            matches!(
                check_kernel(&kernel(interleave(phases))),
                Err(KernelError::ScheduleHint { .. })
            ),
            "{phases}"
        );
    }
}
