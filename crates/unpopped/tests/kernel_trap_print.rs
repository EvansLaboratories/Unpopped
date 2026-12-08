// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP U48(c,d): `Stmt::Trap` and `Stmt::Print` (Slang union rows 45 and 61, Triton row 67). A `device_assert` is an
//! `If` over a `Print` and a `Trap`.

use unpopped::effects::effects;
use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, Param, Place, PrintPart, Stmt, check_kernel,
};
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped::oracle::{Printed, TypedBuffer, capture_prints};
use unpopped_vocab::ElementKind::{F32, U32};

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

/// `device_assert(tid < limit)`, then `out[tid] = 1.0`, in 4 threads.
fn asserting(limit: i64) -> KernelFn {
    let ok = ScalarExpr::Binary(
        BinaryOp::CmpLt,
        Box::new(tid()),
        Box::new(ScalarExpr::ConstInt(i128::from(limit), U32)),
    );
    let fail = vec![
        Stmt::Print {
            parts: vec![
                PrintPart::Text("bad tid ".into()),
                PrintPart::Value(tid()),
                PrintPart::Value(ScalarExpr::Const(0.5)),
            ],
        },
        Stmt::Trap,
    ];
    kernel(vec![
        Stmt::If {
            cond: ok,
            then: Block(vec![]),
            els: Block(fail),
        },
        Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![tid()],
            },
            value: ScalarExpr::Const(1.0),
        },
    ])
}

fn kernel(body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "trap_print",
        F32,
        vec![Param::buffer("out", F32, BufferRole::ReadWrite, Some(1))],
        vec![],
        Block(body),
    )
    .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]))
}

fn run(k: &KernelFn) -> Result<(), KernelTrap> {
    check_kernel(k).expect("checks");
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[0.0; 4]))];
    run_launch(k, &mut args)
}

#[test]
fn a_passing_assert_neither_prints_nor_traps() {
    let (r, printed) = capture_prints(|| run(&asserting(4)));
    assert_eq!(r, Ok(()));
    assert!(printed.is_empty());
}

#[test]
fn a_failing_assert_prints_then_traps_and_the_record_survives() {
    let (r, printed) = capture_prints(|| run(&asserting(3)));
    assert_eq!(r, Err(KernelTrap::DeviceTrap));
    assert_eq!(
        printed,
        vec![vec![
            Printed::Text("bad tid ".into()),
            Printed::Int(3),
            Printed::Float(0.5),
        ]]
    );
}

#[test]
fn every_thread_that_prints_leaves_a_record() {
    let k = kernel(vec![Stmt::Print {
        parts: vec![PrintPart::Value(tid())],
    }]);
    let (r, mut printed) = capture_prints(|| run(&k));
    assert_eq!(r, Ok(()));
    // no order across threads is promised, so compare as a set
    printed.sort_by_key(|p| format!("{p:?}"));
    let want: Vec<Vec<Printed>> = (0..4).map(|i| vec![Printed::Int(i)]).collect();
    assert_eq!(printed, want);
    // outside a capture the print is discarded, and a later capture does not see it
    assert_eq!(run(&k), Ok(()));
    assert!(capture_prints(|| ()).1.is_empty());
}

#[test]
fn a_print_of_an_undeclared_local_is_refused() {
    let k = kernel(vec![Stmt::Print {
        parts: vec![PrintPart::Value(ScalarExpr::Local(7))],
    }]);
    let r: Result<(), KernelError> = check_kernel(&k);
    assert!(r.is_err(), "{r:?}");
}

#[test]
fn effects_report_traps_and_prints() {
    let e = effects(&asserting(3));
    assert!(e.traps && e.prints);
    let quiet = effects(&kernel(vec![]));
    assert!(!quiet.traps && !quiet.prints);
}
