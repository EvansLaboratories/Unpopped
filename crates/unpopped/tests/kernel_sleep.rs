// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP U48(b): `Stmt::Sleep` changes no byte, takes an unsigned duration, and evaluates it.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{F32, U32};

fn kernel(body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "sleep",
        F32,
        vec![Param::buffer("out", F32, BufferRole::ReadWrite, Some(1))],
        vec![],
        Block(body),
    )
    .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]))
}

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn store(nanos: Option<ScalarExpr>) -> KernelFn {
    let mut body: Vec<Stmt> = nanos
        .into_iter()
        .map(|nanos| Stmt::Sleep { nanos })
        .collect();
    body.push(Stmt::Store {
        place: Place::Logical {
            buffer: 0,
            coords: vec![tid()],
        },
        value: ScalarExpr::Const(7.0),
    });
    kernel(body)
}

fn run(k: &KernelFn) -> (Result<(), KernelTrap>, Vec<f64>) {
    let mut args = [KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[0.0; 4]))];
    let r = run_launch(k, &mut args);
    let KernelArg::Buffer(b) = &args[0] else {
        panic!("a buffer")
    };
    (r, b.to_f64_vec())
}

#[test]
fn a_sleep_changes_no_byte() {
    let with = run(&store(Some(tid())));
    assert_eq!(with.0, Ok(()));
    assert_eq!(with, run(&store(None)));
    assert_eq!(with.1, vec![7.0; 4]);
}

#[test]
fn a_float_duration_is_refused() {
    let e = check_kernel(&store(Some(ScalarExpr::Const(1.0)))).unwrap_err();
    assert!(format!("{e:?}").contains("Sleep duration"), "{e:?}");
}

#[test]
fn the_duration_is_evaluated() {
    // a remainder by zero in the duration must reach the oracle, as it would in any operand
    let zero = ScalarExpr::ConstInt(0, U32);
    let by_zero = ScalarExpr::Binary(BinaryOp::Rem, Box::new(tid()), Box::new(zero));
    assert!(run(&store(Some(by_zero))).0.is_err());
}
