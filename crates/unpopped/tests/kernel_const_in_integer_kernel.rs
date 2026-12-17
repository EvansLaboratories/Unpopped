// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A bare float `Const` in a kernel whose compute type is an integer** (checker and oracle must agree). A literal typed by the
//! kernel's compute type is spelled `ConstInt` there; the oracle evaluates no float literal as an integer (it answers
//! `Unsupported("integer expression outside the v0 subset")`), yet the checker admits one as a buffer coordinate and a stored value
//! (a prefetch source takes one too, but the oracle never reads it, so nothing disagrees there). Each case below is a kernel
//! the checker admits and the oracle then declines, so each is RED until the checker refuses it (by name) or the oracle reads
//! an integer-valued literal; either closes it. The control beside them is the same kernel with `ConstInt`, which both accept.

use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::U32;

fn at(buffer: u32, coord: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![coord],
    }
}

/// `local0 = src[load_at]; out[0] = value` over a `U32` compute type.
fn kernel(load_at: ScalarExpr, value: ScalarExpr) -> KernelFn {
    let body = vec![
        Stmt::Load {
            local: 0,
            place: at(0, load_at),
        },
        Stmt::Store {
            place: at(1, ScalarExpr::ConstInt(0, U32)),
            value,
        },
    ];
    launched(body)
}

fn launched(body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "const_in_integer_kernel",
        U32,
        vec![
            Param::buffer("src", U32, BufferRole::Read, Some(1)),
            Param::buffer("out", U32, BufferRole::ReadWrite, Some(1)),
        ],
        vec![LocalDecl::scalar(U32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn run(k: &KernelFn) -> Result<u32, KernelTrap> {
    let words = (0..8u32).flat_map(|x| (x + 10).to_le_bytes()).collect();
    let mut args = [
        KernelArg::Buffer(TypedBuffer::new(U32, vec![8], vec![1], words)),
        KernelArg::Buffer(TypedBuffer::new(U32, vec![8], vec![1], vec![0; 32])),
    ];
    run_launch(k, &mut args)?;
    let KernelArg::Buffer(b) = &args[1] else {
        unreachable!("a buffer")
    };
    Ok(u32::from_le_bytes(b.bytes[0..4].try_into().unwrap()))
}

fn int(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, U32)
}

/// What the checker admits, the oracle must not decline for a reason the checker could have named.
fn assert_agree(k: &KernelFn, what: &str) {
    if check_kernel(k).is_err() {
        return;
    }
    let ran = run(k);
    assert!(
        !matches!(&ran, Err(KernelTrap::Unsupported(m)) if m.contains("integer expression")),
        "{what}: the checker admitted a kernel the oracle declines as {ran:?}"
    );
}

#[test]
fn the_control_with_integer_literals_is_admitted_and_runs() {
    let k = kernel(int(1), int(7));
    assert_eq!(check_kernel(&k), Ok(()));
    assert_eq!(run(&k), Ok(7));
}

#[test]
fn a_float_literal_as_a_buffer_coordinate_is_not_admitted_and_declined() {
    for c in [0.0, 1.0, 0.5, -1.0] {
        assert_agree(&kernel(ScalarExpr::Const(c), int(7)), &format!("coord {c}"));
    }
}

#[test]
fn a_float_literal_as_a_stored_value_is_not_admitted_and_declined() {
    for v in [1.0, 0.5, -1.0] {
        assert_agree(&kernel(int(0), ScalarExpr::Const(v)), &format!("value {v}"));
    }
}
