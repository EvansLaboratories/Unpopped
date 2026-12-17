// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`Bitcast` between a byte and `Fp8E4M3FN`** is a plain reinterpretation of the eight bits; a `Cast` of the result to `F32` is
//! the exact widening. All 256 byte patterns are checked against a decode written here (OCP E4M3: bias 7, no infinity, NaN at
//! exponent 15 with fraction 7, subnormals at exponent 0), and the other width pairs stay refused.

use unpopped::exec::LaunchShape;
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped::types::check_bitcast;
use unpopped_vocab::ElementKind::{F32, Fp8E4M3FN, I8, I32, U8, U16};

fn e4m3(b: u8) -> f32 {
    let (e, m) = (i32::from((b >> 3) & 0xF), f32::from(b & 7));
    let v = if e == 0xF && b & 7 == 7 {
        return f32::NAN;
    } else if e == 0 {
        m / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + m / 8.0) * 2f32.powi(e - 7)
    };
    if b >> 7 == 1 { -v } else { v }
}

fn widen(byte: u8, from: unpopped_vocab::ElementKind) -> KernelFn {
    let _ = byte;
    let at = |buffer| Place::Logical {
        buffer,
        coords: vec![ScalarExpr::ConstInt(0, I32)],
    };
    KernelFn::new(
        "widen",
        F32,
        vec![
            Param::buffer("src", from, BufferRole::Read, Some(1)),
            Param::buffer("out", F32, BufferRole::ReadWrite, Some(1)),
        ],
        vec![LocalDecl::scalar(from)],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: at(0),
            },
            Stmt::Store {
                place: at(1),
                value: ScalarExpr::Cast(
                    Box::new(ScalarExpr::Bitcast(
                        Box::new(ScalarExpr::Local(0)),
                        Fp8E4M3FN,
                    )),
                    CastSpec {
                        to: F32,
                        round: RoundMode::NearestEven,
                        sat: Saturation::Wrap,
                    },
                ),
            },
        ]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn run(from: unpopped_vocab::ElementKind, b: u8) -> f32 {
    let k = widen(b, from);
    check_kernel(&k).expect("well-formed");
    let mut args = [
        KernelArg::Buffer(TypedBuffer::new(from, vec![1], vec![1], vec![b])),
        KernelArg::Buffer(TypedBuffer::new(F32, vec![1], vec![1], vec![0; 4])),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[1] else {
        panic!("a buffer")
    };
    f32::from_le_bytes(o.bytes[..4].try_into().unwrap())
}

#[test]
fn a_byte_bitcast_to_e4m3_then_cast_widens_every_pattern_exactly() {
    for from in [U8, I8] {
        for b in 0..=255u8 {
            let (got, want) = (run(from, b), e4m3(b));
            assert!(
                (got.is_nan() && want.is_nan()) || got.to_bits() == want.to_bits(),
                "{from:?} byte {b:#04x}: got {got} want {want}"
            );
        }
    }
}

#[test]
fn the_other_widths_stay_refused() {
    assert!(check_bitcast(U8, Fp8E4M3FN).is_ok() && check_bitcast(Fp8E4M3FN, I8).is_ok());
    assert!(check_bitcast(U16, Fp8E4M3FN).is_err());
    assert!(check_bitcast(F32, Fp8E4M3FN).is_err());
    assert!(check_bitcast(U8, unpopped_vocab::ElementKind::Fp8E5M2).is_err());
}
