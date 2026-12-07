// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Two `F16` lanes packed into one `U32`** (`packHalf2x16`): each F32 input is cast to F16, read as its bits, widened and
//! placed, lane 0 in the low half. The integer evaluator has to read a `Bitcast` of a float inside integer arithmetic.

use unpopped::exec::LaunchShape;
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind as E;

fn at(buffer: u32, i: i128) -> Place {
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::ConstInt(i, E::I32)],
    }
}

fn cast(x: ScalarExpr, to: E) -> ScalarExpr {
    ScalarExpr::Cast(
        Box::new(x),
        CastSpec {
            to,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    )
}

/// The F16 bits of local `i`, zero-extended to U32.
fn half_bits(i: u32) -> ScalarExpr {
    let half = cast(ScalarExpr::Local(i), E::F16);
    cast(ScalarExpr::Bitcast(Box::new(half), E::U16), E::U32)
}

/// The VALUE of local `i` rounded to F16, then converted to U32.
fn half_value(i: u32) -> ScalarExpr {
    ScalarExpr::Cast(
        Box::new(cast(ScalarExpr::Local(i), E::F16)),
        CastSpec {
            to: E::U32,
            round: RoundMode::NearestEven,
            sat: Saturation::Clamp,
        },
    )
}

/// `out[0] = lane(0) | lane(1) << shift`.
fn pack(input: [f32; 2], shift: i128, lane: fn(u32) -> ScalarExpr) -> i128 {
    let high = ScalarExpr::Binary(
        BinaryOp::Shl,
        Box::new(lane(1)),
        Box::new(ScalarExpr::ConstInt(shift, E::U32)),
    );
    let word = ScalarExpr::Binary(BinaryOp::BitOr, Box::new(lane(0)), Box::new(high));
    let load = |local: u32, i: i128| Stmt::Load {
        local,
        place: at(1, i),
    };
    let k = KernelFn::new(
        "pack_half",
        E::F32,
        vec![
            Param::buffer("out", E::U32, BufferRole::ReadWrite, Some(1)),
            Param::buffer("in", E::F32, BufferRole::Read, Some(1)),
        ],
        vec![
            LocalDecl::scalar(E::F32),
            LocalDecl::scalar(E::F32),
            LocalDecl::scalar(E::U32),
        ],
        Block(vec![
            load(0, 0),
            load(1, 1),
            Stmt::Let {
                local: 2,
                init: word,
            },
            Stmt::Store {
                place: at(0, 0),
                value: ScalarExpr::Local(2),
            },
        ]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    check_kernel(&k).expect("checks");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_u32(&[1], &[0])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[2], &input)),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(b) = args.swap_remove(0) else {
        panic!()
    };
    b.to_i128_vec()[0]
}

#[test]
fn two_halves_land_with_lane_zero_low() {
    // binary16: 1.5 = 0x3E00, -2.0 = 0xC000, 65504 = 0x7BFF; 1 + 2^-11 is a tie that rounds to even (0x3C00)
    assert_eq!(pack([1.5, -2.0], 16, half_bits), 0xC000_3E00);
    assert_eq!(pack([65504.0, 1.000_488_3], 16, half_bits), 0x3C00_7BFF);
}

#[test]
fn a_wrong_shift_changes_the_word() {
    assert_ne!(
        pack([1.5, -2.0], 8, half_bits),
        pack([1.5, -2.0], 16, half_bits)
    );
}

#[test]
fn an_f16_value_converts_to_an_integer_inside_integer_arithmetic() {
    // 2049 rounds to 2048 in F16 before the conversion
    assert_eq!(pack([3.0, 2049.0], 16, half_value), 0x0800_0003);
}
