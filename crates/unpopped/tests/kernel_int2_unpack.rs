// SPDX-License-Identifier: MIT OR Apache-2.0
//! **2-bit integer weights over a byte buffer** (union row CUTLASS 81). There is no 2-bit element type: a kernel loads a
//! `U8`, takes the field with integer division and sign-extends it by arithmetic, then multiplies by `I8` activations
//! in `I32`. The field order (four per byte, lowest bits first) is this test's own choice, not a keyed layout.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{I8, I32, U8};

const ROWS: u32 = 2;
const K: u32 = 8;

fn int(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, I32)
}

fn bin(
    f: fn(Box<ScalarExpr>, Box<ScalarExpr>) -> ScalarExpr,
    a: ScalarExpr,
    b: ScalarExpr,
) -> ScalarExpr {
    f(Box::new(a), Box::new(b))
}

fn widen(local: u32) -> ScalarExpr {
    let spec = CastSpec {
        to: I32,
        round: RoundMode::NearestEven,
        sat: Saturation::Wrap,
    };
    ScalarExpr::Cast(Box::new(ScalarExpr::Local(local)), spec)
}

/// Field `i` of the byte in `local`, as a two's complement value (`signed`) or as `0..4`.
fn field(local: u32, i: u32, signed: bool) -> ScalarExpr {
    let shifted = bin(ScalarExpr::Div, widen(local), int(1 << (2 * i)));
    let above = bin(ScalarExpr::Div, shifted.clone(), int(4));
    let raw = bin(
        ScalarExpr::Sub,
        shifted,
        bin(ScalarExpr::Mul, above, int(4)),
    );
    if !signed {
        return raw;
    }
    let top = bin(ScalarExpr::Div, raw.clone(), int(2));
    bin(ScalarExpr::Sub, raw, bin(ScalarExpr::Mul, top, int(4)))
}

fn at(buffer: u32, i: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![i],
    }
}

/// One thread per row: `out[r] = sum_k w[r][k] * x[k]`, `w` read two bytes per row.
fn dot_kernel(signed: bool) -> KernelFn {
    let row = ScalarExpr::Exec(ExecId::ThreadIdx(0));
    let spec = CastSpec {
        to: I32,
        round: RoundMode::NearestEven,
        sat: Saturation::Wrap,
    };
    let row = ScalarExpr::Cast(Box::new(row), spec);
    // locals: 0..2 the weight bytes, 2..10 the activations, 10 the sum
    let sum = 2 + K;
    let mut body = vec![Stmt::Let {
        local: sum,
        init: int(0),
    }];
    for byte in 0..K / 4 {
        let row_start = bin(ScalarExpr::Mul, row.clone(), int(2));
        body.push(Stmt::Load {
            local: byte,
            place: at(0, bin(ScalarExpr::Add, row_start, int(byte.into()))),
        });
        for i in 0..4 {
            let k = byte * 4 + i;
            body.push(Stmt::Load {
                local: 2 + k,
                place: at(1, int(k.into())),
            });
            let term = bin(ScalarExpr::Mul, field(byte, i, signed), widen(2 + k));
            body.push(Stmt::Assign {
                local: sum,
                value: bin(ScalarExpr::Add, ScalarExpr::Local(sum), term),
            });
        }
    }
    body.push(Stmt::Store {
        place: at(2, row),
        value: ScalarExpr::Local(sum),
    });
    let mut locals = vec![LocalDecl::scalar(U8); 2];
    locals.extend(vec![LocalDecl::scalar(I8); K as usize]);
    locals.push(LocalDecl::scalar(I32));
    let params = vec![
        Param::buffer("w", U8, BufferRole::Read, Some(1)),
        Param::buffer("x", I8, BufferRole::Read, Some(1)),
        Param::buffer("out", I32, BufferRole::ReadWrite, Some(1)),
    ];
    KernelFn::new("int2_dot", I32, params, locals, Block(body))
        .with_launch(LaunchShape::new([ROWS, 1, 1], [1, 1, 1]))
}

const W: [[i8; 8]; 2] = [[-2, -1, 0, 1, 1, 0, -1, -2], [1, 1, -2, -2, -1, -1, 0, 0]];
const X: [i8; 8] = [1, 10, -3, 127, -128, 5, 7, 2];

fn packed() -> Vec<u8> {
    let byte = |c: &[i8]| (0..4).fold(0u8, |b, i| b | ((c[i] as u8 & 3) << (2 * i)));
    W.iter().flat_map(|row| row.chunks(4).map(byte)).collect()
}

fn run(k: &KernelFn) -> Vec<i128> {
    assert_eq!(check_kernel(k), Ok(()));
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_u8(&[4], &packed())),
        KernelArg::Buffer(TypedBuffer::from_i8(&[8], &X)),
        KernelArg::Buffer(TypedBuffer::from_i32(&[2], &[0, 0])),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(out) = &args[2] else {
        unreachable!("a buffer")
    };
    out.to_i128_vec()
}

fn reference() -> Vec<i128> {
    W.iter()
        .map(|row| {
            row.iter()
                .zip(X)
                .map(|(&w, x)| i128::from(w) * i128::from(x))
                .sum()
        })
        .collect()
}

#[test]
fn the_int2_dot_matches_the_unpacked_reference() {
    assert_eq!(run(&dot_kernel(true)), reference());
}

#[test]
fn reading_the_field_without_its_sign_fails_by_value() {
    assert_ne!(run(&dot_kernel(false)), reference());
}
