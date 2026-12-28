// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`float8_e3m4` compute as recipes** (union row Mojo 44). `F8E3M4` is stored, not computed. Two recipes:
//!
//! * the IEEE reading (the `F8E3M4` element): `Cast` to `f32`, compute, `Cast` back;
//! * the finite-only reading of Mojo's docstring (no infinity or NaN; exponent 7 is one more binade, up to 31): the bytes
//!   are a `u8` buffer, decoded and encoded with integer arithmetic.
//!
//! Each test has a reference written here, not taken from the codec, and a mutant that changes the value.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr, UnaryOp};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, F8E3M4, F32, U8, U32};

/// One thread per code.
const N: u32 = 256;

fn u(v: u32) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn l(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
}

fn bin(op: BinaryOp, a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Binary(op, Box::new(a), Box::new(b))
}

fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}

fn sub(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Sub(Box::new(a), Box::new(b))
}

fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Mul(Box::new(a), Box::new(b))
}

fn cast_with(e: ScalarExpr, to: ElementKind, round: RoundMode, sat: Saturation) -> ScalarExpr {
    ScalarExpr::Cast(Box::new(e), CastSpec { to, round, sat })
}

fn cast(e: ScalarExpr, to: ElementKind, round: RoundMode) -> ScalarExpr {
    cast_with(e, to, round, Saturation::Wrap)
}

fn mine(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::Exec(ExecId::ThreadIdx(0))],
    }
}

/// `(x, y, out)`: thread `t` loads `x[t]` into local 0 and `y[t]` into local 1, then stores `value` into `out[t]`.
fn kernel(types: [ElementKind; 3], value: ScalarExpr) -> KernelFn {
    let param = |name, t, role| Param::buffer(name, t, role, Some(1));
    let params = vec![
        param("x", types[0], BufferRole::Read),
        param("y", types[1], BufferRole::Read),
        param("out", types[2], BufferRole::Write),
    ];
    let load = |local, b| Stmt::Load {
        local,
        place: mine(b),
    };
    let body = vec![
        load(0, 0),
        load(1, 1),
        Stmt::Store {
            place: mine(2),
            value,
        },
    ];
    let locals = vec![LocalDecl::scalar(types[0]), LocalDecl::scalar(types[1])];
    KernelFn::new("e3m4", F32, params, locals, Block(body))
        .with_launch(LaunchShape::new([N, 1, 1], [1, 1, 1]))
}

/// Run over every code `x` with `y = code * 37 + 11`; the output bytes.
fn run(k: &KernelFn, types: [ElementKind; 3], out_width: usize) -> Vec<u8> {
    assert_eq!(check_kernel(k), Ok(()), "well formed");
    let buf = |t, bytes| KernelArg::Buffer(TypedBuffer::new(t, vec![i64::from(N)], vec![1], bytes));
    let mut args = vec![
        buf(types[0], (0..=u8::MAX).collect()),
        buf(types[1], (0..=u8::MAX).map(other).collect()),
        buf(types[2], vec![0; out_width * N as usize]),
    ];
    run_launch(k, &mut args).unwrap_or_else(|e| panic!("{e:?}"));
    let KernelArg::Buffer(out) = &args[2] else {
        unreachable!()
    };
    out.bytes.clone()
}

fn other(code: u8) -> u8 {
    code.wrapping_mul(37).wrapping_add(11)
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

// ---- the IEEE reading ------------------------------------------------------------------------------------------------

fn ieee(code: u8) -> f32 {
    let sign = if code & 0x80 == 0 { 1.0 } else { -1.0 };
    let (e, m) = (i32::from((code >> 4) & 7), f32::from(code & 15));
    sign * match (e, code & 15) {
        (0, _) => m / 16.0 * 2f32.powi(-2),
        (7, 0) => f32::INFINITY,
        (7, _) => f32::NAN,
        _ => (1.0 + m / 16.0) * 2f32.powi(e - 3),
    }
}

/// `x * y + x` in `f32`, the operands read through a `Cast`.
fn ieee_value(second: u32) -> ScalarExpr {
    let wide = |i| cast(l(i), F32, RoundMode::NearestEven);
    add(mul(wide(0), wide(second)), wide(0))
}

#[test]
fn mojo_44_arithmetic_on_the_ieee_element_through_casts() {
    let types = [F8E3M4, F8E3M4, F32];
    let got = floats(&run(&kernel(types, ieee_value(1)), types, 4));
    let want: Vec<f32> = (0..=u8::MAX)
        .map(|c| ieee(c) * ieee(other(c)) + ieee(c))
        .collect();
    let same = |a: &[f32]| {
        a.iter()
            .zip(&want)
            .all(|(g, w)| (g.is_nan() && w.is_nan()) || g.to_bits() == w.to_bits())
    };
    assert!(same(&got), "{got:?}");
    let mutant = floats(&run(&kernel(types, ieee_value(0)), types, 4));
    assert!(!same(&mutant), "mutant: x * x + x");
}

// ---- the finite-only reading -----------------------------------------------------------------------------------------

fn finite(code: u8) -> f32 {
    let sign = if code & 0x80 == 0 { 1.0 } else { -1.0 };
    let (e, m) = (i32::from((code >> 4) & 7), f32::from(code & 15));
    sign * if e == 0 {
        m / 64.0
    } else {
        (1.0 + m / 16.0) * 2f32.powi(e - 3)
    }
}

/// The `f32` value of the finite-only byte in local `i`: `m * 2^-6` for exponent 0, else `(16 + m) * 2^(e - 7)`, the power
/// built from its bits, with the sign bit moved to bit 31. `bias` is 7 (the mutant passes another).
fn decode(i: u32, bias: u32) -> ScalarExpr {
    let code = cast(l(i), U32, RoundMode::NearestEven);
    let e = bin(
        BinaryOp::BitAnd,
        bin(BinaryOp::Shr, code.clone(), u(4)),
        u(7),
    );
    let m = bin(BinaryOp::BitAnd, code.clone(), u(15));
    let pow = |exp: ScalarExpr| ScalarExpr::Bitcast(Box::new(bin(BinaryOp::Shl, exp, u(23))), F32);
    let real = |v| cast(v, F32, RoundMode::NearestEven);
    let small = mul(real(m.clone()), pow(u(127 - 6)));
    let normal = mul(
        real(add(u(16), m)),
        pow(sub(add(u(127), e.clone()), u(bias))),
    );
    let magnitude = ScalarExpr::Select(
        Box::new(bin(BinaryOp::CmpEq, e, u(0))),
        Box::new(small),
        Box::new(normal),
    );
    let sign = bin(BinaryOp::Shl, bin(BinaryOp::Shr, code, u(7)), u(31));
    let bits = ScalarExpr::Bitcast(Box::new(magnitude), U32);
    ScalarExpr::Bitcast(Box::new(bin(BinaryOp::BitOr, bits, sign)), F32)
}

/// The finite-only byte nearest to the `f32` value `v` (ties to even, saturating at 31): below `2^-2` the code is
/// `|v| * 64` rounded; above, the `f32` bits rounded at bit 19 and re-biased.
fn encode(v: ScalarExpr, round: RoundMode) -> ScalarExpr {
    let magnitude = ScalarExpr::Unary(UnaryOp::Abs, Box::new(v.clone()));
    let bits = ScalarExpr::Bitcast(Box::new(magnitude.clone()), U32);
    let tie = bin(
        BinaryOp::BitAnd,
        bin(BinaryOp::Shr, bits.clone(), u(19)),
        u(1),
    );
    let rounded = bin(BinaryOp::Shr, add(add(bits, u(0x3_FFFF)), tie), u(19));
    let scaled = mul(magnitude.clone(), ScalarExpr::Const(64.0));
    let small = cast_with(scaled, U32, round, Saturation::Clamp);
    let code = ScalarExpr::Select(
        Box::new(bin(BinaryOp::CmpLt, magnitude, ScalarExpr::Const(0.25))),
        Box::new(small),
        Box::new(sub(rounded, u((127 - 3) << 4))),
    );
    let code = bin(BinaryOp::Min, code, u(0x7F));
    let word = ScalarExpr::Bitcast(Box::new(v), U32);
    let sign = bin(BinaryOp::Shl, bin(BinaryOp::Shr, word, u(31)), u(7));
    cast(bin(BinaryOp::BitOr, code, sign), U8, RoundMode::NearestEven)
}

#[test]
fn mojo_44_every_finite_only_code_reads_as_its_value_and_writes_back() {
    let read = [U8, U8, F32];
    let got = floats(&run(&kernel(read, decode(0, 7)), read, 4));
    for code in 0..=u8::MAX {
        let (g, w) = (got[usize::from(code)], finite(code));
        assert_eq!(g.to_bits(), w.to_bits(), "code {code:#04x}");
    }
    let mutant = floats(&run(&kernel(read, decode(0, 8)), read, 4));
    assert_ne!(mutant, got, "mutant: the exponent bias");

    let write = [U8, U8, U8];
    let k = kernel(write, encode(decode(0, 7), RoundMode::NearestEven));
    let back = run(&k, write, 1);
    assert_eq!(back, (0..=u8::MAX).collect::<Vec<_>>());
}

#[test]
fn mojo_44_finite_only_arithmetic_rounds_ties_to_even_and_saturates() {
    let types = [U8, U8, U8];
    let value = |second| add(mul(decode(0, 7), decode(second, 7)), decode(0, 7));
    let k = kernel(types, encode(value(1), RoundMode::NearestEven));
    let got = run(&k, types, 1);
    // the reference: the nearest of the 128 magnitudes, the even code on a tie
    let nearest = |v: f32| -> u8 {
        let mag = v.abs().min(31.0);
        let distance = |c: u8| (finite(c) - mag).abs();
        let best = (0..128u8)
            .min_by(|a, b| {
                distance(*a)
                    .total_cmp(&distance(*b))
                    .then((a & 1).cmp(&(b & 1)))
            })
            .unwrap();
        best | if v.is_sign_negative() { 0x80 } else { 0 }
    };
    let exact = |c: u8| finite(c) * finite(other(c)) + finite(c);
    let want: Vec<u8> = (0..=u8::MAX).map(|c| nearest(exact(c))).collect();
    assert_eq!(got, want);
    assert!(
        (0..=u8::MAX).any(|c| exact(c).abs() > 31.0),
        "saturation is reached"
    );
    let mutant = kernel(types, encode(value(0), RoundMode::NearestEven));
    assert_ne!(run(&mutant, types, 1), want, "mutant: x * x + x");
}
