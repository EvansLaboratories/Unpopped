// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`float8e4b15` storage, cast and compute as recipes** (union row Triton 35). The `f8e4m3b15` element is reserved
//! (KISS-CLASSIFY-6.1-0021: sign 1, exponent 4, mantissa 3, bias 15; every encoding finite), so the bytes are a `u8`
//! buffer, read into `f32` and written back with integer arithmetic.
//!
//! Each test has a reference written here, not taken from the recipe, and a mutant that changes the value.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr, UnaryOp};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, F32, U8, U32};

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
    KernelFn::new("e4m3b15", F32, params, locals, Block(body))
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

// ---- the recipes ------------------------------------------------------------------------------------------------------

fn value_of(code: u8) -> f32 {
    let sign = if code & 0x80 == 0 { 1.0 } else { -1.0 };
    let (e, m) = (i32::from((code >> 3) & 15), f32::from(code & 7));
    sign * if e == 0 {
        m / 8.0 * 2f32.powi(-14)
    } else {
        (1.0 + m / 8.0) * 2f32.powi(e - 15)
    }
}

/// The `f32` value of the byte in local `i`: `m * 2^-17` for exponent 0, else `(8 + m) * 2^(e - bias - 3)`, the power
/// built from its bits, with the sign bit moved to bit 31. `bias` is 15 (the mutant passes another).
fn decode(i: u32, bias: u32) -> ScalarExpr {
    let code = cast(l(i), U32, RoundMode::NearestEven);
    let e = bin(
        BinaryOp::BitAnd,
        bin(BinaryOp::Shr, code.clone(), u(3)),
        u(15),
    );
    let m = bin(BinaryOp::BitAnd, code.clone(), u(7));
    let pow = |exp: ScalarExpr| ScalarExpr::Bitcast(Box::new(bin(BinaryOp::Shl, exp, u(23))), F32);
    let real = |v| cast(v, F32, RoundMode::NearestEven);
    let small = mul(real(m.clone()), pow(u(127 - 17)));
    let normal = mul(
        real(add(u(8), m)),
        pow(sub(add(u(127), e.clone()), u(bias + 3))),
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

/// The byte nearest to the `f32` value `v` (ties to even, saturating at 1.875): below `2^-14` the code is `|v| * 2^17`
/// rounded; from there, the `f32` bits rounded at bit 20 and re-biased.
fn encode(v: ScalarExpr, round: RoundMode) -> ScalarExpr {
    let magnitude = ScalarExpr::Unary(UnaryOp::Abs, Box::new(v.clone()));
    let bits = ScalarExpr::Bitcast(Box::new(magnitude.clone()), U32);
    let tie = bin(
        BinaryOp::BitAnd,
        bin(BinaryOp::Shr, bits.clone(), u(20)),
        u(1),
    );
    let rounded = bin(BinaryOp::Shr, add(add(bits, u(0x7_FFFF)), tie), u(20));
    let scaled = mul(magnitude.clone(), ScalarExpr::Const(131_072.0));
    let small = cast_with(scaled, U32, round, Saturation::Clamp);
    let code = ScalarExpr::Select(
        Box::new(bin(
            BinaryOp::CmpLt,
            magnitude,
            ScalarExpr::Const(f64::from(2f32.powi(-14))),
        )),
        Box::new(small),
        Box::new(sub(rounded, u((127 - 15) << 3))),
    );
    let code = bin(BinaryOp::Min, code, u(0x7F));
    let word = ScalarExpr::Bitcast(Box::new(v), U32);
    let sign = bin(BinaryOp::Shl, bin(BinaryOp::Shr, word, u(31)), u(7));
    cast(bin(BinaryOp::BitOr, code, sign), U8, RoundMode::NearestEven)
}

#[test]
fn triton_35_every_byte_reads_as_its_value_and_writes_back() {
    let read = [U8, U8, F32];
    let got = floats(&run(&kernel(read, decode(0, 15)), read, 4));
    for code in 0..=u8::MAX {
        let (g, w) = (got[usize::from(code)], value_of(code));
        assert_eq!(g.to_bits(), w.to_bits(), "code {code:#04x}");
    }
    let mutant = floats(&run(&kernel(read, decode(0, 7)), read, 4));
    assert_ne!(mutant, got, "mutant: the exponent bias of the other E4M3");

    let write = [U8, U8, U8];
    let k = kernel(write, encode(decode(0, 15), RoundMode::NearestEven));
    let back = run(&k, write, 1);
    assert_eq!(back, (0..=u8::MAX).collect::<Vec<_>>());
}

/// The reference cast: the nearest of the 128 magnitudes, the even code on a tie.
fn nearest(v: f32) -> u8 {
    let mag = v.abs().min(1.875);
    let distance = |c: u8| (value_of(c) - mag).abs();
    let best = (0..128u8)
        .min_by(|a, b| {
            distance(*a)
                .total_cmp(&distance(*b))
                .then((a & 1).cmp(&(b & 1)))
        })
        .unwrap();
    best | if v.is_sign_negative() { 0x80 } else { 0 }
}

#[test]
fn triton_35_arithmetic_rounds_ties_to_even_and_saturates() {
    let types = [U8, U8, U8];
    let value = |second| add(mul(decode(0, 15), decode(second, 15)), decode(0, 15));
    let k = kernel(types, encode(value(1), RoundMode::NearestEven));
    let got = run(&k, types, 1);
    let exact = |c: u8| value_of(c) * value_of(other(c)) + value_of(c);
    let want: Vec<u8> = (0..=u8::MAX).map(|c| nearest(exact(c))).collect();
    assert_eq!(got, want);
    assert!(
        (0..=u8::MAX).any(|c| exact(c).abs() > 1.875),
        "saturation is reached"
    );
    let mutant = kernel(types, encode(value(0), RoundMode::NearestEven));
    assert_ne!(run(&mutant, types, 1), want, "mutant: x * x + x");
}

/// Every byte value times every scale of a small set reaches the ties and the subnormal range of the format.
#[test]
fn triton_35_a_cast_from_f32_reaches_ties_and_subnormals() {
    let types = [U8, U8, U8];
    let scales = [1.0 / 16.0, 0.093_75, 2f32.powi(-14), 2f32.powi(-17) * 1.5];
    for scale in scales {
        let value = mul(decode(0, 15), ScalarExpr::Const(f64::from(scale)));
        let got = run(
            &kernel(types, encode(value.clone(), RoundMode::NearestEven)),
            types,
            1,
        );
        let want: Vec<u8> = (0..=u8::MAX)
            .map(|c| nearest(value_of(c) * scale))
            .collect();
        assert_eq!(got, want, "scale {scale}");
    }
    // ties are reached: a product lies exactly between two of the format's magnitudes
    let tie = |v: f32| {
        let mag = v.abs();
        (0..127u8).any(|c| mag - value_of(c) == value_of(c + 1) - mag)
    };
    assert!(
        scales
            .iter()
            .any(|s| (0..=u8::MAX).any(|c| tie(value_of(c) * s))),
        "a tie is reached"
    );
    // the mutant truncates the subnormal codes instead of rounding them
    let value = mul(decode(0, 15), ScalarExpr::Const(0.093_75));
    let cut = run(
        &kernel(types, encode(value, RoundMode::TowardZero)),
        types,
        1,
    );
    let want: Vec<u8> = (0..=u8::MAX)
        .map(|c| nearest(value_of(c) * 0.093_75))
        .collect();
    assert_ne!(cut, want, "mutant: truncation below 2^-14");
}
