// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A GEMM epilogue that produces scale factors** (union row CUTLASS 23): besides the quantised output, the kernel writes
//! one `E8M0` scale per vector of `VEC` output elements. One thread per output row.
//!
//! For each vector: `c` is the smallest code with `amax <= 448 * 2^(c - 127)` (448 is the largest finite `E4M3FN`), and the
//! element is stored as `Fp8E4M3FN` of `acc * 2^(127 - c)`, so `acc ~ decode(d) * 2^(c - 127)`. A vector of zeros gets code
//! 0 and zeros. The scale buffer holds the `E8M0` codes as `U8`.
//!
//! The reference finds each exponent by repeated halving and doubling and rounds to `E4M3FN` by search over the codes.
//! Mutants (amax without `abs`, one scale for the whole row) fail by value.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr, UnaryOp};
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, Unroll, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{F32, Fp8E4M3FN, U8, U32};

const M: usize = 3;
const K: usize = 5;
const VEC: usize = 4;
const VECS: usize = 3;
const N: usize = VECS * VEC;
const LIMIT: f64 = 448.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mutant {
    None,
    /// The amax is a plain maximum.
    NoAbs,
    /// Every vector of a row takes the row's first scale.
    FirstScale,
}

/// Locals: 0 `acc`, 1 `k`, 2 `a`, 3 `b`, 4 `j`, 5 `amax`, 6 `code`, 7 `v`, 8 `x`, 9 the factor's bits.
fn locals() -> Vec<LocalDecl> {
    [F32, U32, F32, F32, U32, F32, U32, U32, F32, U32]
        .map(LocalDecl::scalar)
        .to_vec()
}

fn l(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
}
fn cu(v: usize) -> ScalarExpr {
    ScalarExpr::ConstInt(v as i128, U32)
}
fn cf(v: f64) -> ScalarExpr {
    ScalarExpr::Const(v)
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
fn bits(e: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Bitcast(Box::new(e), U32)
}
fn at(buffer: u32, i: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![i],
    }
}
fn row() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}
/// The output column `local 7 * VEC + local 4`.
fn column() -> ScalarExpr {
    add(mul(l(7), cu(VEC)), l(4))
}
fn counted(local: u32, end: usize, body: Vec<Stmt>) -> Stmt {
    Stmt::For {
        unroll: Unroll::None,
        local,
        start: cu(0),
        end: cu(end),
        step: cu(1),
        body: Block(body),
    }
}
fn set(local: u32, value: ScalarExpr) -> Stmt {
    Stmt::Assign { local, value }
}
fn let_(local: u32, init: ScalarExpr) -> Stmt {
    Stmt::Let { local, init }
}
fn load(local: u32, place: Place) -> Stmt {
    Stmt::Load { local, place }
}

/// Buffer 2 (`[M*N]` `F32`) gets the product of one vector; local 5 gets its amax.
fn accumulate(mutant: Mutant) -> Vec<Stmt> {
    let dot = vec![
        load(2, at(0, add(mul(row(), cu(K)), l(1)))),
        load(3, at(1, add(mul(l(1), cu(N)), column()))),
        set(0, add(l(0), mul(l(2), l(3)))),
    ];
    let magnitude = if mutant == Mutant::NoAbs {
        l(0)
    } else {
        ScalarExpr::Unary(UnaryOp::Abs, Box::new(l(0)))
    };
    let element = vec![
        let_(0, cf(0.0)),
        counted(1, K, dot),
        Stmt::Store {
            place: at(2, add(mul(row(), cu(N)), column())),
            value: l(0),
        },
        set(5, bin(BinaryOp::Max, l(5), magnitude)),
    ];
    vec![let_(5, cf(0.0)), counted(4, VEC, element)]
}

/// Local 6 = the `E8M0` code of local 5: the exponent field of `amax / 448`, plus one if the mantissa is not zero.
/// Local 9 holds the quotient's bits, then those of `2^(127 - code)`.
fn scale() -> Vec<Stmt> {
    let quotient = ScalarExpr::Div(Box::new(l(5)), Box::new(cf(LIMIT)));
    let field = bin(BinaryOp::Shr, l(9), cu(23));
    let mantissa = bin(BinaryOp::BitAnd, l(9), cu(0x7f_ffff));
    let round_up = ScalarExpr::Select(
        Box::new(bin(BinaryOp::CmpEq, mantissa, cu(0))),
        Box::new(cu(0)),
        Box::new(cu(1)),
    );
    vec![
        let_(9, bits(quotient)),
        let_(6, add(field, round_up)),
        set(9, mul(sub(cu(254), l(6)), cu(1 << 23))),
    ]
}

/// Buffer 3 `d` `[M*N]` and buffer 4 `scales` `[M*VECS]`.
fn quantise(mutant: Mutant) -> Vec<Stmt> {
    let factor = ScalarExpr::Bitcast(Box::new(l(9)), F32);
    let encoded = ScalarExpr::Cast(
        Box::new(mul(l(8), factor)),
        CastSpec {
            to: Fp8E4M3FN,
            round: RoundMode::NearestEven,
            sat: Saturation::ClampFinite,
        },
    );
    let element = vec![
        load(8, at(2, add(mul(row(), cu(N)), column()))),
        Stmt::Store {
            place: at(3, add(mul(row(), cu(N)), column())),
            value: encoded,
        },
    ];
    let slot = if mutant == Mutant::FirstScale {
        mul(row(), cu(VECS))
    } else {
        add(mul(row(), cu(VECS)), l(7))
    };
    let store_scale = Stmt::Store {
        place: at(4, slot),
        value: ScalarExpr::Cast(
            Box::new(l(6)),
            CastSpec {
                to: U8,
                round: RoundMode::NearestEven,
                sat: Saturation::Wrap,
            },
        ),
    };
    vec![counted(4, VEC, element), store_scale]
}

fn sfd_kernel(mutant: Mutant) -> KernelFn {
    let params = vec![
        Param::buffer("a", F32, BufferRole::Read, Some(1)),
        Param::buffer("b", F32, BufferRole::Read, Some(1)),
        Param::buffer("acc", F32, BufferRole::ReadWrite, Some(1)),
        Param::buffer("d", Fp8E4M3FN, BufferRole::ReadWrite, Some(1)),
        Param::buffer("scales", U8, BufferRole::ReadWrite, Some(1)),
    ];
    let mut vector = accumulate(mutant);
    vector.extend(scale());
    vector.extend(quantise(mutant));
    let body = Block(vec![counted(7, VECS, vector)]);
    KernelFn::new("gemm_sfd", F32, params, locals(), body)
        .with_launch(LaunchShape::new([M as u32, 1, 1], [1, 1, 1]))
}

/// Row `m` of `a` times `b`; vector `v` of `b`'s columns is scaled so the vectors need different exponents, and the last
/// vector is zero.
fn operands() -> (Vec<f32>, Vec<f32>) {
    let a = (0..M * K).map(|i| ((i * 5) % 11) as f32 - 7.0).collect();
    let size = [1000.0, 0.25, 0.0];
    let b = (0..K * N)
        .map(|i| (((i * 7) % 13) as f32 - 4.0) * size[i % N / VEC])
        .collect();
    (a, b)
}

fn product() -> Vec<f32> {
    let (a, b) = operands();
    (0..M * N)
        .map(|i| (0..K).map(|k| a[i / N * K + k] * b[k * N + i % N]).sum())
        .collect()
}

/// The `E8M0` code of one vector, by doubling and halving from `2^0`.
fn code_of(vector: &[f32]) -> u8 {
    let amax = vector
        .iter()
        .fold(0.0f64, |m, &x| m.max(f64::from(x.abs())));
    if amax == 0.0 {
        return 0;
    }
    let mut e = 0i32;
    while amax > LIMIT * 2f64.powi(e) {
        e += 1;
    }
    while amax <= LIMIT * 2f64.powi(e - 1) {
        e -= 1;
    }
    u8::try_from(e + 127).expect("a normal code")
}

/// The value of an `E4M3FN` code (no NaN code occurs here).
fn decode(code: u8) -> f64 {
    let (exp, man) = (i32::from((code >> 3) & 15), f64::from(code & 7));
    let mag = if exp == 0 {
        man / 8.0 * 2f64.powi(-6)
    } else {
        (1.0 + man / 8.0) * 2f64.powi(exp - 7)
    };
    if code >= 128 { -mag } else { mag }
}

/// The `E4M3FN` value nearest `x` (ties to the even code), by search over the finite codes.
fn nearest(x: f64) -> f64 {
    let code = (0..=255u8)
        .filter(|c| c & 0x7F != 0x7F)
        .min_by(|&p, &q| {
            let (dp, dq) = ((decode(p) - x).abs(), (decode(q) - x).abs());
            dp.total_cmp(&dq).then((p & 1).cmp(&(q & 1)))
        })
        .expect("a code");
    decode(code)
}

/// `(the FP8 output codes, the scale codes)`.
fn run(mutant: Mutant) -> (Vec<u8>, Vec<u8>) {
    let k = sfd_kernel(mutant);
    assert_eq!(check_kernel(&k), Ok(()));
    let (a, b) = operands();
    let floats = |v: &[f32]| KernelArg::Buffer(TypedBuffer::from_f32(&[v.len() as i64], v));
    let bytes =
        |t, n: usize| KernelArg::Buffer(TypedBuffer::new(t, vec![n as i64], vec![1], vec![0; n]));
    let mut args = vec![
        floats(&a),
        floats(&b),
        floats(&[0.0; M * N]),
        bytes(Fp8E4M3FN, M * N),
        bytes(U8, M * VECS),
    ];
    run_launch(&k, &mut args).expect("runs");
    let read = |i: usize| {
        let KernelArg::Buffer(b) = &args[i] else {
            unreachable!("a buffer")
        };
        b.bytes.clone()
    };
    (read(3), read(4))
}

/// Whether every output element and scale matches the reference.
fn matches((d, scales): &(Vec<u8>, Vec<u8>)) -> bool {
    product().chunks(VEC).enumerate().all(|(v, vector)| {
        let code = code_of(vector);
        let factor = 2f64.powi(127 - i32::from(code));
        scales[v] == code
            && vector
                .iter()
                .enumerate()
                .all(|(j, &x)| decode(d[v * VEC + j]) == nearest(f64::from(x) * factor))
    })
}

#[test]
fn the_output_and_its_scale_factors_match_the_reference() {
    let got = run(Mutant::None);
    assert!(matches(&got), "{got:?}");
    let codes: std::collections::BTreeSet<u8> = got.1.iter().copied().collect();
    assert!(
        codes.len() >= 3 && codes.contains(&0),
        "the corpus: {codes:?}"
    );
}

#[test]
fn an_amax_without_abs_fails_by_value() {
    assert!(!matches(&run(Mutant::NoAbs)));
}

#[test]
fn one_scale_for_a_whole_row_fails_by_value() {
    assert!(!matches(&run(Mutant::FirstScale)));
}
