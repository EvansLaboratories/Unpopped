// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A scaled dot with a half-precision operand** (union row Triton 18) at the kernel layer: `A` is `F16` or `Bf16` with no
//! scale, `B` is `Fp8E4M3FN` or `Fp8E5M2` with one `E8M0` scale per 32 elements of `K` (bound as `U8` codes), and the result
//! is `F32`. One thread per output element:
//!
//! `out[m][n] = sum_kb sfb[n][kb] * sum_{j < 32} a[m][32 kb + j] * b[n][32 kb + j]`
//!
//! The reference takes the operand values it encoded and repeated doubling for the scales. Mutants (scales dropped; every
//! block scaled by the first) fail by value.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, Unroll, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, Bf16, F16, F32, Fp8E4M3FN, Fp8E5M2, U8, U32};

const M: usize = 2;
const N: usize = 3;
const BLOCK: usize = 32;
const BLOCKS: usize = 2;
const K: usize = BLOCK * BLOCKS;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mutant {
    None,
    NoScale,
    FirstBlockScale,
}

fn l(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
}
fn cu(v: usize) -> ScalarExpr {
    ScalarExpr::ConstInt(v as i128, U32)
}
fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}
fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Mul(Box::new(a), Box::new(b))
}
fn cast(x: ScalarExpr, to: ElementKind, sat: Saturation) -> ScalarExpr {
    ScalarExpr::Cast(
        Box::new(x),
        CastSpec {
            to,
            round: RoundMode::NearestEven,
            sat,
        },
    )
}
fn at(buffer: u32, i: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![i],
    }
}
fn load(local: u32, buffer: u32, i: ScalarExpr) -> Stmt {
    Stmt::Load {
        local,
        place: at(buffer, i),
    }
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
fn zero(local: u32) -> Stmt {
    Stmt::Let {
        local,
        init: ScalarExpr::Const(0.0),
    }
}

/// Local 7 = the scale code of local 6 moved into the exponent field of an `F32`: `2^(code - 127)`.
fn exponent_bits() -> Stmt {
    Stmt::Let {
        local: 7,
        init: ScalarExpr::Binary(
            BinaryOp::Shl,
            Box::new(cast(l(6), U32, Saturation::Wrap)),
            Box::new(cu(23)),
        ),
    }
}

/// Locals: 0 `acc`, 1 `kb`, 2 `j`, 3 the block's sum, 4 `x`, 5 `y`, 6 the scale code, 7 its `F32` bits.
/// Adds block `kb` to local 0.
fn block(mutant: Mutant) -> Vec<Stmt> {
    let (n, m) = (
        ScalarExpr::Exec(ExecId::ThreadIdx(0)),
        ScalarExpr::Exec(ExecId::ThreadIdx(1)),
    );
    let k = add(mul(l(1), cu(BLOCK)), l(2));
    let dot = vec![
        load(4, 0, add(mul(m, cu(K)), k.clone())),
        load(5, 1, add(mul(n.clone(), cu(K)), k)),
        Stmt::Assign {
            local: 3,
            value: add(
                l(3),
                mul(
                    cast(l(4), F32, Saturation::Wrap),
                    cast(l(5), F32, Saturation::Wrap),
                ),
            ),
        },
    ];
    let which = if mutant == Mutant::FirstBlockScale {
        cu(0)
    } else {
        l(1)
    };
    let scale = if mutant == Mutant::NoScale {
        ScalarExpr::Const(1.0)
    } else {
        ScalarExpr::Bitcast(Box::new(l(7)), F32)
    };
    vec![
        zero(3),
        counted(2, BLOCK, dot),
        load(6, 2, add(mul(n, cu(BLOCKS)), which)),
        exponent_bits(),
        Stmt::Assign {
            local: 0,
            value: add(l(0), mul(scale, l(3))),
        },
    ]
}

/// Buffers: 0 `a` `[M*K]`, 1 `b` `[N*K]` (column `n` contiguous), 2 `sfb` `[N*BLOCKS]`, 3 `out` `[M*N]`.
fn kernel(ak: ElementKind, bk: ElementKind, mutant: Mutant) -> KernelFn {
    let params = vec![
        Param::buffer("a", ak, BufferRole::Read, Some(1)),
        Param::buffer("b", bk, BufferRole::Read, Some(1)),
        Param::buffer("sfb", U8, BufferRole::Read, Some(1)),
        Param::buffer("out", F32, BufferRole::ReadWrite, Some(1)),
    ];
    let locals = [F32, U32, U32, F32, ak, bk, U8, U32]
        .map(LocalDecl::scalar)
        .to_vec();
    let out = add(
        mul(ScalarExpr::Exec(ExecId::ThreadIdx(1)), cu(N)),
        ScalarExpr::Exec(ExecId::ThreadIdx(0)),
    );
    let body = vec![
        zero(0),
        counted(1, BLOCKS, block(mutant)),
        Stmt::Store {
            place: at(3, out),
            value: l(0),
        },
    ];
    KernelFn::new("dot_scaled_half", F32, params, locals, Block(body))
        .with_launch(LaunchShape::new([N as u32, M as u32, 1], [1, 1, 1]))
}

/// The value of an fp8 code (no infinity or NaN code occurs here).
fn decode(kind: ElementKind, code: u8) -> f64 {
    let (m, bias) = if kind == Fp8E4M3FN { (3, 7) } else { (2, 15) };
    let (exp, man) = (i32::from((code & 0x7F) >> m), code & ((1 << m) - 1));
    let frac = f64::from(man) / f64::from(1u8 << m);
    let mag = if exp == 0 {
        frac * 2f64.powi(1 - bias)
    } else {
        (1.0 + frac) * 2f64.powi(exp - bias)
    };
    if code >= 128 { -mag } else { mag }
}

/// `b`'s codes: exponent fields within two of the bias, both signs.
fn b_codes(kind: ElementKind) -> Vec<u8> {
    let (m, bias) = if kind == Fp8E4M3FN { (3, 7) } else { (2, 15) };
    (0..N * K)
        .map(|i| {
            let sign = u8::from(i % 3 == 0) << 7;
            let exp = (bias - 1 + i % 3) as u8;
            sign | (exp << m) | ((i * 5 % 7) as u8 & ((1 << m) - 1))
        })
        .collect()
}

/// `a`'s values: small integers, exact in both half types.
fn a_values() -> Vec<f32> {
    (0..M * K).map(|i| ((i * 7) % 9) as f32 - 4.0).collect()
}

/// `E8M0` codes around 1 (127), different for the two blocks of a column.
fn scales() -> Vec<u8> {
    (0..N * BLOCKS)
        .map(|i| 125 + (i % BLOCKS * 3 + i / BLOCKS) as u8)
        .collect()
}

fn reference(bk: ElementKind) -> Vec<f32> {
    let (a, b, sfb) = (a_values(), b_codes(bk), scales());
    (0..M * N)
        .map(|i| {
            let (m, n) = (i / N, i % N);
            let total: f64 = (0..K)
                .map(|k| {
                    let scale = 2f64.powi(i32::from(sfb[n * BLOCKS + k / BLOCK]) - 127);
                    f64::from(a[m * K + k]) * decode(bk, b[n * K + k]) * scale
                })
                .sum();
            total as f32
        })
        .collect()
}

fn half_bytes(kind: ElementKind, v: f32) -> [u8; 2] {
    if kind == F16 {
        half::f16::from_f32(v).to_le_bytes()
    } else {
        half::bf16::from_f32(v).to_le_bytes()
    }
}

fn buffer(kind: ElementKind, n: usize, bytes: Vec<u8>) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::new(kind, vec![n as i64], vec![1], bytes))
}

fn run(ak: ElementKind, bk: ElementKind, mutant: Mutant) -> Vec<f32> {
    let k = kernel(ak, bk, mutant);
    assert_eq!(check_kernel(&k), Ok(()), "{ak:?} {bk:?}");
    let a = a_values().iter().flat_map(|&v| half_bytes(ak, v)).collect();
    let mut args = vec![
        buffer(ak, M * K, a),
        buffer(bk, N * K, b_codes(bk)),
        buffer(U8, N * BLOCKS, scales()),
        buffer(F32, M * N, vec![0; M * N * 4]),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(out) = &args[3] else {
        unreachable!("a buffer")
    };
    out.bytes
        .chunks(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect()
}

const FORMS: [(ElementKind, ElementKind); 4] = [
    (F16, Fp8E4M3FN),
    (F16, Fp8E5M2),
    (Bf16, Fp8E4M3FN),
    (Bf16, Fp8E5M2),
];

#[test]
fn each_half_by_scaled_fp8_dot_matches_the_reference() {
    for (ak, bk) in FORMS {
        assert_eq!(run(ak, bk, Mutant::None), reference(bk), "{ak:?} {bk:?}");
    }
}

#[test]
fn the_scale_mutants_fail_by_value() {
    for (ak, bk) in FORMS {
        for mutant in [Mutant::NoScale, Mutant::FirstBlockScale] {
            assert_ne!(
                run(ak, bk, mutant),
                reference(bk),
                "{ak:?} {bk:?} {mutant:?}"
            );
        }
    }
}
