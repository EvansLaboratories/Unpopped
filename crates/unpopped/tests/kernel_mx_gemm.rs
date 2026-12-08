// SPDX-License-Identifier: MIT OR Apache-2.0
//! **An MX block-scaled GEMM at the kernel layer** (union row CUTLASS 20): `F6E2M3`, `F6E3M2` and `F4E2M1` operands with one
//! `F8E8M0` scale per 32 elements of `K`, per row of `A` and per column of `B`, `F32` accumulation. One thread per output
//! element, no MMA atom (the atoms are in `mma_atoms_blockscaled_run.rs`).
//!
//! `out[m][n] = sum_kb sfa[m][kb] * sfb[n][kb] * sum_{j < 32} a[m][32 kb + j] * b[n][32 kb + j]`
//!
//! The scale buffers do not use the `Cast` from `F8E8M0`: they are bound as their `U8` codes and the kernel builds `2^(c - 127)`
//! from the exponent field of an `F32` (`0xFF` selects NaN). Code 0 is outside this decode and no corpus holds it.
//!
//! The reference decodes the element codes from the OCP MX layout and the scale codes by repeated doubling, both written
//! here. Corpora: ordinary, every product negative, and a NaN scale code that must reach exactly one output row. Mutants
//! fail by value.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, Unroll, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, F4E2M1, F6E2M3, F6E3M2, F32, I32, U8, U32};

const M: usize = 4;
const N: usize = 4;
const BLOCK: usize = 32;
const BLOCKS: usize = 2;
const K: usize = BLOCK * BLOCKS;
const PAIRS: [(ElementKind, ElementKind); 3] =
    [(F6E2M3, F6E2M3), (F6E3M2, F6E2M3), (F4E2M1, F4E2M1)];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mutant {
    None,
    /// `A`'s scale is taken from the other block.
    OtherBlockScale,
    /// `B`'s scale is not applied.
    NoBScale,
    /// `B`'s scale is looked up by the row, not the column.
    BScaleByRow,
}

fn ci(v: usize) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v as i64), I32)
}
fn l(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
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
fn cast(e: ScalarExpr, to: ElementKind) -> ScalarExpr {
    ScalarExpr::Cast(
        Box::new(e),
        CastSpec {
            to,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    )
}
fn flat(buffer: u32, i: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![i],
    }
}
fn load(local: u32, buffer: u32, i: ScalarExpr) -> Stmt {
    Stmt::Load {
        local,
        place: flat(buffer, i),
    }
}
fn counted(local: u32, end: usize, body: Vec<Stmt>) -> Stmt {
    Stmt::For {
        unroll: Unroll::None,
        local,
        start: ci(0),
        end: ci(end),
        step: ci(1),
        body: Block(body),
    }
}

/// `2^(c - 127)` for the `E8M0` code in local `code`, whose shifted bits are in local `bits`; `0xFF` is NaN.
fn e8m0(code: u32, bits: u32) -> ScalarExpr {
    let is_nan = ScalarExpr::Binary(
        BinaryOp::CmpEq,
        Box::new(cast(l(code), U32)),
        Box::new(ScalarExpr::ConstInt(0xff, U32)),
    );
    ScalarExpr::Select(
        Box::new(is_nan),
        Box::new(ScalarExpr::Const(f64::NAN)),
        Box::new(ScalarExpr::Bitcast(Box::new(l(bits)), F32)),
    )
}

/// Local `bits` = the code of local `code` moved into the exponent field of an `F32`.
fn exponent_bits(bits: u32, code: u32) -> Stmt {
    Stmt::Let {
        local: bits,
        init: mul(cast(l(code), U32), ScalarExpr::ConstInt(1 << 23, U32)),
    }
}

/// One scale block `kb` (local 1): the 32-element dot into local 3, then the two scales (locals 6, 7).
fn scale_block(m: &ScalarExpr, n: &ScalarExpr, mutant: Mutant) -> Vec<Stmt> {
    let k = add(mul(l(1), ci(BLOCK)), l(2));
    let dot = vec![
        load(4, 0, add(mul(m.clone(), ci(K)), k.clone())),
        load(5, 1, add(mul(n.clone(), ci(K)), k)),
        Stmt::Assign {
            local: 3,
            value: add(l(3), mul(cast(l(4), F32), cast(l(5), F32))),
        },
    ];
    let a_block = if mutant == Mutant::OtherBlockScale {
        sub(ci(BLOCKS - 1), l(1))
    } else {
        l(1)
    };
    let b_owner = if mutant == Mutant::BScaleByRow { m } else { n };
    let b_scale = if mutant == Mutant::NoBScale {
        ScalarExpr::Const(1.0)
    } else {
        e8m0(7, 9)
    };
    vec![
        Stmt::Let {
            local: 3,
            init: ScalarExpr::Const(0.0),
        },
        counted(2, BLOCK, dot),
        load(6, 2, add(mul(m.clone(), ci(BLOCKS)), a_block)),
        load(7, 3, add(mul(b_owner.clone(), ci(BLOCKS)), l(1))),
        exponent_bits(8, 6),
        exponent_bits(9, 7),
        Stmt::Assign {
            local: 0,
            value: add(l(0), mul(mul(e8m0(6, 8), b_scale), l(3))),
        },
    ]
}

/// Buffers: 0 `a` `[M*K]`, 1 `b` `[N*K]` (column `n` contiguous), 2 `sfa` `[M*BLOCKS]`, 3 `sfb` `[N*BLOCKS]`, 4 `out`.
/// Locals: 0 `acc`, 1 `kb`, 2 `j`, 3 the block's dot, 4 `x`, 5 `y`, 6 and 7 the two scale codes, 8 and 9 their bits.
fn mx_gemm(ak: ElementKind, bk: ElementKind, mutant: Mutant) -> KernelFn {
    let n = cast(ScalarExpr::Exec(ExecId::ThreadIdx(0)), I32);
    let m = cast(ScalarExpr::Exec(ExecId::ThreadIdx(1)), I32);
    let params = vec![
        Param::buffer("a", ak, BufferRole::Read, Some(1)),
        Param::buffer("b", bk, BufferRole::Read, Some(1)),
        Param::buffer("sfa", U8, BufferRole::Read, Some(1)),
        Param::buffer("sfb", U8, BufferRole::Read, Some(1)),
        Param::buffer("out", F32, BufferRole::ReadWrite, Some(1)),
    ];
    let locals = [F32, I32, I32, F32, ak, bk, U8, U8, U32, U32]
        .map(LocalDecl::scalar)
        .to_vec();
    let body = vec![
        Stmt::Let {
            local: 0,
            init: ScalarExpr::Const(0.0),
        },
        counted(1, BLOCKS, scale_block(&m, &n, mutant)),
        Stmt::Store {
            place: flat(4, add(mul(m, ci(N)), n)),
            value: l(0),
        },
    ];
    KernelFn::new("mx_gemm", F32, params, locals, Block(body))
        .with_launch(LaunchShape::new([N as u32, M as u32, 1], [1, 1, 1]))
}

/// Exponent and mantissa bits of an element format.
fn fields(kind: ElementKind) -> (u32, u32) {
    match kind {
        F6E2M3 => (2, 3),
        F6E3M2 => (3, 2),
        _ => (2, 1),
    }
}

/// The value of an OCP MX element code (sign, exponent, mantissa; no infinity, no NaN).
fn element(kind: ElementKind, code: u8) -> f64 {
    let (e, m) = fields(kind);
    let code = u32::from(code);
    let (exp, man) = (code >> m & ((1 << e) - 1), code & ((1 << m) - 1));
    let bias = (1i32 << (e - 1)) - 1;
    let mag = if exp == 0 {
        f64::from(man) * 2f64.powi(1 - bias - m as i32)
    } else {
        (1.0 + f64::from(man) / f64::from(1u32 << m)) * 2f64.powi(exp as i32 - bias)
    };
    if code >> (e + m) & 1 == 1 { -mag } else { mag }
}

/// `E8M0`: code 127 is 1, each step doubles, `0xFF` is NaN.
fn scale(code: u8) -> f64 {
    if code == 0xff {
        return f64::NAN;
    }
    let mut v = 1.0;
    for _ in 127..code {
        v *= 2.0;
    }
    for _ in code..127 {
        v /= 2.0;
    }
    v
}

struct Case {
    a: Vec<u8>,
    b: Vec<u8>,
    sfa: Vec<u8>,
    sfb: Vec<u8>,
}

fn codes(kind: ElementKind, n: usize, seed: usize) -> Vec<u8> {
    let (e, m) = fields(kind);
    (0..n)
        .map(|i| ((i * 23 + i / 7 + seed) % (1 << (1 + e + m))) as u8)
        .collect()
}

fn case(ak: ElementKind, bk: ElementKind) -> Case {
    Case {
        a: codes(ak, M * K, 5),
        b: codes(bk, N * K, 11),
        sfa: (0..M * BLOCKS).map(|i| 126 + (i * 3 % 4) as u8).collect(),
        sfb: (0..N * BLOCKS).map(|i| 126 + (i % 3) as u8).collect(),
    }
}

/// Every `a` negative and every `b` positive, none zero.
fn all_negative(ak: ElementKind, bk: ElementKind) -> Case {
    let mut c = case(ak, bk);
    let sign = |k: ElementKind| 1u8 << (fields(k).0 + fields(k).1);
    for x in &mut c.a {
        *x = (*x | sign(ak)) | 1;
    }
    for y in &mut c.b {
        *y = (*y & (sign(bk) - 1)) | 1;
    }
    c
}

fn reference(c: &Case, ak: ElementKind, bk: ElementKind) -> Vec<f32> {
    let mut out = Vec::new();
    for m in 0..M {
        for n in 0..N {
            let total: f64 = (0..K)
                .map(|k| {
                    let kb = k / BLOCK;
                    scale(c.sfa[m * BLOCKS + kb])
                        * scale(c.sfb[n * BLOCKS + kb])
                        * element(ak, c.a[m * K + k])
                        * element(bk, c.b[n * K + k])
                })
                .sum();
            out.push(total as f32);
        }
    }
    out
}

/// A buffer of `kind`: the 4-bit format packs two codes to a byte, low first; the others are one code to a byte.
fn buffer(kind: ElementKind, codes: &[u8]) -> KernelArg {
    let bytes = if kind == F4E2M1 {
        codes.chunks(2).map(|p| p[0] | (p[1] << 4)).collect()
    } else {
        codes.to_vec()
    };
    KernelArg::Buffer(TypedBuffer::new(
        kind,
        vec![codes.len() as i64],
        vec![1],
        bytes,
    ))
}

fn run(c: &Case, ak: ElementKind, bk: ElementKind, mutant: Mutant) -> Vec<f32> {
    let k = mx_gemm(ak, bk, mutant);
    assert_eq!(check_kernel(&k), Ok(()), "{ak:?} {bk:?} {mutant:?}");
    let mut args = vec![
        buffer(ak, &c.a),
        buffer(bk, &c.b),
        buffer(U8, &c.sfa),
        buffer(U8, &c.sfb),
        KernelArg::Buffer(TypedBuffer::new(
            F32,
            vec![(M * N) as i64],
            vec![1],
            vec![0; M * N * 4],
        )),
    ];
    run_launch(&k, &mut args).expect("the oracle runs it");
    let KernelArg::Buffer(out) = &args[4] else {
        unreachable!("a buffer")
    };
    out.bytes
        .chunks(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect()
}

fn same(got: &[f32], want: &[f32]) -> bool {
    got.len() == want.len()
        && got
            .iter()
            .zip(want)
            .all(|(g, w)| g == w || (g.is_nan() && w.is_nan()))
}

#[test]
fn the_mx_gemm_matches_the_logical_reference_on_every_corpus() {
    for (ak, bk) in PAIRS {
        let mut nan = case(ak, bk);
        nan.sfa[2 * BLOCKS + 1] = 0xff;
        for c in [case(ak, bk), all_negative(ak, bk), nan] {
            let (got, want) = (run(&c, ak, bk, Mutant::None), reference(&c, ak, bk));
            assert!(same(&got, &want), "{ak:?} {bk:?}: {got:?} vs {want:?}");
        }
    }
}

#[test]
fn the_corpus_is_not_blind() {
    for (ak, bk) in PAIRS {
        assert!(
            reference(&all_negative(ak, bk), ak, bk)
                .iter()
                .all(|v| *v < 0.0)
        );
        let mut nan = case(ak, bk);
        nan.sfa[2 * BLOCKS + 1] = 0xff;
        let rows: Vec<usize> = reference(&nan, ak, bk)
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_nan())
            .map(|(i, _)| i / N)
            .collect();
        assert_eq!(rows, vec![2; N]);
    }
}

#[test]
fn the_scale_mutants_fail_by_value() {
    for (ak, bk) in PAIRS {
        let c = case(ak, bk);
        let want = reference(&c, ak, bk);
        for m in [
            Mutant::OtherBlockScale,
            Mutant::NoBScale,
            Mutant::BScaleByRow,
        ] {
            assert!(!same(&run(&c, ak, bk, m), &want), "{ak:?} {bk:?} {m:?}");
        }
    }
}
