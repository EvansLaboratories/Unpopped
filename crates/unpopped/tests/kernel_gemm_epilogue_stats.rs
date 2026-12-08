// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Two GEMM epilogues that need a statistic of the output** (kernel layer, one thread per output row):
//! * amax with an FP8 output scale: each element is stored as `Fp8E4M3FN` of `acc * scale`, and the largest `|acc|` of the
//!   whole matrix is combined into one cell by an atomic max, for the next step's scale;
//! * GEMM followed by layer normalisation of each output row, in the same kernel: the row is written, summed, its variance
//!   taken, and rewritten as `(x - mean) / sqrt(var + eps)`.
//!
//! References are separate Rust over the same small integers. Mutants (amax without `abs`, variance without the mean) fail
//! by value.

use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr, UnaryOp};
use unpopped::kernel::{
    AtomicOp, Block, BufferRole, KernelFn, LocalDecl, MemoryOrder, Param, Place, Stmt, Unroll,
    check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, F32, Fp8E4M3FN, U32};

const M: usize = 3;
const N: usize = 4;
const K: usize = 5;
const SCALE: f64 = 0.25;
const EPS: f64 = 1e-5;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mutant {
    None,
    /// The amax is a plain maximum.
    NoAbs,
    /// The variance is the mean of squares.
    NoMean,
}

/// Locals: 0 `acc`, 1 `k`, 2 `a`, 3 `b`, 4 `n`, 5 `x`, 6 `mean`, 7 `var`, 8 the magnitude's bits.
fn locals() -> Vec<LocalDecl> {
    [F32, U32, F32, F32, U32, F32, F32, F32, U32]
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
fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}
fn sub(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Sub(Box::new(a), Box::new(b))
}
fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Mul(Box::new(a), Box::new(b))
}
fn div(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Div(Box::new(a), Box::new(b))
}
fn at(buffer: u32, i: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![i],
    }
}
/// Element `(this row, local 4)` of a `[M][N]` buffer.
fn cell(buffer: u32) -> Place {
    let row = ScalarExpr::Exec(ExecId::ThreadIdx(0));
    at(buffer, add(mul(row, cu(N)), l(4)))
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
fn zero(local: u32) -> Stmt {
    Stmt::Let {
        local,
        init: cf(0.0),
    }
}

/// `acc` = row `ThreadIdx(0)` of `a` (buffer 0) times column `n` (local 4) of `b` (buffer 1).
fn dot() -> Vec<Stmt> {
    let row = ScalarExpr::Exec(ExecId::ThreadIdx(0));
    let step = vec![
        Stmt::Load {
            local: 2,
            place: at(0, add(mul(row, cu(K)), l(1))),
        },
        Stmt::Load {
            local: 3,
            place: at(1, add(mul(l(1), cu(N)), l(4))),
        },
        set(0, add(l(0), mul(l(2), l(3)))),
    ];
    vec![zero(0), counted(1, K, step)]
}

fn kernel(name: &str, outputs: &[(&str, ElementKind)], body: Vec<Stmt>) -> KernelFn {
    let mut params = vec![
        Param::buffer("a", F32, BufferRole::Read, Some(1)),
        Param::buffer("b", F32, BufferRole::Read, Some(1)),
    ];
    params.extend(
        outputs
            .iter()
            .map(|&(n, t)| Param::buffer(n, t, BufferRole::ReadWrite, Some(1))),
    );
    KernelFn::new(name, F32, params, locals(), Block(body))
        .with_launch(LaunchShape::new([M as u32, 1, 1], [1, 1, 1]))
}

/// Buffers: 2 `d8` `[M*N]` (`Fp8E4M3FN`), 3 `amax` `[1]`: the `F32` bits of the largest magnitude as `U32`, which order as
/// the values do for non-negative floats (a float atomic max is not admitted).
fn amax_kernel(mutant: Mutant) -> KernelFn {
    let magnitude = if mutant == Mutant::NoAbs {
        l(0)
    } else {
        ScalarExpr::Unary(UnaryOp::Abs, Box::new(l(0)))
    };
    let encoded = ScalarExpr::Cast(
        Box::new(mul(l(0), cf(SCALE))),
        CastSpec {
            to: Fp8E4M3FN,
            round: RoundMode::NearestEven,
            sat: Saturation::ClampFinite,
        },
    );
    let mut column = dot();
    column.push(Stmt::Store {
        place: cell(2),
        value: encoded,
    });
    column.push(Stmt::Let {
        local: 8,
        init: ScalarExpr::Bitcast(Box::new(magnitude), U32),
    });
    column.push(Stmt::AtomicRmw {
        op: AtomicOp::Max,
        place: at(3, cu(0)),
        value: l(8),
        old: None,
        order: MemoryOrder::Relaxed,
        scope: Scope::Device,
    });
    let outputs = [("d8", Fp8E4M3FN), ("amax", U32)];
    kernel("gemm_amax_fp8", &outputs, vec![counted(4, N, column)])
}

/// Buffer 2 `out` `[M*N]`.
fn layernorm_kernel(mutant: Mutant) -> KernelFn {
    let load = |local| Stmt::Load {
        local,
        place: cell(2),
    };
    let store = |value| Stmt::Store {
        place: cell(2),
        value,
    };
    let mut gemm = dot();
    gemm.push(store(l(0)));
    let centre = if mutant == Mutant::NoMean {
        l(5)
    } else {
        sub(l(5), l(6))
    };
    let inverse = ScalarExpr::Unary(UnaryOp::Sqrt, Box::new(add(l(7), cf(EPS))));
    let body = vec![
        counted(4, N, gemm),
        zero(6),
        counted(4, N, vec![load(5), set(6, add(l(6), l(5)))]),
        set(6, div(l(6), cf(N as f64))),
        zero(7),
        counted(
            4,
            N,
            vec![load(5), set(7, add(l(7), mul(centre.clone(), centre)))],
        ),
        set(7, div(l(7), cf(N as f64))),
        counted(4, N, vec![load(5), store(div(sub(l(5), l(6)), inverse))]),
    ];
    kernel("gemm_layernorm", &[("out", F32)], body)
}

fn operands() -> (Vec<f32>, Vec<f32>) {
    let a = (0..M * K).map(|i| ((i * 5) % 11) as f32 - 7.0).collect();
    let b = (0..K * N).map(|i| ((i * 7) % 13) as f32 - 4.0).collect();
    (a, b)
}

fn product() -> Vec<f32> {
    let (a, b) = operands();
    (0..M * N)
        .map(|i| (0..K).map(|k| a[i / N * K + k] * b[k * N + i % N]).sum())
        .collect()
}

fn floats(v: &[f32]) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::from_f32(&[v.len() as i64], v))
}

fn values(arg: &KernelArg) -> Vec<f32> {
    let KernelArg::Buffer(b) = arg else {
        unreachable!("a buffer")
    };
    b.bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// `(the FP8 codes, the amax)`.
fn run_amax(mutant: Mutant) -> (Vec<u8>, f32) {
    let k = amax_kernel(mutant);
    assert_eq!(check_kernel(&k), Ok(()));
    let (a, b) = operands();
    let codes = TypedBuffer::new(Fp8E4M3FN, vec![(M * N) as i64], vec![1], vec![0; M * N]);
    let mut args = vec![
        floats(&a),
        floats(&b),
        KernelArg::Buffer(codes),
        KernelArg::Buffer(TypedBuffer::new(U32, vec![1], vec![1], vec![0; 4])),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(d) = &args[2] else {
        unreachable!("a buffer")
    };
    (d.bytes.clone(), values(&args[3])[0]) // the amax bits read back as the F32
}

/// The value of an `E4M3FN` code (no NaN code occurs here).
fn decode(code: u8) -> f32 {
    let (exp, man) = (i32::from((code >> 3) & 15), f32::from(code & 7));
    let mag = if exp == 0 {
        man / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + man / 8.0) * 2f32.powi(exp - 7)
    };
    if code >= 128 { -mag } else { mag }
}

/// The `E4M3FN` value nearest `x` (ties to the even code), by search over the finite codes.
fn nearest(x: f32) -> f32 {
    let code = (0..=255u8)
        .filter(|c| c & 0x7F != 0x7F)
        .min_by(|&p, &q| {
            let (dp, dq) = ((decode(p) - x).abs(), (decode(q) - x).abs());
            dp.total_cmp(&dq).then((p & 1).cmp(&(q & 1)))
        })
        .expect("a code");
    decode(code)
}

#[test]
fn the_fp8_output_is_the_scaled_product_and_amax_is_its_largest_magnitude() {
    let (codes, amax) = run_amax(Mutant::None);
    let want = product();
    for (i, (&code, &w)) in codes.iter().zip(&want).enumerate() {
        assert_eq!(decode(code), nearest(w * SCALE as f32), "element {i}");
    }
    let largest = want.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    assert_eq!(amax, largest);
}

#[test]
fn an_amax_without_abs_fails_by_value() {
    let largest = product().iter().fold(0.0f32, |m, x| m.max(x.abs()));
    assert!(
        product().iter().all(|&x| x != largest),
        "the corpus: the largest magnitude is a negative element"
    );
    assert_ne!(run_amax(Mutant::NoAbs).1, largest);
}

fn run_layernorm(mutant: Mutant) -> Vec<f32> {
    let k = layernorm_kernel(mutant);
    assert_eq!(check_kernel(&k), Ok(()));
    let (a, b) = operands();
    let mut args = vec![floats(&a), floats(&b), floats(&[0.0; M * N])];
    run_launch(&k, &mut args).expect("runs");
    values(&args[2])
}

fn normalised() -> Vec<f32> {
    product()
        .chunks(N)
        .flat_map(|row| {
            let mean = row.iter().map(|&x| f64::from(x)).sum::<f64>() / N as f64;
            let var = row
                .iter()
                .map(|&x| (f64::from(x) - mean).powi(2))
                .sum::<f64>()
                / N as f64;
            row.iter()
                .map(move |&x| ((f64::from(x) - mean) / (var + EPS).sqrt()) as f32)
        })
        .collect()
}

fn close(got: &[f32], want: &[f32]) -> bool {
    got.iter().zip(want).all(|(g, w)| (g - w).abs() <= 1e-5)
}

#[test]
fn gemm_then_layernorm_matches_the_row_reference() {
    let got = run_layernorm(Mutant::None);
    assert!(close(&got, &normalised()), "{got:?}");
    assert!(!close(&run_layernorm(Mutant::NoMean), &normalised()));
}
