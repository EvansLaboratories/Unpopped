// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`dot_scaled` as a recipe** (union row Triton 18): a block-scaled matrix product `C[m][n] = sum_k (A[m][k] sA[m][k/32])
//! (B[n][k] sB[n][k/32])` with `bf16` or `f16` operands, or with `e2m1` operands packed along `M` and `N` instead of `K`
//! ("unpacked `k_pack`"), written with `Load`, `Cast` and arithmetic. The packing of an operand is only the order of its
//! logical elements, so it is the index the `Load` names. Each result is compared with a host loop, and each test has
//! mutants that must change the value.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, Bf16, F4E2M1, F8E8M0, F16, F32, U32};

const M: u32 = 4;
const N: u32 = 4;
const K: u32 = 64;
/// The `k` elements one scale covers.
const GROUP: u32 = 32;

/// How `A` and `B` are read and which scale a `k` takes.
#[derive(Clone, Copy)]
struct Reading {
    /// The operand's elements run along `M` (or `N`) first: element `(row, k)` is at `row + 4 k`. Otherwise `k + 64 row`.
    row_major_packed: bool,
    group: u32,
}

fn u(v: u32) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Mul(Box::new(a), Box::new(b))
}

fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}

fn widen(local: u32) -> ScalarExpr {
    let spec = CastSpec {
        to: F32,
        round: RoundMode::NearestEven,
        sat: Saturation::ClampFinite,
    };
    ScalarExpr::Cast(Box::new(ScalarExpr::Local(local)), spec)
}

fn at(buffer: u32, index: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![index],
    }
}

/// One `k`: load the two elements and their scales, add the product to local 0.
fn step(k: u32, row: &ScalarExpr, col: &ScalarExpr, r: Reading) -> Vec<Stmt> {
    let index = |who: &ScalarExpr| {
        if r.row_major_packed {
            add(who.clone(), u(M * k))
        } else {
            add(mul(who.clone(), u(K)), u(k))
        }
    };
    let scale = |who: &ScalarExpr| add(mul(who.clone(), u(K / GROUP)), u(k / r.group));
    let first = 1 + 4 * k;
    let places = [
        at(0, index(row)),
        at(1, index(col)),
        at(2, scale(row)),
        at(3, scale(col)),
    ];
    let mut body: Vec<Stmt> = (first..)
        .zip(places)
        .map(|(local, place)| Stmt::Load { local, place })
        .collect();
    let term = mul(
        mul(widen(first), widen(first + 2)),
        mul(widen(first + 1), widen(first + 3)),
    );
    body.push(Stmt::Assign {
        local: 0,
        value: add(ScalarExpr::Local(0), term),
    });
    body
}

/// Thread `t` computes `C[t % 4][t / 4]`. Local 0 is the accumulator; step `k` loads `a`, `b`, `sA` and `sB` into the four
/// locals from `1 + 4 k` (a `Load` declares its local, so each step has its own).
fn kernel(elem: ElementKind, r: Reading) -> KernelFn {
    let tid = ScalarExpr::Exec(ExecId::ThreadIdx(0));
    let col = ScalarExpr::Div(Box::new(tid.clone()), Box::new(u(M)));
    let row = ScalarExpr::Sub(Box::new(tid.clone()), Box::new(mul(col.clone(), u(M))));
    let mut body = vec![Stmt::Let {
        local: 0,
        init: ScalarExpr::Const(0.0),
    }];
    for k in 0..K {
        body.extend(step(k, &row, &col, r));
    }
    body.push(Stmt::Store {
        place: at(4, tid),
        value: ScalarExpr::Local(0),
    });
    let params = [("a", elem), ("b", elem), ("sa", F8E8M0), ("sb", F8E8M0)]
        .into_iter()
        .map(|(name, ty)| Param::buffer(name, ty, BufferRole::Read, Some(1)))
        .chain([Param::buffer("c", F32, BufferRole::Write, Some(1))])
        .collect();
    let locals = std::iter::once(F32)
        .chain((0..K).flat_map(|_| [elem, elem, F8E8M0, F8E8M0]))
        .map(LocalDecl::scalar)
        .collect();
    KernelFn::new("dot_scaled", F32, params, locals, Block(body))
        .with_launch(LaunchShape::new([M * N, 1, 1], [1, 1, 1]))
}

/// The `e2m1` values by code, without the sign bit.
const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Operand element `(row, k)` as an `e2m1` code (every code occurs).
fn code(seed: u32, row: u32, k: u32) -> u8 {
    ((seed + row * 5 + k * 3 + k / 7) % 16) as u8
}

fn value(c: u8) -> f32 {
    let magnitude = E2M1[usize::from(c & 7)];
    if c & 8 == 0 { magnitude } else { -magnitude }
}

/// The scale exponent of row `row`'s group `g`, in `-2..=2`; the two groups of a row always differ.
fn exponent(seed: u32, row: u32, g: u32) -> i32 {
    ((seed + row + 2 * g) % 5) as i32 - 2
}

/// The bits of an `f16` holding one of the `e2m1` values, all of which it holds exactly.
fn f16_bits(x: f32) -> u16 {
    if x == 0.0 {
        return 0;
    }
    let b = x.to_bits();
    let exp = ((b >> 23) & 0xff) + 15 - 127;
    (((b >> 16) & 0x8000) | (exp << 10) | ((b >> 13) & 0x3ff)) as u16
}

/// An operand buffer with its elements in the order `r` reads them.
fn operand(elem: ElementKind, seed: u32, r: Reading) -> TypedBuffer {
    let len = (M * K) as usize;
    let mut codes = vec![0u8; len];
    for row in 0..M {
        for k in 0..K {
            let i = if r.row_major_packed {
                row + M * k
            } else {
                row * K + k
            };
            codes[i as usize] = code(seed, row, k);
        }
    }
    let bytes = match elem {
        F4E2M1 => codes.chunks(2).map(|p| p[0] | p[1] << 4).collect(),
        Bf16 => codes
            .iter()
            .flat_map(|&c| ((value(c).to_bits() >> 16) as u16).to_le_bytes())
            .collect(),
        F16 => codes
            .iter()
            .flat_map(|&c| f16_bits(value(c)).to_le_bytes())
            .collect(),
        other => panic!("no operand of {other:?}"),
    };
    TypedBuffer::new(elem, vec![len as i64], vec![1], bytes)
}

fn scales(seed: u32) -> TypedBuffer {
    let bytes: Vec<u8> = (0..M)
        .flat_map(|row| (0..K / GROUP).map(move |g| (127 + exponent(seed, row, g)) as u8))
        .collect();
    TypedBuffer::new(F8E8M0, vec![bytes.len() as i64], vec![1], bytes)
}

/// The host loop, over the logical matrices.
fn reference() -> Vec<f32> {
    let scaled = |seed: u32, row: u32, k: u32| {
        value(code(seed, row, k)) * 2f32.powi(exponent(seed + 2, row, k / GROUP))
    };
    (0..M * N)
        .map(|t| (0..K).fold(0.0f32, |s, k| s + scaled(1, t % M, k) * scaled(2, t / M, k)))
        .collect()
}

/// Run `kernel(elem, read)` over operands stored as `stored`.
fn run(elem: ElementKind, stored: Reading, read: Reading) -> Vec<f32> {
    let k = kernel(elem, read);
    assert_eq!(check_kernel(&k), Ok(()), "{elem:?}");
    let out = TypedBuffer::new(
        F32,
        vec![i64::from(M * N)],
        vec![1],
        vec![0; (M * N * 4) as usize],
    );
    let mut args: Vec<KernelArg> = [
        operand(elem, 1, stored),
        operand(elem, 2, stored),
        scales(3),
        scales(4),
        out,
    ]
    .into_iter()
    .map(KernelArg::Buffer)
    .collect();
    run_launch(&k, &mut args).expect("the oracle runs it");
    let KernelArg::Buffer(c) = &args[4] else {
        unreachable!("a buffer")
    };
    c.bytes
        .chunks(4)
        .map(|b| f32::from_le_bytes(b.try_into().expect("4 bytes")))
        .collect()
}

#[test]
fn bf16_and_f16_operands_with_group_scales() {
    let right = Reading {
        row_major_packed: false,
        group: GROUP,
    };
    let one_group = Reading { group: K, ..right };
    for elem in [Bf16, F16] {
        assert_eq!(run(elem, right, right), reference(), "{elem:?}");
        assert_ne!(
            run(elem, right, one_group),
            reference(),
            "{elem:?} mutant: every k takes the first group's scale"
        );
    }
}

#[test]
fn e2m1_operands_packed_along_the_rows() {
    let unpacked = Reading {
        row_major_packed: true,
        group: GROUP,
    };
    let as_k_packed = Reading {
        row_major_packed: false,
        ..unpacked
    };
    assert_eq!(run(F4E2M1, unpacked, unpacked), reference());
    assert_ne!(
        run(F4E2M1, unpacked, as_k_packed),
        reference(),
        "mutant: read as if packed along K"
    );
    assert_ne!(
        run(
            F4E2M1,
            unpacked,
            Reading {
                group: K,
                ..unpacked
            }
        ),
        reference(),
        "mutant: every k takes the first group's scale"
    );
}
