// SPDX-License-Identifier: MIT OR Apache-2.0
//! Complex 3xTF32 GEMM at the kernel layer (CUTLASS survey row 26). Interleaved `(re, im)` `F32` operands. Each part is split
//! into a TF32 head and a TF32 remainder (`hi = tf32(x)`, `lo = tf32(x - hi)`, ties away from zero, by bit arithmetic), and each of
//! the four real products of a complex product is `hi*hi + hi*lo + lo*hi` accumulated in `f32`. Arithmetic only; no hardware
//! atom. One thread per output element; `ThreadIdx(0)` is the column, `ThreadIdx(1)` the row.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, Unroll};
use unpopped_vocab::ElementKind;

pub(crate) const F32: ElementKind = ElementKind::F32;
pub(crate) const U32: ElementKind = ElementKind::U32;
const I32: ElementKind = ElementKind::I32;
pub(crate) const M: usize = 2;
pub(crate) const N: usize = 3;
pub(crate) const K: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mutant {
    None,
    /// Only the heads: a plain TF32 product.
    HiOnly,
    /// The `lo(a) * hi(b)` term is dropped.
    OneCrossTerm,
    /// The heads are truncated, not rounded.
    Truncated,
    /// `B` is conjugated.
    ConjugateB,
}

fn cu(v: usize) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v as i64), U32)
}
fn ci(v: i32) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), I32)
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
fn at(buffer: u32, i: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![i],
    }
}

/// Local `to` set to `x` rounded to TF32 (10 explicit mantissa bits, ties away from zero). The masked bits go through the `I32`
/// local `to + 8` before they are read back as `f32`.
fn round_tf32(to: u32, x: ScalarExpr, mutant: Mutant) -> [Stmt; 2] {
    let mut bits = ScalarExpr::Bitcast(Box::new(x), I32);
    if mutant != Mutant::Truncated {
        bits = add(bits, ci(0x1000));
    }
    let kept = ScalarExpr::Binary(BinaryOp::BitAnd, Box::new(bits), Box::new(ci(-0x2000)));
    [
        Stmt::Let {
            local: to + 8,
            init: kept,
        },
        Stmt::Let {
            local: to,
            init: ScalarExpr::Bitcast(Box::new(l(to + 8)), F32),
        },
    ]
}

/// Local of the head of part `s` (`0..4`: `ar`, `ai`, `br`, `bi`); the remainder is the next one.
fn hi(s: u32) -> u32 {
    7 + 2 * s
}

/// The accumulations of one real product (parts `x` of `A` and `y` of `B`) into `acc`, one `Assign` per term.
fn real_product(acc: u32, x: u32, y: u32, negate: bool, mutant: Mutant) -> Vec<Stmt> {
    let terms: &[(u32, u32)] = match mutant {
        Mutant::HiOnly => &[(0, 0)],
        Mutant::OneCrossTerm => &[(0, 0), (0, 1)],
        _ => &[(0, 0), (0, 1), (1, 0)],
    };
    terms
        .iter()
        .map(|&(i, j)| {
            let p = mul(l(hi(x) + i), l(hi(y) + j));
            let value = if negate {
                sub(l(acc), p)
            } else {
                add(l(acc), p)
            };
            Stmt::Assign { local: acc, value }
        })
        .collect()
}

/// The body of one `kk` step: four loads, four splits, four real products.
fn k_step(mutant: Mutant, r: &ScalarExpr, c: &ScalarExpr) -> Vec<Stmt> {
    let kk = l(2);
    let part = |row: &ScalarExpr, col: &ScalarExpr, cols: usize, p: usize| {
        add(
            mul(add(mul(row.clone(), cu(cols)), col.clone()), cu(2)),
            cu(p),
        )
    };
    let places = [
        at(0, part(r, &kk, K, 0)),
        at(0, part(r, &kk, K, 1)),
        at(1, part(&kk, c, N, 0)),
        at(1, part(&kk, c, N, 1)),
    ];
    let mut out = Vec::new();
    for (s, place) in (0u32..).zip(places) {
        out.push(Stmt::Load {
            local: 3 + s,
            place,
        });
        out.extend(round_tf32(hi(s), l(3 + s), mutant));
        out.extend(round_tf32(hi(s) + 1, sub(l(3 + s), l(hi(s))), mutant));
    }
    let conj = mutant == Mutant::ConjugateB;
    out.extend(real_product(0, 0, 2, false, mutant)); // re += ar br
    out.extend(real_product(0, 1, 3, !conj, mutant)); // re -= ai bi
    out.extend(real_product(1, 0, 3, conj, mutant)); // im += ar bi
    out.extend(real_product(1, 1, 2, false, mutant)); // im += ai br
    out
}

/// The buffer parameters and the locals.
fn signature() -> (Vec<Param>, Vec<LocalDecl>) {
    let params = vec![
        Param::buffer("a", F32, BufferRole::Read, Some(1)),
        Param::buffer("b", F32, BufferRole::Read, Some(1)),
        Param::buffer("out", F32, BufferRole::ReadWrite, Some(1)),
    ];
    let mut locals = vec![
        LocalDecl::scalar(F32),
        LocalDecl::scalar(F32),
        LocalDecl::scalar(U32),
    ];
    locals.extend(vec![LocalDecl::scalar(F32); 12]);
    locals.extend(vec![LocalDecl::scalar(I32); 8]);
    (params, locals)
}

/// Buffers: 0 `a` `[M*K*2]`, 1 `b` `[K*N*2]`, 2 `out` `[M*N*2]`. Locals: 0 `re`, 1 `im`, 2 `kk`, 3..=6 `ar ai br bi`, 7..=14 their
/// head and remainder pairs, 15..=22 the masked bits of each.
pub(crate) fn complex_tf32x3_gemm(mutant: Mutant) -> KernelFn {
    let r = ScalarExpr::Exec(ExecId::ThreadIdx(1));
    let c = ScalarExpr::Exec(ExecId::ThreadIdx(0));
    let zero = |local| Stmt::Let {
        local,
        init: ScalarExpr::Const(0.0),
    };
    let out_at = |p| {
        at(
            2,
            add(mul(add(mul(r.clone(), cu(N)), c.clone()), cu(2)), cu(p)),
        )
    };
    let body = vec![
        zero(0),
        zero(1),
        Stmt::For {
            unroll: Unroll::None,
            local: 2,
            start: cu(0),
            end: cu(K),
            step: cu(1),
            body: Block(k_step(mutant, &r, &c)),
        },
        Stmt::Store {
            place: out_at(0),
            value: l(0),
        },
        Stmt::Store {
            place: out_at(1),
            value: l(1),
        },
    ];
    let (params, locals) = signature();
    KernelFn::new("complex_tf32x3_gemm", F32, params, locals, Block(body))
        .with_launch(LaunchShape::new([N as u32, M as u32, 1], [1, 1, 1]))
}
