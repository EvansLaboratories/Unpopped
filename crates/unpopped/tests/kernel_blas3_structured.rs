// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Structured BLAS3 operands** (union row CUTLASS 15) at the kernel layer: `C = A·B` where only the lower triangle of the
//! square `A` is stored, for a triangular, a symmetric and a Hermitian `A`. One thread per output element.
//!
//! The unstored part of `A` (and, for the Hermitian case, the imaginary part of the diagonal) holds a large value that the
//! product must not depend on. The reference builds the dense matrix the structure stands for and multiplies it. Mutants
//! (the whole stored square read as dense; a Hermitian read without the conjugate) fail by value.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, Unroll, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{F32, I32, U32};

const M: usize = 5;
const N: usize = 3;
/// What the unstored entries hold.
const JUNK: f32 = 1000.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Structure {
    Triangular,
    Symmetric,
    Hermitian,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mutant {
    None,
    /// The stored square is read as a dense matrix.
    Dense,
    /// The reflected half of a Hermitian matrix is not conjugated.
    NoConj,
}

fn l(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
}
fn ci(v: usize) -> ScalarExpr {
    ScalarExpr::ConstInt(v as i128, I32)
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
fn select(c: ScalarExpr, a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Select(Box::new(c), Box::new(a), Box::new(b))
}
fn thread(dim: u8) -> ScalarExpr {
    ScalarExpr::Cast(
        Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(dim))),
        CastSpec {
            to: I32,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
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
fn set(local: u32, value: ScalarExpr) -> Stmt {
    Stmt::Assign { local, value }
}

/// `A[row][k]` into locals 3 (re) and 4 (im), from the lower triangle in buffers 0 and 1; `row` is local 7, `k` local 2.
fn element_of_a(s: Structure, mutant: Mutant) -> Vec<Stmt> {
    let (row, k) = (l(7), l(2));
    let dense = add(mul(row.clone(), ci(M)), k.clone());
    let lower = add(
        mul(bin(BinaryOp::Max, row.clone(), k.clone()), ci(M)),
        bin(BinaryOp::Min, row.clone(), k.clone()),
    );
    let index = if mutant == Mutant::Dense {
        dense
    } else {
        lower
    };
    let mut out = vec![load(3, 0, index.clone()), load(4, 1, index)];
    if mutant == Mutant::Dense {
        return out;
    }
    let above = bin(BinaryOp::CmpLt, row.clone(), k.clone());
    let zero = ScalarExpr::Const(0.0);
    match s {
        Structure::Triangular => out.extend([
            set(3, select(above.clone(), zero.clone(), l(3))),
            set(4, select(above, zero, l(4))),
        ]),
        Structure::Symmetric => {}
        Structure::Hermitian => {
            let conj = if mutant == Mutant::NoConj {
                l(4)
            } else {
                sub(zero.clone(), l(4))
            };
            let diagonal = bin(BinaryOp::CmpEq, row, k);
            out.push(set(4, select(above, conj, l(4))));
            out.push(set(4, select(diagonal, zero, l(4))));
        }
    }
    out
}

fn params() -> Vec<Param> {
    ["ar", "ai", "br", "bi", "cr", "ci"]
        .into_iter()
        .enumerate()
        .map(|(i, name)| {
            let role = if i < 4 {
                BufferRole::Read
            } else {
                BufferRole::ReadWrite
            };
            Param::buffer(name, F32, role, Some(1))
        })
        .collect()
}

/// Buffers: 0, 1 `A` re and im `[M*M]`; 2, 3 `B` `[M*N]`; 4, 5 `C` `[M*N]`. Locals: 0, 1 the sum; 2 `k`; 3, 4 `A`;
/// 5, 6 `B`; 7 the row; 8 the column.
fn kernel(s: Structure, mutant: Mutant) -> KernelFn {
    let b_index = add(mul(l(2), ci(N)), l(8));
    let mut step = element_of_a(s, mutant);
    step.extend([
        load(5, 2, b_index.clone()),
        load(6, 3, b_index),
        set(0, add(l(0), sub(mul(l(3), l(5)), mul(l(4), l(6))))),
        set(1, add(l(1), add(mul(l(3), l(6)), mul(l(4), l(5))))),
    ]);
    let out = add(mul(l(7), ci(N)), l(8));
    let zero = |local| Stmt::Let {
        local,
        init: ScalarExpr::Const(0.0),
    };
    let body = vec![
        Stmt::Let {
            local: 7,
            init: thread(1),
        },
        Stmt::Let {
            local: 8,
            init: thread(0),
        },
        zero(0),
        zero(1),
        Stmt::For {
            unroll: Unroll::None,
            local: 2,
            start: ci(0),
            end: ci(M),
            step: ci(1),
            body: Block(step),
        },
        Stmt::Store {
            place: at(4, out.clone()),
            value: l(0),
        },
        Stmt::Store {
            place: at(5, out),
            value: l(1),
        },
    ];
    let locals = [F32, F32, I32, F32, F32, F32, F32, I32, I32, U32]
        .map(LocalDecl::scalar)
        .to_vec();
    KernelFn::new("blas3_structured", F32, params(), locals, Block(body))
        .with_launch(LaunchShape::new([N as u32, M as u32, 1], [1, 1, 1]))
}

/// A small integer, so every sum is exact.
fn value(i: usize, salt: usize) -> f32 {
    ((i * (salt + 3) + salt) % 11) as f32 - 5.0
}

/// The stored square: junk above the diagonal; the imaginary part is zero unless complex, and junk on a Hermitian diagonal.
fn stored(s: Structure) -> (Vec<f32>, Vec<f32>) {
    let part = |imaginary: bool| {
        (0..M * M)
            .map(|i| {
                let (r, c) = (i / M, i % M);
                if r < c {
                    JUNK
                } else if imaginary && s != Structure::Hermitian {
                    0.0
                } else if imaginary && r == c {
                    JUNK
                } else {
                    value(i, usize::from(imaginary) + 1)
                }
            })
            .collect()
    };
    (part(false), part(true))
}

fn rhs() -> (Vec<f32>, Vec<f32>) {
    let part = |salt| (0..M * N).map(|i| value(i, salt)).collect();
    (part(4), part(6))
}

/// The dense matrix the structure stands for, times `B`.
fn reference(s: Structure) -> Vec<(f32, f32)> {
    let ((ar, ai), (br, bi)) = (stored(s), rhs());
    let a = |r: usize, c: usize| {
        let i = r.max(c) * M + r.min(c);
        match s {
            Structure::Triangular if r < c => (0.0, 0.0),
            Structure::Triangular | Structure::Symmetric => (ar[i], ai[i]),
            Structure::Hermitian if r == c => (ar[i], 0.0),
            Structure::Hermitian => (ar[i], if r < c { -ai[i] } else { ai[i] }),
        }
    };
    (0..M * N)
        .map(|i| {
            (0..M).fold((0.0, 0.0), |(re, im), k| {
                let ((x, y), u, v) = (a(i / N, k), br[k * N + i % N], bi[k * N + i % N]);
                (re + x * u - y * v, im + x * v + y * u)
            })
        })
        .collect()
}

fn run(s: Structure, mutant: Mutant) -> Vec<(f32, f32)> {
    let k = kernel(s, mutant);
    assert_eq!(check_kernel(&k), Ok(()));
    let ((ar, ai), (br, bi)) = (stored(s), rhs());
    let zeros = vec![0.0; M * N];
    let mut args: Vec<KernelArg> = [ar, ai, br, bi, zeros.clone(), zeros]
        .iter()
        .map(|v| KernelArg::Buffer(TypedBuffer::from_f32(&[v.len() as i64], v)))
        .collect();
    run_launch(&k, &mut args).expect("runs");
    let read = |i: usize| -> Vec<f32> {
        let KernelArg::Buffer(b) = &args[i] else {
            unreachable!("a buffer")
        };
        b.bytes
            .chunks(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    read(4).into_iter().zip(read(5)).collect()
}

const ALL: [Structure; 3] = [
    Structure::Triangular,
    Structure::Symmetric,
    Structure::Hermitian,
];

#[test]
fn each_structured_product_matches_the_dense_reference() {
    for s in ALL {
        assert_eq!(run(s, Mutant::None), reference(s), "{s:?}");
    }
}

#[test]
fn reading_the_stored_square_as_dense_fails_by_value() {
    for s in ALL {
        assert_ne!(run(s, Mutant::Dense), reference(s), "{s:?}");
    }
}

#[test]
fn a_hermitian_read_without_the_conjugate_fails_by_value() {
    let s = Structure::Hermitian;
    assert_ne!(run(s, Mutant::NoConj), reference(s));
}
