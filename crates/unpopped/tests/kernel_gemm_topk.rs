// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A GEMM epilogue that keeps the top two of each output row** (union row CUTLASS 38): one thread per output row
//! accumulates each column's dot product and keeps the two largest values with their column indices, writing both.
//! Ties go to the lower column. The reference sorts each row by `(value descending, column ascending)`. Mutants (a tie
//! won by the later column, a new best that does not demote the old one) fail by value or index.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, Unroll, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{F32, U32};

const M: usize = 4;
const K: usize = 3;
const N: usize = 6;
const TOP: usize = 2;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mutant {
    None,
    /// A later column that ties the best takes its place.
    LaterTieWins,
    /// A new best replaces the first slot and the old best is lost.
    NoDemote,
}

/// Locals: 0 `acc`, 1 `k`, 2 `a`, 3 `b`, 4 `j`, 5 best value, 6 best column, 7 second value, 8 second column.
fn locals() -> Vec<LocalDecl> {
    [F32, U32, F32, F32, U32, F32, U32, F32, U32]
        .map(LocalDecl::scalar)
        .to_vec()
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
fn bin(op: BinaryOp, a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Binary(op, Box::new(a), Box::new(b))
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
fn store(buffer: u32, slot: ScalarExpr, value: ScalarExpr) -> Stmt {
    Stmt::Store {
        place: at(buffer, slot),
        value,
    }
}

/// Offer column `j` with value `acc` to the two slots.
fn offer(mutant: Mutant) -> Stmt {
    let beats = if mutant == Mutant::LaterTieWins {
        BinaryOp::CmpGe
    } else {
        BinaryOp::CmpGt
    };
    let mut promote = vec![];
    if mutant != Mutant::NoDemote {
        promote.push(set(7, l(5)));
        promote.push(set(8, l(6)));
    }
    promote.push(set(5, l(0)));
    promote.push(set(6, l(4)));
    let second = Stmt::If {
        cond: bin(BinaryOp::CmpGt, l(0), l(7)),
        then: Block(vec![set(7, l(0)), set(8, l(4))]),
        els: Block(vec![]),
    };
    Stmt::If {
        cond: bin(beats, l(0), l(5)),
        then: Block(promote),
        els: Block(vec![second]),
    }
}

/// The accumulation over `K` for the column in local 4, then the offer of its sum to the running top two.
fn column_body(mutant: Mutant) -> Vec<Stmt> {
    let dot = vec![
        Stmt::Load {
            local: 2,
            place: at(0, add(mul(row(), cu(K)), l(1))),
        },
        Stmt::Load {
            local: 3,
            place: at(1, add(mul(l(1), cu(N)), l(4))),
        },
        set(
            0,
            ScalarExpr::Add(
                Box::new(l(0)),
                Box::new(ScalarExpr::Mul(Box::new(l(2)), Box::new(l(3)))),
            ),
        ),
    ];
    vec![
        Stmt::Let {
            local: 0,
            init: ScalarExpr::Const(0.0),
        },
        counted(1, K, dot),
        offer(mutant),
    ]
}

fn topk_kernel(mutant: Mutant) -> KernelFn {
    let params = vec![
        Param::buffer("a", F32, BufferRole::Read, Some(1)),
        Param::buffer("b", F32, BufferRole::Read, Some(1)),
        Param::buffer("values", F32, BufferRole::ReadWrite, Some(1)),
        Param::buffer("columns", U32, BufferRole::ReadWrite, Some(1)),
    ];
    let out = |i: usize| add(mul(row(), cu(TOP)), cu(i));
    let body = Block(vec![
        Stmt::Let {
            local: 5,
            init: ScalarExpr::Const(-1.0e30),
        },
        Stmt::Let {
            local: 6,
            init: cu(0),
        },
        Stmt::Let {
            local: 7,
            init: ScalarExpr::Const(-1.0e30),
        },
        Stmt::Let {
            local: 8,
            init: cu(0),
        },
        counted(4, N, column_body(mutant)),
        store(2, out(0), l(5)),
        store(2, out(1), l(7)),
        store(3, out(0), l(6)),
        store(3, out(1), l(8)),
    ]);
    KernelFn::new("gemm_topk", F32, params, locals(), body)
        .with_launch(LaunchShape::new([M as u32, 1, 1], [1, 1, 1]))
}

/// Small integers, so every product and sum is exact. Column 4 of `b` repeats column 1, so every row ties them, and column 5 is three times column 1.
fn operands() -> (Vec<f32>, Vec<f32>) {
    // row 2 is negated, so its column 1 value is below zero and column 5 ranks below the tied pair
    let a = (0..M * K)
        .map(|i| (((i * 5) % 7) as f32 - 2.0) * if i / K == 2 { -1.0 } else { 1.0 })
        .collect();
    let mut b: Vec<f32> = (0..K * N).map(|i| ((i * 3) % 8) as f32 - 3.0).collect();
    for k in 0..K {
        b[k * N + 4] = b[k * N + 1];
        // the last column is three times column 1: in a row where that value is positive it arrives last and
        // beats the earlier best, which a correct epilogue demotes to second place
        b[k * N + 5] = 3.0 * b[k * N + 1];
    }
    (a, b)
}

/// The reference: each row's two best `(value, column)`, by `(value descending, column ascending)`.
fn reference() -> Vec<(f32, u32)> {
    let (a, b) = operands();
    let mut out = vec![];
    for m in 0..M {
        let mut cols: Vec<(f32, u32)> = (0..N)
            .map(|j| ((0..K).map(|k| a[m * K + k] * b[k * N + j]).sum(), j as u32))
            .collect();
        cols.sort_by(|p, q| q.0.total_cmp(&p.0).then(p.1.cmp(&q.1)));
        out.extend(&cols[..TOP]);
    }
    out
}

fn run(mutant: Mutant) -> Vec<(f32, u32)> {
    let k = topk_kernel(mutant);
    assert_eq!(check_kernel(&k), Ok(()));
    let (a, b) = operands();
    let floats = |v: &[f32]| KernelArg::Buffer(TypedBuffer::from_f32(&[v.len() as i64], v));
    let mut args = vec![
        floats(&a),
        floats(&b),
        floats(&[0.0; M * TOP]),
        KernelArg::Buffer(TypedBuffer::from_u32(&[(M * TOP) as i64], &[0; M * TOP])),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(v) = &args[2] else {
        unreachable!("a buffer")
    };
    let KernelArg::Buffer(c) = &args[3] else {
        unreachable!("a buffer")
    };
    let values: Vec<f32> = v
        .bytes
        .chunks(4)
        .map(|x| f32::from_le_bytes(x.try_into().expect("4 bytes")))
        .collect();
    let columns: Vec<u32> = c
        .bytes
        .chunks(4)
        .map(|x| u32::from_le_bytes(x.try_into().expect("4 bytes")))
        .collect();
    values.into_iter().zip(columns).collect()
}

#[test]
fn each_row_keeps_its_two_best_with_their_columns() {
    let got = run(Mutant::None);
    assert_eq!(got, reference());
    // the corpus holds a row whose best arrives last, or the demotion mutant could not fail
    assert!(got.chunks(TOP).any(|p| p[0].1 == 5), "{got:?}");
}

#[test]
fn a_later_column_that_ties_must_not_win() {
    assert_ne!(run(Mutant::LaterTieWins), reference());
}

#[test]
fn a_new_best_must_demote_the_old_one() {
    assert_ne!(run(Mutant::NoDemote), reference());
}
