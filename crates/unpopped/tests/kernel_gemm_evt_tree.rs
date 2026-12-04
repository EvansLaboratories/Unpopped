// SPDX-License-Identifier: MIT OR Apache-2.0
//! **An epilogue that is a tree, at the kernel layer** (ROADMAP U9, EVT-style epilogues). Over the GEMM accumulator:
//! a row-broadcast bias, then a column-broadcast scale, then a node `s = max(u, 0) + C[m][n]`; two roots read the shared
//! nodes (`D = min(s, CAP)` and `E = s - u`), and two reductions consume the tree (`R[m] = sum of D's row`, `G = min u`).
//! Integer, so the host reference is exact. Mutants (the two broadcasts swapped, the scale applied before the bias, `E`
//! read from the clamped root instead of the shared node) fail by value.

use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    AtomicOp, Block, BufferRole, KernelFn, LocalDecl, MemoryOrder, Param, Place, Stmt, Unroll,
    check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind as E;

const M: usize = 3;
const N: usize = 3;
const K: usize = 2;
const CAP: i32 = 20;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mutant {
    None,
    /// bias indexed by column and scale by row
    SwappedBroadcasts,
    /// `acc * scale + bias`
    ScaleFirst,
    /// `E = D - u` instead of `s - u`
    AuxFromClamped,
}

fn l(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
}

fn ci(v: i64, e: E) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), e)
}

fn bin(op: BinaryOp, a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Binary(op, Box::new(a), Box::new(b))
}

fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}

fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Mul(Box::new(a), Box::new(b))
}

fn at(buffer: u32, coords: Vec<ScalarExpr>) -> Place {
    Place::Logical { buffer, coords }
}

fn load(local: u32, place: Place) -> Stmt {
    Stmt::Load { local, place }
}

fn row() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(1))
}

fn col() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn reduce(op: AtomicOp, place: Place, value: ScalarExpr) -> Stmt {
    Stmt::AtomicRmw {
        op,
        place,
        value,
        old: None,
        order: MemoryOrder::Relaxed,
        scope: Scope::Device,
    }
}

/// Locals: 0 `acc`, 1 `k`, 2 `a`, 3 `b`.
fn gemm() -> Vec<Stmt> {
    vec![
        Stmt::Let {
            local: 0,
            init: ci(0, E::I32),
        },
        Stmt::For {
            unroll: Unroll::None,
            local: 1,
            start: ci(0, E::U32),
            end: ci(K as i64, E::U32),
            step: ci(1, E::U32),
            body: Block(vec![
                load(2, at(0, vec![row(), l(1)])),
                load(3, at(1, vec![l(1), col()])),
                Stmt::Assign {
                    local: 0,
                    value: add(l(0), mul(l(2), l(3))),
                },
            ]),
        },
    ]
}

/// Locals: 4 `bias`, 5 `scale`, 6 `c`, 7 `u`, 8 `s`, 9 `d`.
fn epilogue(m: Mutant) -> Vec<Stmt> {
    let (bias_at, scale_at) = if m == Mutant::SwappedBroadcasts {
        (col(), row())
    } else {
        (row(), col())
    };
    let u = if m == Mutant::ScaleFirst {
        add(mul(l(0), l(5)), l(4))
    } else {
        mul(add(l(0), l(4)), l(5))
    };
    let aux_of = if m == Mutant::AuxFromClamped {
        l(9)
    } else {
        l(8)
    };
    let let_ = |local, init| Stmt::Let { local, init };
    vec![
        load(4, at(3, vec![bias_at])),
        load(5, at(4, vec![scale_at])),
        load(6, at(2, vec![row(), col()])),
        let_(7, u),
        let_(8, add(bin(BinaryOp::Max, l(7), ci(0, E::I32)), l(6))),
        let_(9, bin(BinaryOp::Min, l(8), ci(i64::from(CAP), E::I32))),
        Stmt::Store {
            place: at(5, vec![row(), col()]),
            value: l(9),
        },
        Stmt::Store {
            place: at(6, vec![row(), col()]),
            value: ScalarExpr::Sub(Box::new(aux_of), Box::new(l(7))),
        },
        reduce(AtomicOp::Add, at(7, vec![row()]), l(9)),
        reduce(AtomicOp::Min, at(8, vec![ci(0, E::U32)]), l(7)),
    ]
}

/// Buffers: `a` `[M,K]`, `b` `[K,N]`, `c` `[M,N]`, `bias` `[M]`, `scale` `[N]` (read); `d`, `e` `[M,N]`, `r` `[M]`, `g` `[1]`.
fn kernel(m: Mutant) -> KernelFn {
    let p = |name: &str, role, rank| Param::buffer(name, E::I32, role, Some(rank));
    let (rd, rw) = (BufferRole::Read, BufferRole::ReadWrite);
    let mut body = gemm();
    body.extend(epilogue(m));
    let mut locals = vec![LocalDecl::scalar(E::I32), LocalDecl::scalar(E::U32)];
    locals.extend((2..10).map(|_| LocalDecl::scalar(E::I32)));
    KernelFn::new(
        "gemm_evt_tree",
        E::I32,
        vec![
            p("a", rd, 2),
            p("b", rd, 2),
            p("c", rd, 2),
            p("bias", rd, 1),
            p("scale", rd, 1),
            p("d", rw, 2),
            p("e", rw, 2),
            p("r", rw, 1),
            p("g", rw, 1),
        ],
        locals,
        Block(body),
    )
    .with_launch(LaunchShape::new([N as u32, M as u32, 1], [1, 1, 1]))
}

const A: [i32; M * K] = [1, -2, 3, 1, -1, -3];
const B: [i32; K * N] = [2, -1, 3, 1, 4, -2];
const C: [i32; M * N] = [-6, -4, 2, 0, 5, -3, 7, -1, 4];
const BIAS: [i32; M] = [-4, 3, 1];
const SCALE: [i32; N] = [3, -2, 4];

#[derive(Debug, PartialEq)]
struct Outputs {
    d: Vec<i32>,
    e: Vec<i32>,
    r: Vec<i32>,
    g: Vec<i32>,
}

fn reference() -> Outputs {
    let mut o = Outputs {
        d: vec![0; M * N],
        e: vec![0; M * N],
        r: vec![0; M],
        g: vec![i32::MAX],
    };
    for row in 0..M {
        for col in 0..N {
            let acc: i32 = (0..K).map(|k| A[row * K + k] * B[k * N + col]).sum();
            let u = (acc + BIAS[row]) * SCALE[col];
            let s = u.max(0) + C[row * N + col];
            let d = s.min(CAP);
            o.d[row * N + col] = d;
            o.e[row * N + col] = s - u;
            o.r[row] += d;
            o.g[0] = o.g[0].min(u);
        }
    }
    o
}

fn arg(shape: &[i64], v: &[i32]) -> KernelArg {
    let strides: Vec<i64> = (0..shape.len())
        .map(|d| shape[d + 1..].iter().product())
        .collect();
    let bytes = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    KernelArg::Buffer(TypedBuffer::new(E::I32, shape.to_vec(), strides, bytes))
}

fn words(a: &KernelArg) -> Vec<i32> {
    let KernelArg::Buffer(b) = a else {
        unreachable!("a buffer")
    };
    b.bytes
        .chunks(4)
        .map(|w| i32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

fn run(m: Mutant) -> Outputs {
    let k = kernel(m);
    assert_eq!(check_kernel(&k), Ok(()), "{m:?}");
    let (mm, nn, kk) = (M as i64, N as i64, K as i64);
    let mut args = [
        arg(&[mm, kk], &A),
        arg(&[kk, nn], &B),
        arg(&[mm, nn], &C),
        arg(&[mm], &BIAS),
        arg(&[nn], &SCALE),
        arg(&[mm, nn], &[0; M * N]),
        arg(&[mm, nn], &[0; M * N]),
        arg(&[mm], &[0; M]),
        arg(&[1], &[i32::MAX]),
    ];
    run_launch(&k, &mut args).unwrap();
    Outputs {
        d: words(&args[5]),
        e: words(&args[6]),
        r: words(&args[7]),
        g: words(&args[8]),
    }
}

#[test]
fn the_tree_epilogue_matches_the_host_loop() {
    let want = reference();
    assert_eq!(run(Mutant::None), want);
    // both clamps fire somewhere and are idle somewhere
    assert!(want.d.contains(&CAP) && want.d.iter().any(|v| *v < 0));
    assert!(want.g[0] < 0);
}

#[test]
fn the_tree_mutants_fail_by_value() {
    let want = reference();
    for m in [
        Mutant::SwappedBroadcasts,
        Mutant::ScaleFirst,
        Mutant::AuxFromClamped,
    ] {
        assert_ne!(run(m), want, "{m:?}");
    }
}
