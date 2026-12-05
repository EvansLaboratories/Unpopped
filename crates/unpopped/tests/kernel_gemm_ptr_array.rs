// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Pointer-array (batched) GEMM at the kernel layer** (ROADMAP U9 / U9c; `docs/options-u9c-pointer-values.md`). Each
//! problem names its `A`, `B` and `C` by a **byte offset** into an arena and a byte stride (the `gemm_batch` argument form),
//! and every access is a `Place::Raw`. The problems have different shapes, sit in the arena out of order with poisoned
//! gaps, and two of them share one `B`. The whole destination arena is compared with a host reference written into the same
//! poison, so a stray write shows. Mutants (the first problem's `A` pointer used for all, `B` taken as contiguous, `C`
//! taken as contiguous) fail by value.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, Unroll, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind as E;

/// Table columns: `m, n, k, a, b, c, lda, ldb, ldc` (offsets and strides in bytes).
const COLS: usize = 9;
const SIDE: u32 = 4;
const SRC: usize = 256;
const DST: usize = 192;
const POISON: u8 = 0x5A;

/// Problems 0 and 2 share the `B` at byte 100. `A` and `B` regions are out of problem order, with gaps.
const TABLE: [[i64; COLS]; 3] = [
    [3, 2, 4, 144, 100, 120, 20, 12, 12],
    [4, 4, 2, 200, 4, 8, 12, 20, 20],
    [2, 2, 4, 60, 100, 164, 20, 12, 16],
];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mutant {
    None,
    /// every problem reads `A` through problem 0's pointer
    FirstAPointer,
    /// `B`'s row stride is taken as `n` elements, not `ldb`
    ContiguousB,
    /// `C`'s row stride is taken as `n` elements, not `ldc`
    ContiguousC,
}

fn l(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
}

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), E::U32)
}

fn long(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), E::I64)
}

fn wide(x: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Cast(
        Box::new(x),
        CastSpec {
            to: E::I64,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    )
}

fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}

fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Mul(Box::new(a), Box::new(b))
}

/// `base + row * stride + col * 4`, all in bytes; `row` is `I64`.
fn raw(buffer: u32, base: u32, row: ScalarExpr, stride: ScalarExpr, col: ScalarExpr) -> Place {
    Place::Raw {
        buffer,
        byte_offset: add(add(l(base), mul(row, stride)), mul(col, long(4))),
        elem: E::I32,
    }
}

/// Locals: 0..9 the table row (`I64`), 9 `acc`, 10 `kk`, 11 `a`, 12 `b`.
fn read_row(m: Mutant) -> Vec<Stmt> {
    (0..COLS as u32)
        .map(|j| {
            let problem = if m == Mutant::FirstAPointer && j == 3 {
                u(0)
            } else {
                ScalarExpr::Exec(ExecId::BlockIdx(0))
            };
            Stmt::Load {
                local: j,
                place: Place::Logical {
                    buffer: 0,
                    coords: vec![problem, u(i64::from(j))],
                },
            }
        })
        .collect()
}

fn problem(m: Mutant) -> Vec<Stmt> {
    let r = ScalarExpr::Exec(ExecId::ThreadIdx(1));
    let c = ScalarExpr::Exec(ExecId::ThreadIdx(0));
    let contiguous = mul(l(1), long(4));
    let ldb = if m == Mutant::ContiguousB {
        contiguous.clone()
    } else {
        l(7)
    };
    let ldc = if m == Mutant::ContiguousC {
        contiguous
    } else {
        l(8)
    };
    vec![
        Stmt::Let {
            local: 9,
            init: ScalarExpr::ConstInt(0, E::I32),
        },
        Stmt::For {
            unroll: Unroll::None,
            local: 10,
            start: long(0),
            end: l(2),
            step: long(1),
            body: Block(vec![
                Stmt::Load {
                    local: 11,
                    place: raw(1, 3, wide(r.clone()), l(6), l(10)),
                },
                Stmt::Load {
                    local: 12,
                    place: raw(1, 4, l(10), ldb, wide(c.clone())),
                },
                Stmt::Assign {
                    local: 9,
                    value: add(l(9), mul(l(11), l(12))),
                },
            ]),
        },
        Stmt::Store {
            place: raw(2, 5, wide(r), ldc, wide(c)),
            value: l(9),
        },
    ]
}

/// Buffers: 0 `tbl` `I64` `[P, 9]`, 1 the source arena `U8`, 2 the destination arena `U8`. Block `p` is problem `p`.
fn kernel(m: Mutant) -> KernelFn {
    let inside = |id: u8, bound: u32| {
        ScalarExpr::Binary(
            unpopped::ir::BinaryOp::CmpLt,
            Box::new(wide(ScalarExpr::Exec(ExecId::ThreadIdx(id)))),
            Box::new(l(bound)),
        )
    };
    let mut body = read_row(m);
    body.push(Stmt::If {
        cond: inside(1, 0),
        then: Block(vec![Stmt::If {
            cond: inside(0, 1),
            then: Block(problem(m)),
            els: Block(vec![]),
        }]),
        els: Block(vec![]),
    });
    let mut locals: Vec<LocalDecl> = (0..COLS).map(|_| LocalDecl::scalar(E::I64)).collect();
    locals.extend([E::I32, E::I64, E::I32, E::I32].map(LocalDecl::scalar));
    KernelFn::new(
        "gemm_ptr_array",
        E::I32,
        vec![
            Param::buffer("tbl", E::I64, BufferRole::Read, Some(2)),
            Param::buffer("src", E::U8, BufferRole::Read, Some(1)),
            Param::buffer("dst", E::U8, BufferRole::ReadWrite, Some(1)),
        ],
        locals,
        Block(body),
    )
    .with_launch(LaunchShape::new(
        [SIDE, SIDE, 1],
        [TABLE.len() as u32, 1, 1],
    ))
}

fn put(arena: &mut [u8], at: i64, v: i32) {
    arena[at as usize..at as usize + 4].copy_from_slice(&v.to_le_bytes());
}

fn get(arena: &[u8], at: i64) -> i32 {
    i32::from_le_bytes(arena[at as usize..at as usize + 4].try_into().unwrap())
}

/// The source arena: poison everywhere but the operands, which have mixed signs and differ per position.
fn source() -> Vec<u8> {
    let mut src = vec![POISON; SRC];
    for (p, [m, n, k, a, b, _, lda, ldb, _]) in TABLE.into_iter().enumerate() {
        for r in 0..m {
            for kk in 0..k {
                let v = (7 * r + 3 * kk + 5 * p as i64) % 11 - 5;
                put(&mut src, a + r * lda + kk * 4, v as i32);
            }
        }
        for kk in 0..k {
            for c in 0..n {
                let v = (5 * kk + 2 * c + b) % 9 - 3;
                put(&mut src, b + kk * ldb + c * 4, v as i32);
            }
        }
    }
    src
}

fn reference() -> Vec<u8> {
    let src = source();
    let mut dst = vec![POISON; DST];
    for [m, n, k, a, b, c, lda, ldb, ldc] in TABLE {
        for r in 0..m {
            for col in 0..n {
                let acc: i32 = (0..k)
                    .map(|kk| get(&src, a + r * lda + kk * 4) * get(&src, b + kk * ldb + col * 4))
                    .sum();
                put(&mut dst, c + r * ldc + col * 4, acc);
            }
        }
    }
    dst
}

fn buf(e: E, shape: Vec<i64>, strides: Vec<i64>, bytes: Vec<u8>) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::new(e, shape, strides, bytes))
}

fn run(m: Mutant) -> Vec<u8> {
    let k = kernel(m);
    assert_eq!(check_kernel(&k), Ok(()), "{m:?}");
    let tbl: Vec<u8> = TABLE
        .iter()
        .flatten()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let rows = TABLE.len() as i64;
    let mut args = [
        buf(E::I64, vec![rows, COLS as i64], vec![COLS as i64, 1], tbl),
        buf(E::U8, vec![SRC as i64], vec![1], source()),
        buf(E::U8, vec![DST as i64], vec![1], vec![POISON; DST]),
    ];
    run_launch(&k, &mut args).unwrap();
    let KernelArg::Buffer(d) = &args[2] else {
        unreachable!("a buffer")
    };
    d.bytes.clone()
}

#[test]
fn the_pointer_array_gemm_matches_the_host_loop_byte_for_byte() {
    assert_eq!(run(Mutant::None), reference());
}

#[test]
fn the_pointer_and_stride_mutants_fail_by_value() {
    let want = reference();
    for m in [
        Mutant::FirstAPointer,
        Mutant::ContiguousB,
        Mutant::ContiguousC,
    ] {
        assert_ne!(run(m), want, "{m:?}");
    }
}
