// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`Stmt::Wgmma` on one-bit operands** (`wgmma.mma_async.m64nNk256.s32.b1.b1` with `.and.popc`; ROADMAP U7, TK33):
//! `D[m][j] = D[m][j] + popcount(A[m] & B[j])` over 256 bits. Interpreter and checker only; no emitter lowers it.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, OperandLayout, Param, Place, Stmt, Unroll, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{B1, I32, U32, U64};

const K: i64 = 256;
const INIT: i32 = 1000;

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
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

fn alloc(a: u32, index: ScalarExpr) -> Place {
    Place::Alloc { alloc: a, index }
}

/// A hash of `(row, k, salt)`: the bits are arbitrary, so no regular pattern can pass for the right product.
fn bit(row: usize, k: usize, salt: u64) -> bool {
    let mut x = (row as u64) << 32 | k as u64 | salt << 56;
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x & 4 != 0
}

fn a_bit(m: usize, k: usize) -> bool {
    bit(m, k, 1)
}

fn b_bit(j: usize, k: usize) -> bool {
    bit(j, k, 2)
}

/// The packed `B1` buffer of `rows` rows of 256 bits, bit `i` at byte `i / 8`, bit `i % 8`.
fn packed(rows: usize, f: impl Fn(usize, usize) -> bool) -> KernelArg {
    let mut bytes = vec![0u8; rows * K as usize / 8];
    for r in 0..rows {
        for k in 0..K as usize {
            let i = r * K as usize + k;
            bytes[i / 8] |= u8::from(f(r, k)) << (i % 8);
        }
    }
    KernelArg::Buffer(TypedBuffer::new(
        B1,
        vec![(rows * K as usize) as i64],
        vec![1],
        bytes,
    ))
}

fn global(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![u(0)],
    }
}

fn thread0(body: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond: bin(BinaryOp::CmpEq, tid(), u(0)),
        then: Block(body),
        els: Block(vec![]),
    }
}

/// Thread 0 copies both operands into shared memory and waits for the barrier.
fn stage_inputs(n: u32) -> Vec<Stmt> {
    vec![
        thread0(vec![Stmt::MbarInit {
            bar: alloc(3, u(0)),
            count: u(1),
        }]),
        Stmt::barrier(Scope::Block),
        thread0(vec![
            Stmt::CopyBulk {
                dst: alloc(0, u(0)),
                src: global(0),
                elems: 64 * K as u32,
                bar: alloc(3, u(0)),
            },
            Stmt::CopyBulk {
                dst: alloc(1, u(0)),
                src: global(1),
                elems: n * K as u32,
                bar: alloc(3, u(0)),
            },
            Stmt::MbarArrive {
                bar: alloc(3, u(0)),
                tx: Some(u(i64::from(64 + n) * K / 8)),
            },
            Stmt::MbarWait {
                bar: alloc(3, u(0)),
                parity: u(0),
            },
        ]),
        Stmt::barrier(Scope::Block),
    ]
}

/// A loop over `half` accumulator registers.
fn over_half(half: i64, body: Vec<Stmt>) -> Stmt {
    Stmt::For {
        unroll: Unroll::None,
        local: 0,
        start: u(0),
        end: u(half),
        step: u(1),
        body: Block(body),
    }
}

/// The `wgmma` of `n` columns that the tests edit.
fn b1_wgmma(n: u32, scale_d: i64) -> Stmt {
    Stmt::Wgmma {
        n,
        ab: B1,
        acc: I32,
        a: alloc(0, u(0)),
        b: alloc(1, u(0)),
        d: 2,
        scale_d: u(scale_d),
        a_layout: OperandLayout::RowMajor,
        b_layout: OperandLayout::RowMajor,
        a_regs: None,
        b_ty: None,
        satfinite: false,
    }
}

/// The parameters and allocations of [`kernel`].
fn declare(k: &mut KernelFn, n: u32) {
    k.allocs = vec![
        AllocDecl::new("a", MemorySpace::Shared, B1, Extent::Static(64 * K as u32)),
        AllocDecl::new("b", MemorySpace::Shared, B1, Extent::Static(n * K as u32)),
        AllocDecl::new("d", MemorySpace::Private, I32, Extent::Static(n / 2)),
        AllocDecl::new("bar", MemorySpace::Shared, U64, Extent::Static(1)),
    ];
}

fn kernel(n: u32, scale_d: i64, edit: impl Fn(&mut Stmt)) -> KernelFn {
    let half = i64::from(n / 2);
    let mut wgmma = b1_wgmma(n, scale_d);
    edit(&mut wgmma);
    let mut body = stage_inputs(n);
    body.extend([
        over_half(
            half,
            vec![Stmt::Store {
                place: alloc(2, ScalarExpr::Local(0)),
                value: ScalarExpr::ConstInt(i128::from(INIT), I32),
            }],
        ),
        Stmt::WgmmaFence,
        wgmma,
        Stmt::WgmmaCommit,
        Stmt::WgmmaWait { pending: 0 },
        over_half(
            half,
            vec![
                Stmt::Load {
                    local: 1,
                    place: alloc(2, ScalarExpr::Local(0)),
                },
                Stmt::Store {
                    place: Place::Logical {
                        buffer: 2,
                        coords: vec![add(mul(tid(), u(half)), ScalarExpr::Local(0))],
                    },
                    value: ScalarExpr::Local(1),
                },
            ],
        ),
    ]);
    let mut k = KernelFn::new(
        "wgmma_b1",
        I32,
        vec![
            Param::buffer("a_in", B1, BufferRole::Read, Some(1)),
            Param::buffer("b_in", B1, BufferRole::Read, Some(1)),
            Param::buffer("out", I32, BufferRole::ReadWrite, Some(1)),
        ],
        vec![LocalDecl::scalar(U32), LocalDecl::scalar(I32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([128, 1, 1], [1, 1, 1]).with_subgroup(32, 32));
    declare(&mut k, n);
    k
}

fn run(k: &KernelFn, n: u32) -> Result<Vec<i32>, KernelTrap> {
    check_kernel(k).expect("checks");
    let len = (128 * n / 2) as usize;
    let mut args = [
        packed(64, a_bit),
        packed(n as usize, b_bit),
        KernelArg::Buffer(TypedBuffer::new(
            I32,
            vec![len as i64],
            vec![1],
            vec![0; 4 * len],
        )),
    ];
    run_launch(k, &mut args)?;
    let KernelArg::Buffer(b) = &args[2] else {
        unreachable!("a buffer")
    };
    Ok(b.bytes
        .chunks(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

/// The `(row, column)` of `D` that value `v` of thread `t` holds.
fn position(t: usize, v: usize) -> (usize, usize) {
    let (w, l) = (t / 32, t % 32);
    (
        16 * w + l / 4 + 8 * ((v % 4) / 2),
        8 * (v / 4) + 2 * (l % 4) + v % 2,
    )
}

fn expected(m: usize, j: usize, base: i32) -> i32 {
    base + (0..K as usize)
        .filter(|&k| a_bit(m, k) && b_bit(j, k))
        .count() as i32
}

#[test]
fn the_product_is_the_popcount_of_the_and_of_the_rows() {
    for n in [8, 24, 136] {
        let out = run(&kernel(n, 1, |_| {}), n).expect("runs");
        let half = (n / 2) as usize;
        for t in 0..128 {
            for v in 0..half {
                let (m, j) = position(t, v);
                assert_eq!(out[t * half + v], expected(m, j, INIT), "n {n} t {t} v {v}");
            }
        }
    }
}

#[test]
fn the_reference_is_not_degenerate() {
    let counts: std::collections::BTreeSet<i32> = (0..64)
        .flat_map(|m| (0..8).map(move |j| expected(m, j, 0)))
        .collect();
    assert!(counts.len() > 8, "{counts:?}");
    assert!(counts.iter().all(|&c| 0 < c && c < K as i32));
}

#[test]
fn scale_d_zero_overwrites_the_accumulator() {
    let out = run(&kernel(8, 0, |_| {}), 8).expect("runs");
    for t in 0..128 {
        for v in 0..4 {
            let (m, j) = position(t, v);
            assert_eq!(out[t * 4 + v], expected(m, j, 0));
        }
    }
}

#[test]
fn the_checker_applies_the_b1_rules() {
    let check = |n, edit: &dyn Fn(&mut Stmt)| check_kernel(&kernel(n, 1, edit)).is_ok();
    assert!(check(8, &|_| {}), "the control");
    assert!(!check(12, &|_| {}), "n a multiple of 8");
    let with = |f: fn(&mut Stmt)| move |s: &mut Stmt| f(s);
    assert!(!check(
        8,
        &with(|s| {
            if let Stmt::Wgmma { satfinite, .. } = s {
                *satfinite = true;
            }
        })
    ));
    assert!(!check(
        8,
        &with(|s| {
            if let Stmt::Wgmma { acc, .. } = s {
                *acc = unpopped_vocab::ElementKind::F32;
            }
        })
    ));
    assert!(!check(
        8,
        &with(|s| {
            if let Stmt::Wgmma { b_ty, .. } = s {
                *b_ty = Some(unpopped_vocab::ElementKind::U8);
            }
        })
    ));
}

/// The refusal a `b1` product with `edit` applied draws, in its own words.
fn refusal(edit: impl Fn(&mut Stmt)) -> String {
    match check_kernel(&kernel(8, 1, edit)) {
        Err(unpopped::kernel::KernelError::WgmmaUnsupported { what }) => what.to_string(),
        other => format!("{other:?}"),
    }
}

#[test]
fn each_b1_only_rule_refuses_in_its_own_words() {
    use unpopped::kernel::{Major, Swizzle};
    let b1_words = "a b1 product with A in registers, another B type, satfinite or a layout";
    let canonical = |major| OperandLayout::Canonical {
        major,
        swizzle: Swizzle::None,
        lbo: Some(16),
        sbo: 32,
    };
    // A in registers: the rule fires before any check of the register fragment
    let a_regs = refusal(|s| {
        if let Stmt::Wgmma { a_regs, .. } = s {
            *a_regs = Some(3);
        }
    });
    assert!(a_regs.contains(b1_words), "{a_regs}");
    // another B type, including the type A itself has
    let b_same = refusal(|s| {
        if let Stmt::Wgmma { b_ty, .. } = s {
            *b_ty = Some(B1);
        }
    });
    assert!(b_same.contains(b1_words), "{b_same}");
    // satfinite: the b1 rule comes before the floating-point rule that would also refuse it
    let sat = refusal(|s| {
        if let Stmt::Wgmma { satfinite, .. } = s {
            *satfinite = true;
        }
    });
    assert!(sat.contains(b1_words), "{sat}");
    // a layout other than the row-major tiles, on either operand and in either major
    for major in [Major::K, Major::MN] {
        let a_lay = refusal(|s| {
            if let Stmt::Wgmma { a_layout, .. } = s {
                *a_layout = canonical(major);
            }
        });
        assert!(a_lay.contains(b1_words), "{major:?} A: {a_lay}");
        let b_lay = refusal(|s| {
            if let Stmt::Wgmma { b_layout, .. } = s {
                *b_layout = canonical(major);
            }
        });
        assert!(b_lay.contains(b1_words), "{major:?} B: {b_lay}");
    }
}
