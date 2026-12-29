// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A complex warpgroup MMA as a recipe over real tiles** (ROADMAP union row ThunderKittens 20,
//! `docs/design-complex-mma.md`): `d.re = c.re + a.re b.re - a.im b.im` and `d.im = c.im + a.re b.im + a.im b.re` are four
//! `Stmt::Wgmma` into two register accumulators, with `-a.im` written once into its own `Shared` tile. The order follows
//! ThunderKittens' warpgroup-level complex `mma_AB` with a register `d` (`include/ops/group/mma/warpgroup.cuh`, MIT,
//! Copyright (c) 2024-2026 HazyResearch; nothing is copied), which negates on the instruction instead. The values are
//! small integers, so every part is exact and the test says nothing about rounding.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, OperandLayout, Param, Place, Stmt, Unroll, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, Bf16, F16, F32, U16, U32};

const K: usize = 16;
const C_RE: f32 = 100.0;
const C_IM: f32 = -7.0;

// Buffers.
const IN_A_RE: u32 = 0;
const IN_A_IM: u32 = 1;
const IN_B_RE: u32 = 2;
const IN_B_IM: u32 = 3;
const OUT_RE: u32 = 4;
const OUT_IM: u32 = 5;

// Allocations: the four input tiles share their buffers' indices, then `-a.im` and the two accumulators.
const NEG: u32 = 4;
const D_RE: u32 = 5;
const D_IM: u32 = 6;

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn binary(op: BinaryOp, a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Binary(op, Box::new(a), Box::new(b))
}

/// `tid * per + local 0`.
fn mine(per: i64) -> ScalarExpr {
    let tid = ScalarExpr::Exec(ExecId::ThreadIdx(0));
    let first = ScalarExpr::Mul(Box::new(tid), Box::new(u(per)));
    ScalarExpr::Add(Box::new(first), Box::new(ScalarExpr::Local(0)))
}

fn alloc(a: u32, index: ScalarExpr) -> Place {
    Place::Alloc { alloc: a, index }
}

fn buf(buffer: u32, index: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![index],
    }
}

fn counted(end: i64, body: Vec<Stmt>) -> Stmt {
    Stmt::For {
        unroll: Unroll::None,
        local: 0,
        start: u(0),
        end: u(end),
        step: u(1),
        body: Block(body),
    }
}

/// Each thread stores its `per` elements of input buffer `src` into allocation `dst`, the sign bit flipped by `flip`.
fn copy_tile(src: u32, dst: u32, per: i64, flip: Option<ElementKind>) -> Stmt {
    let loaded = ScalarExpr::Local(1);
    let elem_bits = ScalarExpr::Bitcast(Box::new(loaded.clone()), U16);
    let sign = ScalarExpr::ConstInt(0x8000, U16);
    let flipped = binary(BinaryOp::BitXor, elem_bits, sign);
    counted(
        per,
        vec![
            Stmt::Load {
                local: 1,
                place: buf(src, mine(per)),
            },
            Stmt::Store {
                place: alloc(dst, mine(per)),
                value: match flip {
                    Some(elem) => ScalarExpr::Bitcast(Box::new(flipped), elem),
                    None => loaded,
                },
            },
            Stmt::ProxyFence {
                space: MemorySpace::Shared,
            },
        ],
    )
}

fn wgmma(n: u32, elem: ElementKind, acc: ElementKind, a: u32, b: u32, d: u32) -> Stmt {
    Stmt::Wgmma {
        n,
        ab: elem,
        acc,
        a: alloc(a, u(0)),
        b: alloc(b, u(0)),
        d,
        scale_d: u(1),
        a_layout: OperandLayout::RowMajor,
        b_layout: OperandLayout::RowMajor,
        a_regs: None,
        b_ty: None,
        satfinite: false,
    }
}

/// The four input tiles into `Shared`, `-a.im` beside them, and `c` into both `D` accumulators.
fn prologue(elem: ElementKind, acc: ElementKind, n: u32, negate: bool) -> Vec<Stmt> {
    let a_per = (64 * K / 128) as i64;
    let b_per = i64::from(n) * K as i64 / 128;
    let mut body = vec![
        copy_tile(IN_A_RE, IN_A_RE, a_per, None),
        copy_tile(IN_A_IM, IN_A_IM, a_per, None),
        copy_tile(IN_B_RE, IN_B_RE, b_per, None),
        copy_tile(IN_B_IM, IN_B_IM, b_per, None),
        copy_tile(IN_A_IM, NEG, a_per, negate.then_some(elem)),
        Stmt::barrier(Scope::Block),
    ];
    for (d, c) in [(D_RE, C_RE), (D_IM, C_IM)] {
        let value = ScalarExpr::Cast(
            Box::new(ScalarExpr::Const(f64::from(c))),
            CastSpec {
                to: acc,
                round: RoundMode::NearestEven,
                sat: Saturation::Wrap,
            },
        );
        body.push(counted(
            i64::from(n / 2),
            vec![Stmt::Store {
                place: alloc(d, ScalarExpr::Local(0)),
                value,
            }],
        ));
    }
    body
}

/// The four products between a fence and one commit and wait.
fn products(elem: ElementKind, acc: ElementKind, n: u32) -> [Stmt; 7] {
    [
        Stmt::WgmmaFence,
        wgmma(n, elem, acc, IN_A_RE, IN_B_RE, D_RE),
        wgmma(n, elem, acc, NEG, IN_B_IM, D_RE),
        wgmma(n, elem, acc, IN_A_RE, IN_B_IM, D_IM),
        wgmma(n, elem, acc, IN_A_IM, IN_B_RE, D_IM),
        Stmt::WgmmaCommit,
        Stmt::WgmmaWait { pending: 0 },
    ]
}

/// Each thread stores its fragment of both accumulators.
fn epilogue(n: u32) -> [Stmt; 2] {
    let half = i64::from(n / 2);
    [(D_RE, OUT_RE), (D_IM, OUT_IM)].map(|(d, out)| {
        counted(
            half,
            vec![
                Stmt::Load {
                    local: 2,
                    place: alloc(d, ScalarExpr::Local(0)),
                },
                Stmt::Store {
                    place: buf(out, mine(half)),
                    value: ScalarExpr::Local(2),
                },
            ],
        )
    })
}

fn allocs(elem: ElementKind, acc: ElementKind, n: u32) -> Vec<AllocDecl> {
    let shared =
        |name, len: u32| AllocDecl::new(name, MemorySpace::Shared, elem, Extent::Static(len));
    let private = |name| AllocDecl::new(name, MemorySpace::Private, acc, Extent::Static(n / 2));
    vec![
        shared("a_re", 64 * K as u32),
        shared("a_im", 64 * K as u32),
        shared("b_re", n * K as u32),
        shared("b_im", n * K as u32),
        shared("neg", 64 * K as u32),
        private("d_re"),
        private("d_im"),
    ]
}

/// The kernel at `n` columns. `negate` false leaves out the sign flip, the control arm.
fn kernel(elem: ElementKind, acc: ElementKind, n: u32, negate: bool) -> KernelFn {
    let mut body = prologue(elem, acc, n, negate);
    body.extend(products(elem, acc, n));
    body.extend(epilogue(n));
    let input = |name| Param::buffer(name, elem, BufferRole::Read, Some(1));
    let output = |name| Param::buffer(name, acc, BufferRole::ReadWrite, Some(1));
    let mut k = KernelFn::new(
        "wgmma_complex",
        F32,
        vec![
            input("a_re"),
            input("a_im"),
            input("b_re"),
            input("b_im"),
            output("out_re"),
            output("out_im"),
        ],
        vec![
            LocalDecl::scalar(U32),
            LocalDecl::scalar(elem),
            LocalDecl::scalar(acc),
        ],
        Block(body),
    )
    .with_launch(LaunchShape::new([128, 1, 1], [1, 1, 1]).with_subgroup(32, 32));
    k.allocs = allocs(elem, acc, n);
    k
}

// Inputs of both signs, small enough that every sum is exact in `F16`.
fn a_re(m: usize, k: usize) -> f32 {
    ((m * 5 + k * 3) % 7) as f32 - 3.0
}
fn a_im(m: usize, k: usize) -> f32 {
    ((m * 3 + k * 5 + 2) % 7) as f32 - 3.0
}
fn b_re(n: usize, k: usize) -> f32 {
    ((n * 3 + k * 2 + 1) % 5) as f32 - 2.0
}
fn b_im(n: usize, k: usize) -> f32 {
    ((n * 2 + k * 3 + 4) % 5) as f32 - 2.0
}

fn bytes_of(elem: ElementKind, v: f32) -> Vec<u8> {
    match elem {
        Bf16 => half::bf16::from_f32(v).to_le_bytes().to_vec(),
        F16 => half::f16::from_f32(v).to_le_bytes().to_vec(),
        F32 => v.to_le_bytes().to_vec(),
        other => panic!("not an element of this test: {other:?}"),
    }
}

fn arg(elem: ElementKind, values: Vec<f32>) -> KernelArg {
    let bytes = values.iter().flat_map(|&v| bytes_of(elem, v)).collect();
    KernelArg::Buffer(TypedBuffer::new(
        elem,
        vec![values.len() as i64],
        vec![1],
        bytes,
    ))
}

fn tile(elem: ElementKind, rows: usize, f: fn(usize, usize) -> f32) -> KernelArg {
    arg(elem, (0..rows * K).map(|i| f(i / K, i % K)).collect())
}

/// The bytes of the two output buffers.
fn run(elem: ElementKind, acc: ElementKind, n: u32, negate: bool) -> [Vec<u8>; 2] {
    let k = kernel(elem, acc, n, negate);
    assert_eq!(check_kernel(&k), Ok(()));
    let zeros = || arg(acc, vec![0.0; 128 * n as usize / 2]);
    let mut args = [
        tile(elem, 64, a_re),
        tile(elem, 64, a_im),
        tile(elem, n as usize, b_re),
        tile(elem, n as usize, b_im),
        zeros(),
        zeros(),
    ];
    run_launch(&k, &mut args).expect("the interpreter runs it");
    [OUT_RE, OUT_IM].map(|i| {
        let KernelArg::Buffer(b) = &args[i as usize] else {
            unreachable!("a buffer")
        };
        b.bytes.clone()
    })
}

/// The complex product written out, in the order of the `D` fragment (PTX ISA 9.5 Figure 151's thread map, as in
/// `kernel_wgmma.rs`).
fn expected(acc: ElementKind, n: u32) -> [Vec<u8>; 2] {
    let (mut re, mut im) = (Vec::new(), Vec::new());
    for t in 0..128usize {
        for v in 0..n as usize / 2 {
            let row = 16 * (t / 32) + (t % 32) / 4 + 8 * ((v % 4) / 2);
            let col = 8 * (v / 4) + 2 * (t % 4) + v % 2;
            let dot = |a: fn(usize, usize) -> f32, b: fn(usize, usize) -> f32| -> f32 {
                (0..K).map(|k| a(row, k) * b(col, k)).sum()
            };
            re.extend(bytes_of(acc, C_RE + dot(a_re, b_re) - dot(a_im, b_im)));
            im.extend(bytes_of(acc, C_IM + dot(a_re, b_im) + dot(a_im, b_re)));
        }
    }
    [re, im]
}

const TYPES: [(ElementKind, ElementKind); 3] = [(Bf16, F32), (F16, F32), (F16, F16)];

#[test]
fn four_wgmma_give_the_complex_product() {
    for (elem, acc) in TYPES {
        for n in [8, 16] {
            assert_eq!(
                run(elem, acc, n, true),
                expected(acc, n),
                "{elem:?} into {acc:?}, n = {n}"
            );
        }
    }
}

#[test]
fn without_the_negation_only_the_real_part_is_wrong() {
    for (elem, acc) in TYPES {
        let [re, im] = run(elem, acc, 16, false);
        let [want_re, want_im] = expected(acc, 16);
        assert_ne!(re, want_re, "{elem:?} into {acc:?}");
        assert_eq!(im, want_im, "{elem:?} into {acc:?}");
    }
}
