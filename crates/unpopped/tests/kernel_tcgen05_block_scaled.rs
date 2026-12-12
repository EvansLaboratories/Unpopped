// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Block-scaled `tcgen05.mma`** (`Stmt::Tcgen05Mma::block_scale`; PTX ISA 9.5 9.7.18.10.7, Figures 237, 239, 241, 257-259):
//! `D = (A * scale_A) . (B * scale_B) + D` with the scale matrices in tensor memory. The reference here is written from the
//! figures, independent of the oracle: tensor-memory word `(lane l, column c)` of the scale of `A` holds the scale of row
//! `32 c + l`, that of `B` the scale of column `32 c + l` (duplicated to all four 32-lane partitions); a row's `vec` scales
//! are consecutive bytes of the word from byte `SFA_ID`.
//!
//! Tensor memory is written only by an MMA, so the scale words are made by two bf16 products whose `D` is the word: a word
//! is an `f32` bit pattern, and every pattern used here is a normal float that three bf16 chunks add up to exactly.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, OperandLayout, Param, Place, Stmt,
    Tcgen05BlockScale, Tcgen05ScaleKind, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::{ElementKind, Fp8E4M3FN, Fp8E5M2};

const U32: ElementKind = ElementKind::U32;
const BF16: ElementKind = ElementKind::Bf16;
const F32: ElementKind = ElementKind::F32;
const FP4: ElementKind = ElementKind::F4E2M1;
const E4: ElementKind = ElementKind::Fp8E4M3FN;
const E5: ElementKind = ElementKind::Fp8E5M2;
const UE8: ElementKind = ElementKind::F8E8M0;
const UE4: ElementKind = ElementKind::F8UE4M3;

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}
fn local(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
}
fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}
fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Mul(Box::new(a), Box::new(b))
}
fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}
fn buf(buffer: u32, i: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![i],
    }
}
fn alloc(a: u32, i: ScalarExpr) -> Place {
    Place::Alloc { alloc: a, index: i }
}
fn counted(var: u32, end: i64, body: Vec<Stmt>) -> Stmt {
    Stmt::For {
        unroll: unpopped::kernel::Unroll::None,
        local: var,
        start: u(0),
        end: u(end),
        step: u(1),
        body: Block(body),
    }
}
fn on_thread0(body: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond: ScalarExpr::Binary(BinaryOp::CmpEq, Box::new(tid()), Box::new(u(0))),
        then: Block(body),
        els: Block(vec![]),
    }
}

/// One scenario.
#[derive(Clone, Copy)]
struct Sc {
    kind: Tcgen05ScaleKind,
    vec: u32,
    sty: ElementKind,
    a_ty: ElementKind,
    b_ty: ElementKind,
    n: u32,
    sfa_id: u32,
    sfb_id: u32,
    /// Whether the scale of `B` is duplicated to all four lane partitions.
    dup: bool,
    sfa_col: i64,
    sfb_col: i64,
}

impl Sc {
    fn mxf8(a_ty: ElementKind, b_ty: ElementKind, n: u32) -> Self {
        Sc {
            kind: Tcgen05ScaleKind::Mxf8f6f4,
            vec: 1,
            sty: UE8,
            a_ty,
            b_ty,
            n,
            sfa_id: 0,
            sfb_id: 0,
            dup: true,
            sfa_col: 2,
            sfb_col: 1,
        }
    }
    fn mxf4(kind: Tcgen05ScaleKind, vec: u32, sty: ElementKind, n: u32) -> Self {
        Sc {
            kind,
            vec,
            sty,
            a_ty: FP4,
            b_ty: FP4,
            n,
            ..Sc::mxf8(FP4, FP4, n)
        }
    }
    fn k(self) -> usize {
        if self.kind == Tcgen05ScaleKind::Mxf8f6f4 {
            32
        } else {
            64
        }
    }
    /// 4-bit operands that are not packed two to a byte with no padding (`.kind::mxf8f6f4` pads 16-element slots).
    fn padded_fp4(self, ty: ElementKind) -> bool {
        ty == FP4 && self.kind == Tcgen05ScaleKind::Mxf8f6f4
    }
    /// The element type of a tile's `Shared` allocation and of its input buffer.
    fn tile_ty(self, ty: ElementKind) -> ElementKind {
        if ty == FP4 { ElementKind::U8 } else { ty }
    }
    fn buf_ty(self, ty: ElementKind) -> ElementKind {
        if ty == FP4 && !self.padded_fp4(ty) {
            ElementKind::U8
        } else {
            ty
        }
    }
    fn d_cols(self) -> u32 {
        self.n.next_power_of_two().max(32)
    }
    fn block_scale(self) -> Tcgen05BlockScale {
        Tcgen05BlockScale {
            kind: self.kind,
            vec: self.vec,
            scale_ty: self.sty,
            sfa: 6,
            sfa_col: u(self.sfa_col),
            sfa_id: self.sfa_id,
            sfb: 7,
            sfb_col: u(self.sfb_col),
            sfb_id: self.sfb_id,
        }
    }
}

/// Each of 128 threads copies `total / 128` elements of buffer `src` into `Shared` allocation `dst`.
fn copy(src: u32, dst: u32, total: i64, tmp: u32) -> Stmt {
    let per = total / 128;
    counted(
        0,
        per,
        vec![
            Stmt::Let {
                local: 1,
                init: add(mul(tid(), u(per)), local(0)),
            },
            Stmt::Load {
                local: tmp,
                place: buf(src, local(1)),
            },
            Stmt::Store {
                place: alloc(dst, local(1)),
                value: local(tmp),
            },
            Stmt::ProxyFence {
                space: MemorySpace::Shared,
            },
        ],
    )
}

fn body(sc: Sc) -> Vec<Stmt> {
    let n = i64::from(sc.n);
    let mma_bf16 = |a: u32, b: u32, d: u32, col: i64| Stmt::Tcgen05Mma {
        n: 8,
        ab: BF16,
        acc: F32,
        a: alloc(a, u(0)),
        b: alloc(b, u(0)),
        d,
        d_col: u(col),
        scale_d: u(0),
        a_layout: OperandLayout::RowMajor,
        b_layout: OperandLayout::RowMajor,
        m: 128,
        d_lane: 0,
        b_ty: None,
        negate_a: false,
        negate_b: false,
        disable_output_lane: [0; 4],
        block_scale: None,
    };
    let main = Stmt::Tcgen05Mma {
        n: sc.n,
        ab: sc.a_ty,
        acc: F32,
        a: alloc(0, u(0)),
        b: alloc(1, u(0)),
        d: 2,
        d_col: u(0),
        scale_d: u(0),
        a_layout: OperandLayout::RowMajor,
        b_layout: OperandLayout::RowMajor,
        m: 128,
        d_lane: 0,
        b_ty: (sc.b_ty != sc.a_ty).then_some(sc.b_ty),
        negate_a: false,
        negate_b: false,
        disable_output_lane: [0; 4],
        block_scale: Some(sc.block_scale()),
    };
    let mut opening = vec![
        Stmt::Tcgen05Alloc {
            d: 2,
            ncols: sc.d_cols(),
        },
        Stmt::Tcgen05Alloc { d: 6, ncols: 32 },
        Stmt::Tcgen05Alloc { d: 7, ncols: 32 },
        Stmt::MbarInit {
            bar: alloc(3, u(0)),
            count: u(1),
        },
    ];
    let padded = sc.padded_fp4(sc.a_ty) || sc.padded_fp4(sc.b_ty);
    if padded {
        opening.push(Stmt::MbarInit {
            bar: alloc(5, u(0)),
            count: u(1),
        });
    }
    let mut out = vec![on_thread0(opening)];
    let k = sc.k() as i64;
    let mut fill = Vec::new();
    let mut bytes = 0;
    for (ty, buffer, tile, rows, tmp) in
        [(sc.a_ty, 0u32, 0u32, 128i64, 2u32), (sc.b_ty, 1, 1, n, 4)]
    {
        if sc.padded_fp4(ty) {
            fill.push(Stmt::CopyUnpack {
                dst: alloc(tile, u(0)),
                src: buf(buffer, u(0)),
                groups: (rows * 2) as u32,
                bar: alloc(5, u(0)),
            });
            bytes += rows * 32;
        } else if ty == FP4 {
            out.push(copy(buffer, tile, rows * 32, tmp));
        } else {
            out.push(copy(buffer, tile, rows * k, tmp));
        }
    }
    out.push(copy(3, 8, 128 * 16, 5));
    out.push(copy(4, 9, 8 * 16, 5));
    out.push(copy(5, 10, 128 * 16, 5));
    out.push(copy(6, 11, 8 * 16, 5));
    out.push(Stmt::barrier(Scope::Block));
    if padded {
        fill.push(Stmt::MbarArrive {
            bar: alloc(5, u(0)),
            tx: Some(u(bytes)),
        });
        fill.push(Stmt::MbarWait {
            bar: alloc(5, u(0)),
            parity: u(0),
        });
    }
    // the words go where the scale is read from (the writer's eight columns must fit the 32 of the allocation)
    fill.push(mma_bf16(8, 9, 6, sc.sfa_col.min(24)));
    fill.push(mma_bf16(10, 11, 7, sc.sfb_col.min(24)));
    fill.push(main);
    fill.push(Stmt::Tcgen05Commit {
        bar: alloc(3, u(0)),
    });
    out.push(on_thread0(fill));
    out.push(Stmt::MbarWait {
        bar: alloc(3, u(0)),
        parity: u(0),
    });
    out.push(Stmt::Tcgen05Ld {
        src: 2,
        col: u(0),
        count: sc.n,
        dst: 4,
    });
    out.push(counted(
        0,
        n,
        vec![
            Stmt::Load {
                local: 3,
                place: alloc(4, local(0)),
            },
            Stmt::Store {
                place: buf(2, add(mul(tid(), u(n)), local(0))),
                value: local(3),
            },
        ],
    ));
    out.push(Stmt::barrier(Scope::Block));
    out.push(on_thread0(vec![
        Stmt::Tcgen05Dealloc {
            d: 2,
            ncols: sc.d_cols(),
        },
        Stmt::Tcgen05Dealloc { d: 6, ncols: 32 },
        Stmt::Tcgen05Dealloc { d: 7, ncols: 32 },
    ]));
    out
}

/// Params: 0 `a_in`, 1 `b_in`, 2 `out` (f32 `[128 * n]`), 3 to 6 the bf16 inputs of the two scale-writing products. Allocs: 0 `a`,
/// 1 `b`, 2 `D` tmem, 3 `bar`, 4 `frag`, 5 `copy_bar`, 6 `sfa` tmem, 7 `sfb` tmem, 8 to 11 the scale-writing tiles.
fn kernel(sc: Sc) -> KernelFn {
    let n = i64::from(sc.n);
    let mut k = KernelFn::new(
        "tcgen05_block_scaled",
        F32,
        vec![
            Param::buffer("a_in", sc.buf_ty(sc.a_ty), BufferRole::Read, Some(1)),
            Param::buffer("b_in", sc.buf_ty(sc.b_ty), BufferRole::Read, Some(1)),
            Param::buffer("out", F32, BufferRole::ReadWrite, Some(1)),
            Param::buffer("wa_a", BF16, BufferRole::Read, Some(1)),
            Param::buffer("wa_b", BF16, BufferRole::Read, Some(1)),
            Param::buffer("wb_a", BF16, BufferRole::Read, Some(1)),
            Param::buffer("wb_b", BF16, BufferRole::Read, Some(1)),
        ],
        vec![
            LocalDecl::scalar(U32),
            LocalDecl::scalar(U32),
            LocalDecl::scalar(sc.tile_ty(sc.a_ty)),
            LocalDecl::scalar(F32),
            LocalDecl::scalar(sc.tile_ty(sc.b_ty)),
            LocalDecl::scalar(BF16),
        ],
        Block(body(sc)),
    )
    .with_launch(LaunchShape::new([128, 1, 1], [1, 1, 1]).with_subgroup(32, 32));
    let rows = |ty: ElementKind, r: i64| {
        if ty == FP4 { r * 32 } else { r * sc.k() as i64 }
    };
    let shared = |name: &str, ty, len: i64| {
        AllocDecl::new(name, MemorySpace::Shared, ty, Extent::Static(len as u32))
    };
    k.allocs = vec![
        shared("a", sc.tile_ty(sc.a_ty), rows(sc.a_ty, 128)),
        shared("b", sc.tile_ty(sc.b_ty), rows(sc.b_ty, n)),
        AllocDecl::new(
            "tmem",
            MemorySpace::Tensor,
            F32,
            Extent::Static(128 * sc.d_cols()),
        ),
        shared("bar", ElementKind::U64, 1),
        AllocDecl::new("frag", MemorySpace::Private, F32, Extent::Static(sc.n)),
        shared("copy_bar", ElementKind::U64, 1),
        AllocDecl::new("sfa", MemorySpace::Tensor, F32, Extent::Static(128 * 32)),
        AllocDecl::new("sfb", MemorySpace::Tensor, F32, Extent::Static(128 * 32)),
        shared("wa_a", BF16, 128 * 16),
        shared("wa_b", BF16, 8 * 16),
        shared("wb_a", BF16, 128 * 16),
        shared("wb_b", BF16, 8 * 16),
    ];
    k
}

// ---- the operands ----------------------------------------------------------------------------------------------

/// e2m1 codes: sign bit 3, magnitude from the table.
fn e2m1(code: u8) -> f64 {
    let mag = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(code & 7)];
    if code & 8 != 0 { -mag } else { mag }
}
fn a_code(m: usize, k: usize) -> u8 {
    ((m * 3 + k * 5 + 1) % 16) as u8
}
fn b_code(j: usize, k: usize) -> u8 {
    ((j * 7 + k * 3 + 2) % 16) as u8
}
/// Small non-negative integers are exact in e4m3 and e5m2.
fn a8(m: usize, k: usize) -> f32 {
    ((m * 3 + k * 2) % 5) as f32
}
fn b8(j: usize, k: usize) -> f32 {
    ((j * 2 + k * 3 + 1) % 5) as f32
}
fn a_val(sc: Sc, m: usize, k: usize) -> f64 {
    if sc.a_ty == FP4 {
        e2m1(a_code(m, k))
    } else {
        f64::from(a8(m, k))
    }
}
fn b_val(sc: Sc, j: usize, k: usize) -> f64 {
    if sc.b_ty == FP4 {
        e2m1(b_code(j, k))
    } else {
        f64::from(b8(j, k))
    }
}

fn input(sc: Sc, ty: ElementKind, rows: usize, f: impl Fn(usize, usize) -> (u8, f32)) -> KernelArg {
    let k = if sc.k() == 64 || ty != FP4 {
        sc.k()
    } else {
        32
    };
    let elems: Vec<(u8, f32)> = (0..rows * k).map(|i| f(i / k, i % k)).collect();
    let (elem, bytes): (ElementKind, Vec<u8>) = match ty {
        FP4 => {
            let packed: Vec<u8> = elems.chunks(2).map(|p| p[0].0 | (p[1].0 << 4)).collect();
            (sc.buf_ty(FP4), packed)
        }
        E4 => (
            E4,
            elems.iter().map(|e| Fp8E4M3FN::from_f32(e.1).0).collect(),
        ),
        _ => (E5, elems.iter().map(|e| Fp8E5M2::from_f32(e.1).0).collect()),
    };
    // a 4-bit buffer of the padded kind counts elements, a packed one counts bytes
    let len = if ty == FP4 && elem == ElementKind::U8 {
        bytes.len()
    } else {
        rows * k
    };
    KernelArg::Buffer(TypedBuffer::new(elem, vec![len as i64], vec![1], bytes))
}

// ---- the scales ------------------------------------------------------------------------------------------------

/// The scale byte `c` (0..4) of row `x` of `A` (`is_a`) or column `x` of `B`. The top byte of a word keeps the word a normal
/// `f32`: an `ue8m0` scale there is large or tiny, so `A` and `B` take opposite ends (`2^-63` and `2^63`) and the product is
/// near one.
fn scale_byte(sty: ElementKind, is_a: bool, x: usize, c: usize) -> u8 {
    if sty == UE4 {
        0x30 + ((x * 7 + c * 5 + 3 + usize::from(!is_a)) % 16) as u8
    } else if c == 3 {
        if is_a {
            0x3F + (x % 3) as u8
        } else {
            0xBD + (x % 3) as u8
        }
    } else {
        0x7C + ((x * if is_a { 5 } else { 3 } + c * 3 + usize::from(!is_a)) % 5) as u8
    }
}
fn scale_value(sty: ElementKind, byte: u8) -> f64 {
    if sty == UE4 {
        // ue4m3: exponent bits 6:3 (bias 7), mantissa bits 2:0; every byte here has a nonzero exponent
        let (e, m) = (i32::from(byte >> 3) & 0xF, f64::from(byte & 7));
        (1.0 + m / 8.0) * 2f64.powi(e - 7)
    } else {
        2f64.powi(i32::from(byte) - 127)
    }
}
fn word(sty: ElementKind, is_a: bool, x: usize) -> u32 {
    u32::from_le_bytes([0, 1, 2, 3].map(|c| scale_byte(sty, is_a, x, c)))
}

/// `x` as three bf16 values (as `f32`s, bit-exact in bf16) whose exact sum is `x`.
fn chunks(w: u32) -> [f32; 3] {
    let x = f64::from(f32::from_bits(w));
    assert!(x.is_normal(), "a scale word is a normal float: {w:#x}");
    let hi = f64::from(f32::from_bits(w & 0xFFFF_0000));
    let trunc8 = |v: f64| f64::from_bits(v.to_bits() & !((1u64 << 45) - 1));
    let r = x - hi;
    let mid = trunc8(r);
    let lo = r - mid;
    assert_eq!(hi + mid + lo, x);
    [hi as f32, mid as f32, lo as f32]
}
fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}
fn bf16_buf(v: &[f32]) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::new(
        BF16,
        vec![v.len() as i64],
        vec![1],
        bf16_bytes(v),
    ))
}

/// The inputs of the product that writes the scale of `A` (`is_a`) or `B` into tensor memory: `D[lane][c]` = the word at
/// `(lane, c)`, `c` in 0..4: word `c` of lane `l` is the scale of row/column `32 c + l`. For `B` with `dup` off, partition 2
/// holds a word that differs in the byte `B` reads.
fn writer(sc: Sc, is_a: bool) -> (KernelArg, KernelArg) {
    let mut a_in = vec![0f32; 128 * 16];
    for lane in 0..128 {
        for c in 0..4 {
            let x = 32 * c + lane % 32;
            let mut w = word(sc.sty, is_a, x);
            if !is_a && !sc.dup && lane / 32 == 2 {
                w ^= 1 << (8 * sc.sfb_id);
            }
            for (t, ch) in chunks(w).into_iter().enumerate() {
                a_in[lane * 16 + 3 * c + t] = ch;
            }
        }
    }
    let mut b_in = vec![0f32; 8 * 16];
    for c in 0..4 {
        for t in 0..3 {
            b_in[c * 16 + 3 * c + t] = 1.0;
        }
    }
    (bf16_buf(&a_in), bf16_buf(&b_in))
}

fn run(k: &KernelFn, sc: Sc) -> Result<Vec<f32>, KernelTrap> {
    assert_eq!(check_kernel(k), Ok(()));
    let (wa_a, wa_b) = writer(sc, true);
    let (wb_a, wb_b) = writer(sc, false);
    let len = 128 * sc.n as usize;
    let a = input(sc, sc.a_ty, 128, |m, k| (a_code(m, k), a8(m, k)));
    let b = input(sc, sc.b_ty, sc.n as usize, |j, k| (b_code(j, k), b8(j, k)));
    let mut args = [
        a,
        b,
        KernelArg::Buffer(TypedBuffer::new(
            F32,
            vec![len as i64],
            vec![1],
            vec![0; len * 4],
        )),
        wa_a,
        wa_b,
        wb_a,
        wb_b,
    ];
    run_launch(k, &mut args)?;
    let KernelArg::Buffer(b) = &args[2] else {
        unreachable!("a buffer")
    };
    Ok(b.bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

/// `D[m][j] = sum_c sA[m][c] sB[j][c] sum_{k in chunk c} A[m][k] B[j][k]`, in `f64` and rounded once.
fn expected(sc: Sc) -> Vec<f32> {
    let chunk = sc.k() / sc.vec as usize;
    let mut out = Vec::new();
    for m in 0..128 {
        for j in 0..sc.n as usize {
            let d: f64 = (0..sc.k())
                .map(|k| {
                    let c = k / chunk;
                    let sa =
                        scale_value(sc.sty, scale_byte(sc.sty, true, m, sc.sfa_id as usize + c));
                    let sb =
                        scale_value(sc.sty, scale_byte(sc.sty, false, j, sc.sfb_id as usize + c));
                    sa * sb * a_val(sc, m, k) * b_val(sc, j, k)
                })
                .sum();
            out.push(d as f32);
        }
    }
    out
}

#[test]
fn mxf8f6f4_one_scale_per_row_matches_the_reference_for_fp8_pairs() {
    for (a, b) in [(E4, E4), (E5, E5), (E4, E5), (E5, E4)] {
        for n in [8u32, 64] {
            let sc = Sc::mxf8(a, b, n);
            assert_eq!(
                run(&kernel(sc), sc),
                Ok(expected(sc)),
                "{a:?} x {b:?}, n = {n}"
            );
        }
    }
}

#[test]
fn the_scale_id_picks_the_byte_of_the_word() {
    let mut seen = Vec::new();
    for (ia, ib) in [(0, 0), (1, 2), (3, 1), (2, 3)] {
        let sc = Sc {
            sfa_id: ia,
            sfb_id: ib,
            ..Sc::mxf8(E4, E4, 8)
        };
        let got = run(&kernel(sc), sc).expect("runs");
        assert_eq!(got, expected(sc), "SFA_ID {ia}, SFB_ID {ib}");
        seen.push(got);
    }
    // the four choices are four different products: no byte is ignored
    for i in 0..seen.len() {
        for j in i + 1..seen.len() {
            assert_ne!(seen[i], seen[j], "choices {i} and {j} agree");
        }
    }
}

#[test]
fn mxf8f6f4_takes_padded_fp4_operands() {
    for n in [8u32, 64] {
        let sc = Sc::mxf8(FP4, FP4, n);
        assert_eq!(run(&kernel(sc), sc), Ok(expected(sc)), "n = {n}");
    }
    let mixed = Sc::mxf8(FP4, E4, 8);
    assert_eq!(
        run(&kernel(mixed), mixed),
        Ok(expected(mixed)),
        "fp4 x e4m3"
    );
}

#[test]
fn mxf4_packed_fp4_with_two_scales_per_row() {
    for (id_a, id_b, n) in [(0, 0, 8), (2, 0, 8), (0, 2, 64), (2, 2, 128)] {
        let sc = Sc {
            sfa_id: id_a,
            sfb_id: id_b,
            ..Sc::mxf4(Tcgen05ScaleKind::Mxf4, 2, UE8, n)
        };
        assert_eq!(
            run(&kernel(sc), sc),
            Ok(expected(sc)),
            "SFA_ID {id_a}, SFB_ID {id_b}, n = {n}"
        );
    }
}

#[test]
fn mxf4nvf4_takes_both_scale_types_and_both_vector_sizes() {
    for (vec, sty) in [(2, UE8), (2, UE4), (4, UE8), (4, UE4)] {
        for n in [8u32, 128] {
            let sc = Sc::mxf4(Tcgen05ScaleKind::Mxf4Nvf4, vec, sty, n);
            assert_eq!(
                run(&kernel(sc), sc),
                Ok(expected(sc)),
                "scale_vec {vec}, {sty:?}, n = {n}"
            );
        }
    }
}

#[test]
fn a_scale_of_b_that_is_not_duplicated_to_every_partition_traps() {
    let sc = Sc {
        dup: false,
        ..Sc::mxf8(E4, E4, 8)
    };
    assert!(
        matches!(run(&kernel(sc), sc), Err(KernelTrap::TmemMisuse { .. })),
        "partition 2 differs in the byte B reads"
    );
    // control: the same kernel with the duplication in place runs
    let ok = Sc { dup: true, ..sc };
    assert_eq!(run(&kernel(ok), ok), Ok(expected(ok)));
}

#[test]
fn a_scale_column_past_the_allocation_traps() {
    let sc = Sc {
        sfa_col: 30,
        ..Sc::mxf8(E4, E4, 8)
    };
    assert!(
        matches!(
            run(&kernel(sc), sc),
            Err(KernelTrap::AllocOutOfBounds { alloc: 6 })
        ),
        "four columns from 30 do not fit 32"
    );
}

#[test]
fn the_checker_applies_the_table_70_and_71_rules() {
    let refused = |sc: Sc, edit: &dyn Fn(&mut Tcgen05BlockScale)| {
        let mut k = kernel(sc);
        fn each(stmts: &mut [Stmt], edit: &dyn Fn(&mut Tcgen05BlockScale)) {
            for s in stmts {
                match s {
                    Stmt::Tcgen05Mma {
                        block_scale: Some(bs),
                        ..
                    } => edit(bs),
                    Stmt::If { then, .. } => each(&mut then.0, edit),
                    _ => {}
                }
            }
        }
        each(&mut k.body.0, edit);
        matches!(
            check_kernel(&k),
            Err(KernelError::Tcgen05Unsupported { .. })
        )
    };
    let base = Sc::mxf8(E4, E4, 8);
    assert_eq!(check_kernel(&kernel(base)), Ok(()), "the control passes");
    assert!(refused(base, &|b| b.vec = 2), "mxf8f6f4 is 1X only");
    assert!(
        refused(base, &|b| b.scale_ty = UE4),
        "mxf8f6f4 scales are ue8m0"
    );
    assert!(refused(base, &|b| b.sfa_id = 4), "SFA_ID is 0 to 3 for 1X");
    assert!(refused(base, &|b| b.sfb_id = 4), "SFB_ID is 0 to 3 for 1X");
    let two = Sc::mxf4(Tcgen05ScaleKind::Mxf4, 2, UE8, 8);
    assert_eq!(check_kernel(&kernel(two)), Ok(()));
    assert!(refused(two, &|b| b.vec = 4), "mxf4 is 2X only");
    assert!(refused(two, &|b| b.sfa_id = 1), "SFA_ID is 0 or 2 for 2X");
    assert!(refused(two, &|b| b.scale_ty = UE4), "mxf4 scales are ue8m0");
    let nv = Sc::mxf4(Tcgen05ScaleKind::Mxf4Nvf4, 4, UE4, 8);
    assert_eq!(check_kernel(&kernel(nv)), Ok(()));
    assert!(
        refused(nv, &|b| b.scale_ty = ElementKind::F8UE5M3),
        "the statement has no ue5m3 scale form"
    );
    assert!(refused(nv, &|b| b.sfa_id = 2), "SFA_ID is 0 for 4X");
    assert!(refused(nv, &|b| b.vec = 3), "no 3X");
    assert!(
        refused(nv, &|b| b.sfa = 3),
        "the scale is a Tensor allocation"
    );
    assert!(
        refused(nv, &|b| b.kind = Tcgen05ScaleKind::Mxf8f6f4),
        "FP4 packed needs mxf4"
    );
}
