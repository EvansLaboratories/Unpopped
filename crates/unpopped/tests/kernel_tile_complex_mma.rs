// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A complex tile MMA as a recipe over real tiles** (ROADMAP union row ThunderKittens 20,
//! `docs/design-complex-mma.md`): a complex tile is a real tile and an imaginary tile, and `D += A B` is four
//! `Stmt::TileMma` into two accumulators, with the imaginary part of `A` negated once into a scratch tile. No complex
//! statement exists. The order and the two roundings of each part follow ThunderKittens' warp-level complex `mma_AB`
//! (`include/ops/group/mma/warp.cuh`, MIT, Copyright (c) 2024-2026 HazyResearch; nothing is copied).

use unpopped::exec::Scope;
use unpopped::exec::{AllocDecl, LaunchShape};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    BarrierKind, Block, BufferRole, KernelFn, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, Bf16, F16, F32, U16, U32};

// Tiles (also the buffer index of those that are loaded or stored).
const A_RE: u32 = 0;
const A_IM: u32 = 1;
const B_RE: u32 = 2;
const B_IM: u32 = 3;
const C_RE: u32 = 4;
const C_IM: u32 = 5;
const NEG: u32 = 6;

/// The bits of `-0.0`, in `F16` and in `BF16`.
const NEG_ZERO: u16 = 0x8000;

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

/// A constant of the half type `elem`, from its bits.
fn half_const(elem: ElementKind, bits: u16) -> ScalarExpr {
    ScalarExpr::Bitcast(Box::new(ScalarExpr::ConstInt(i128::from(bits), U16)), elem)
}

/// The bits of -1 in `elem`.
fn minus_one(elem: ElementKind) -> u16 {
    match elem {
        F16 => half::f16::from_f32(-1.0).to_bits(),
        Bf16 => half::bf16::from_f32(-1.0).to_bits(),
        other => panic!("not a half type: {other:?}"),
    }
}

/// `NEG = -A_IM`, exact for every value that is not a NaN. `TileAxpby` reads its destination even under `beta = 0`, so
/// the scratch tile is filled first, with `zero`: **`-0.0`** keeps the sign of a zero (`-(+0) + 0 * -0` is `-0`).
fn negate_a_im(elem: ElementKind, zero: u16) -> [Stmt; 2] {
    [
        Stmt::TileFill {
            d: NEG,
            value: half_const(elem, zero),
        },
        Stmt::TileAxpby {
            d: NEG,
            x: A_IM,
            alpha: half_const(elem, minus_one(elem)),
            beta: half_const(elem, 0),
        },
    ]
}

/// The recipe: `(C_RE, C_IM) += (A_RE, A_IM) (B_RE, B_IM)`. `fault` is the mutant that multiplies by `A_IM` where the
/// negated tile belongs.
fn complex_mma(elem: ElementKind, fault: bool) -> Vec<Stmt> {
    let mma = |c: u32, a: u32, b: u32| Stmt::TileMma { d: c, a, b, c };
    let mut body = negate_a_im(elem, NEG_ZERO).to_vec();
    body.extend([
        mma(C_RE, A_RE, B_RE),
        mma(C_RE, if fault { A_IM } else { NEG }, B_IM),
        mma(C_IM, A_RE, B_IM),
        mma(C_IM, A_IM, B_RE),
    ]);
    body
}

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![u(0)],
    }
}

fn load(d: u32, cols: u32) -> Stmt {
    Stmt::TileLoad {
        d,
        src: at(d),
        elements_per_row: u(cols.into()),
        origin: [u(0), u(0)],
        transpose: false,
    }
}

fn store(a: u32, buffer: u32, cols: u32) -> Stmt {
    Stmt::TileStore {
        a,
        dst: at(buffer),
        elements_per_row: u(cols.into()),
        origin: [u(0), u(0)],
        transpose: false,
    }
}

fn kernel(
    name: &str,
    elem: ElementKind,
    acc: ElementKind,
    [m, k, n]: [u32; 3],
    body: Vec<Stmt>,
) -> KernelFn {
    let shapes = [[m, k], [m, k], [k, n], [k, n], [m, n], [m, n], [m, k]];
    let types = [elem, elem, elem, elem, acc, acc, elem];
    let names = ["a_re", "a_im", "b_re", "b_im", "c_re", "c_im", "neg"];
    KernelFn::new(
        name,
        F32,
        (0..7)
            .map(|i| Param::buffer(names[i], types[i], BufferRole::ReadWrite, Some(1)))
            .collect(),
        vec![],
        Block(body),
    )
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
    .with_allocs(
        (0..7)
            .map(|i| AllocDecl::tile(names[i], types[i], shapes[i][0], shapes[i][1]))
            .collect(),
    )
}

fn encode(ty: ElementKind, x: f64) -> Vec<u8> {
    match ty {
        F16 => half::f16::from_f64(x).to_le_bytes().to_vec(),
        Bf16 => half::bf16::from_f64(x).to_le_bytes().to_vec(),
        F32 => (x as f32).to_le_bytes().to_vec(),
        other => panic!("not a float type: {other:?}"),
    }
}

fn decode(ty: ElementKind, raw: &[u8]) -> f64 {
    match ty {
        F16 => half::f16::from_le_bytes([raw[0], raw[1]]).to_f64(),
        Bf16 => half::bf16::from_le_bytes([raw[0], raw[1]]).to_f64(),
        F32 => f64::from(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])),
        other => panic!("not a float type: {other:?}"),
    }
}

/// `x` rounded once to `ty`.
fn round(ty: ElementKind, x: f64) -> f64 {
    decode(ty, &encode(ty, x))
}

fn buffer(ty: ElementKind, bytes: Vec<u8>, len: usize) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::new(ty, vec![len as i64], vec![1], bytes))
}

/// Run the recipe on the six planes (row-major) and return the two accumulators.
fn run(
    elem: ElementKind,
    acc: ElementKind,
    shape @ [m, k, n]: [u32; 3],
    planes: [&[f64]; 6],
    fault: bool,
) -> [Vec<f64>; 2] {
    let cols = [k, k, n, n, n, n];
    let mut body: Vec<Stmt> = (A_RE..=C_IM).map(|d| load(d, cols[d as usize])).collect();
    body.extend(complex_mma(elem, fault));
    // the accumulators go back to the buffers they were loaded from, so the loads are ordered before the stores
    body.push(Stmt::Barrier {
        scope: Scope::Block,
        kind: BarrierKind::Full,
    });
    body.extend([store(C_RE, C_RE, n), store(C_IM, C_IM, n)]);
    let kernel = kernel("complex_mma", elem, acc, shape, body);
    assert_eq!(check_kernel(&kernel), Ok(()), "{elem:?} into {acc:?}");
    let types = [elem, elem, elem, elem, acc, acc];
    let mut args: Vec<KernelArg> = planes
        .iter()
        .zip(types)
        .map(|(p, ty)| buffer(ty, p.iter().flat_map(|&x| encode(ty, x)).collect(), p.len()))
        .collect();
    let scratch = (m * k) as usize;
    args.push(buffer(elem, vec![0; 2 * scratch], scratch));
    run_launch(&kernel, &mut args).unwrap();
    [C_RE, C_IM].map(|i| {
        let KernelArg::Buffer(out) = &args[i as usize] else {
            unreachable!("an accumulator is a buffer")
        };
        let width = if acc == F32 { 4 } else { 2 };
        out.bytes
            .chunks_exact(width)
            .map(|raw| decode(acc, raw))
            .collect()
    })
}

/// The hand formula: each part takes two sums of products in ascending `k`, each rounded once to `acc`.
fn expected(
    acc: ElementKind,
    [m, k, n]: [u32; 3],
    [ar, ai, br, bi, cr, ci]: [&[f64]; 6],
) -> [Vec<f64>; 2] {
    let [m, k, n] = [m, k, n].map(|x| x as usize);
    let (mut re, mut im) = (Vec::new(), Vec::new());
    for r in 0..m {
        for c in 0..n {
            let dot =
                |a: &[f64], b: &[f64]| (0..k).map(|i| a[r * k + i] * b[i * n + c]).sum::<f64>();
            let at = r * n + c;
            re.push(round(acc, round(acc, cr[at] + dot(ar, br)) - dot(ai, bi)));
            im.push(round(acc, round(acc, ci[at] + dot(ar, bi)) + dot(ai, br)));
        }
    }
    [re, im]
}

#[test]
fn four_real_mmas_give_the_complex_product() {
    // small integers and quarters: every sum is exact in each type, so the hand formula is the complex product
    let shape = [2, 3, 2];
    let ar = [1.0, -2.0, 3.0, 0.5, 4.0, -1.0];
    let ai = [2.0, 1.0, -0.5, -3.0, 0.25, 2.0];
    let br = [1.0, 2.0, -1.0, 0.5, 3.0, -2.0];
    let bi = [0.5, -1.0, 2.0, 1.0, -0.25, 4.0];
    let cr = [10.0, -20.0, 30.0, -40.0];
    let ci = [1.0, 2.0, 3.0, 4.0];
    let planes: [&[f64]; 6] = [&ar, &ai, &br, &bi, &cr, &ci];
    // the first element by hand, so that the formula above has a check of its own:
    // (1+2i)(1+0.5i) + (-2+i)(-1+2i) + (3-0.5i)(3-0.25i) + (10+i) = (0+2.5i) + (0-5i) + (8.875-2.25i) + (10+i)
    for elem in [F16, Bf16] {
        for acc in [F32, elem] {
            let want = expected(acc, shape, planes);
            assert_eq!(
                (want[0][0], want[1][0]),
                (18.875, -3.75),
                "{elem:?} {acc:?}"
            );
            let got = run(elem, acc, shape, planes, false);
            assert_eq!(got, want, "{elem:?} into {acc:?}");
            let mutant = run(elem, acc, shape, planes, true);
            assert_ne!(mutant[0], want[0], "mutant: A_IM not negated");
            assert_eq!(mutant[1], want[1], "the mutant leaves the imaginary part");
        }
    }
}

#[test]
fn each_part_is_rounded_twice_not_once() {
    // f16 at 2048 has a spacing of 2: each of the two products of a part is a tie that rounds back to 2048. Summed
    // once, each part would be 2050.
    let (one, minus, big, none): (&[f64], &[f64], &[f64], &[f64]) =
        (&[1.0], &[-1.0], &[2048.0], &[0.0]);
    // real: 2048 + 1*1 - (-1)*1
    let got = run(
        F16,
        F16,
        [1, 1, 1],
        [one, minus, one, one, big, none],
        false,
    );
    assert_eq!(got[0], [2048.0]);
    // imaginary: 2048 + 1*1 + 1*1
    let got = run(F16, F16, [1, 1, 1], [one, one, one, one, none, big], false);
    assert_eq!(got[1], [2048.0]);
    assert_eq!(
        round(F16, 2048.0 + 1.0 + 1.0),
        2050.0,
        "the one-rounding value"
    );
}

/// Every sign and exponent of `elem` with the zero, each single-bit and the all-ones mantissa: zeros, subnormals,
/// normals, the infinities and NaNs. 64 to a row.
fn patterns(elem: ElementKind) -> Vec<u16> {
    let mantissa: u32 = if elem == F16 { 10 } else { 7 };
    let mantissas: Vec<u16> = [0, (1 << mantissa) - 1]
        .into_iter()
        .chain((0..mantissa).map(|b| 1 << b))
        .collect();
    (0..1u32 << (16 - mantissa))
        .flat_map(|top| {
            mantissas
                .iter()
                .map(move |m| ((top << mantissa) as u16) | m)
        })
        .collect()
}

/// `input` through the negation in one tile: the bits of `NEG`.
fn negated(elem: ElementKind, zero: u16, input: &[u16]) -> Vec<u16> {
    let len = input.len();
    let rows = (len / 64) as u32;
    let mut body = vec![load(A_IM, 64)];
    body.extend(negate_a_im(elem, zero));
    body.push(store(NEG, NEG, 64));
    let kernel = kernel("negate", elem, F32, [rows, 64, 1], body);
    assert_eq!(check_kernel(&kernel), Ok(()));
    let bytes: Vec<u8> = input.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut args: Vec<KernelArg> = (0..7)
        .map(|i| match i {
            1 => buffer(elem, bytes.clone(), len),
            4 | 5 => buffer(F32, vec![0; 4 * rows as usize], rows as usize),
            2 | 3 => buffer(elem, vec![0; 128], 64),
            _ => buffer(elem, vec![0; 2 * len], len),
        })
        .collect();
    run_launch(&kernel, &mut args).unwrap();
    let KernelArg::Buffer(neg) = &args[NEG as usize] else {
        unreachable!("the scratch plane is a buffer")
    };
    neg.bytes
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect()
}

#[test]
fn the_negation_flips_the_sign_bit_of_every_value_that_is_not_a_nan() {
    for elem in [F16, Bf16] {
        let exponent: u16 = if elem == F16 { 0x7c00 } else { 0x7f80 };
        let is_nan = |bits: u16| bits & 0x7fff > exponent;
        let input = patterns(elem);
        let got = negated(elem, NEG_ZERO, &input);
        assert_eq!(got.len(), input.len());
        for (&bits, &neg) in input.iter().zip(&got) {
            if is_nan(bits) {
                // a NaN stays a NaN; its sign and payload are not stated
                assert!(is_nan(neg), "{elem:?} {bits:#06x} gave {neg:#06x}");
            } else {
                assert_eq!(neg, bits ^ 0x8000, "{elem:?} {bits:#06x}");
            }
        }
        // mutant: a `+0.0` fill loses the sign of the negated `+0`
        assert_eq!(negated(elem, 0, &input)[0], 0x0000, "{elem:?}");
    }
}
