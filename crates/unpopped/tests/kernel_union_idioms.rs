// SPDX-License-Identifier: MIT OR Apache-2.0
//! Union rows that are compositions of existing nodes, each run on the oracle against a reference written here:
//! packing two `F16` lanes into a `U32` (Slang 33), count-trailing-zeros and bitfield extract/insert (Slang 38), a block
//! view advanced as `Place` arithmetic (Triton 10), and uniform and normal floats from random words (Triton 39).

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr, UnaryOp};
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, Unroll, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, F16, F32, U32};

type E = ScalarExpr;

fn b(e: E) -> Box<E> {
    Box::new(e)
}
fn u(v: u32) -> E {
    E::ConstInt(i128::from(v), U32)
}
fn l(i: u32) -> E {
    E::Local(i)
}
fn tid() -> E {
    E::Exec(ExecId::ThreadIdx(0))
}
fn bin(op: BinaryOp, x: E, y: E) -> E {
    E::Binary(op, b(x), b(y))
}
fn un(op: UnaryOp, x: E) -> E {
    E::Unary(op, b(x))
}
fn add(x: E, y: E) -> E {
    E::Add(b(x), b(y))
}
fn mul(x: E, y: E) -> E {
    E::Mul(b(x), b(y))
}
fn cast(x: E, to: ElementKind) -> E {
    E::Cast(
        b(x),
        CastSpec {
            to,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    )
}
fn at(buffer: u32, i: E) -> Place {
    Place::Logical {
        buffer,
        coords: vec![i],
    }
}

/// `threads` threads, `in` of `input` elements and `out` of `output`, locals of the given types.
fn kernel(
    threads: u32,
    (input, output): (ElementKind, ElementKind),
    locals: &[ElementKind],
    body: Vec<Stmt>,
) -> KernelFn {
    let params = vec![
        Param::buffer("in", input, BufferRole::Read, Some(1)),
        Param::buffer("out", output, BufferRole::Write, Some(1)),
    ];
    let locals = locals.iter().map(|t| LocalDecl::scalar(*t)).collect();
    KernelFn::new("idiom", F32, params, locals, Block(body))
        .with_launch(LaunchShape::new([threads, 1, 1], [1, 1, 1]))
}

fn words(dtype: ElementKind, v: &[u32]) -> KernelArg {
    let bytes = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    KernelArg::Buffer(TypedBuffer::new(
        dtype,
        vec![v.len() as i64],
        vec![1],
        bytes,
    ))
}

/// Run on the 4-byte words `input` and return `n` 4-byte words of output.
fn run(k: &KernelFn, input: &[u32], n: usize) -> Vec<u32> {
    assert_eq!(check_kernel(k), Ok(()));
    let types: Vec<ElementKind> = k
        .params
        .iter()
        .map(|p| match p.kind {
            unpopped::kernel::ParamKind::Buffer { elem, .. } => elem,
            _ => unreachable!("buffers only"),
        })
        .collect();
    let mut args = vec![words(types[0], input), words(types[1], &vec![0; n])];
    run_launch(k, &mut args).expect("the oracle runs it");
    let KernelArg::Buffer(out) = &args[1] else {
        unreachable!("a buffer")
    };
    out.bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn load(local: u32, i: E) -> Stmt {
    Stmt::Load {
        local,
        place: at(0, i),
    }
}
fn store(i: E, value: E) -> Stmt {
    Stmt::Store {
        place: at(1, i),
        value,
    }
}

#[test]
fn two_f16_lanes_pack_into_a_u32_low_lane_first() {
    // in = [a0, b0, a1, b1, ..] as f32; every value is exact in binary16
    let values = [1.0f32, -2.0, 0.5, 65504.0, -0.0, 0.25];
    let halves = [0x3C00u32, 0xC000, 0x3800, 0x7BFF, 0x8000, 0x3400];
    let pack = E::Pack(vec![cast(l(0), F16), cast(l(1), F16)]);
    let k = kernel(
        3,
        (F32, U32),
        &[F32, F32],
        vec![
            load(0, mul(tid(), u(2))),
            load(1, add(mul(tid(), u(2)), u(1))),
            store(tid(), E::Bitcast(b(pack), U32)),
        ],
    );
    let got = run(&k, &values.map(f32::to_bits), 3);
    let want: Vec<u32> = halves.chunks(2).map(|h| h[0] | (h[1] << 16)).collect();
    assert_eq!(got, want);
}

const WORDS: [u32; 8] = [0, 1, 8, 0x8000_0000, 0xFFFF_FFFF, 0x00F0_0F00, 12345, 6];

/// `out[tid] = f(in[tid])` over `WORDS`.
fn map_words(f: E) -> Vec<u32> {
    let body = vec![load(0, tid()), store(tid(), f)];
    run(&kernel(8, (U32, U32), &[U32], body), &WORDS, 8)
}

#[test]
fn count_trailing_zeros_is_a_popcount_of_the_bits_below_the_lowest_one() {
    let below = bin(
        BinaryOp::BitAnd,
        E::Sub(b(l(0)), b(u(1))),
        bin(BinaryOp::BitXor, l(0), u(u32::MAX)),
    );
    let got = map_words(un(UnaryOp::Popc, below));
    let want = WORDS.map(|w| (0..32).take_while(|i| (w >> i) & 1 == 0).count() as u32);
    assert_eq!(got, want);
}

#[test]
fn a_bitfield_is_extracted_and_inserted_with_shifts_and_masks() {
    let (off, len) = (8u32, 12u32);
    let mask = (1u32 << len) - 1;
    let extract = bin(BinaryOp::BitAnd, bin(BinaryOp::Shr, l(0), u(off)), u(mask));
    let bit = |w: u32, i: u32| (w >> i) & 1;
    let want = WORDS.map(|w| (0..len).map(|i| bit(w, off + i) << i).sum::<u32>());
    assert_eq!(map_words(extract), want);

    let field = 0xABCu32;
    let kept = bin(BinaryOp::BitAnd, l(0), u(!(mask << off)));
    let insert = bin(BinaryOp::BitOr, kept, bin(BinaryOp::Shl, u(field), u(off)));
    let want = WORDS.map(|w| {
        (0..32)
            .map(|i| {
                let inside = i >= off && i < off + len;
                (if inside {
                    bit(field, i - off)
                } else {
                    bit(w, i)
                }) << i
            })
            .sum::<u32>()
    });
    assert_eq!(map_words(insert), want);
}

/// A 4x4 block of an 8x8 matrix with strides `(s0, s1)`, loaded twice: at offset `(2, 0)` and, advanced by `(0, 4)`, at
/// `(2, 4)`. Local 0 is the step, 1 the column offset, 2 the value.
fn block_view((s0, s1): (u32, u32)) -> KernelFn {
    let row = bin(BinaryOp::Shr, tid(), u(2));
    let col = bin(BinaryOp::BitAnd, tid(), u(3));
    let index = add(mul(add(u(2), row), u(s0)), mul(add(l(1), col), u(s1)));
    let step = Block(vec![
        load(2, index),
        store(add(mul(l(0), u(16)), tid()), l(2)),
        Stmt::Assign {
            local: 1,
            value: add(l(1), u(4)),
        },
    ]);
    let body = vec![
        Stmt::Let {
            local: 1,
            init: u(0),
        },
        Stmt::For {
            local: 0,
            start: u(0),
            end: u(2),
            step: u(1),
            unroll: Unroll::None,
            body: step,
        },
    ];
    kernel(16, (U32, U32), &[U32, U32, U32], body)
}

#[test]
fn a_block_view_advances_through_a_matrix_in_either_order() {
    let input: Vec<u32> = (0..64).map(|i| i * 7 + 3).collect();
    for strides in [(8, 1), (1, 8)] {
        let want: Vec<u32> = (0..32)
            .map(|n| {
                let (step, t) = (n / 16, n % 16);
                let (r, c) = (2 + t / 4, step * 4 + t % 4);
                input[(r * strides.0 + c * strides.1) as usize]
            })
            .collect();
        assert_eq!(run(&block_view(strides), &input, 32), want, "{strides:?}");
    }
}

/// The uniform `[0, 1)` float of a random word: its top 24 bits times `2^-24`, exact in `f32`.
fn uniform(word: E) -> E {
    mul(
        cast(bin(BinaryOp::Shr, word, u(8)), F32),
        E::Const(1.0 / 16_777_216.0),
    )
}

const RANDOM: [u32; 8] = [
    0,
    0xFFFF_FFFF,
    0x6627_E8D5,
    0xE169_C58D,
    0xBC57_AC4C,
    0x9B00_DBD8,
    0x8000_0000,
    0x0000_0100,
];

#[test]
fn a_random_word_becomes_a_uniform_float_below_one() {
    let body = vec![load(0, tid()), store(tid(), uniform(l(0)))];
    let got = run(&kernel(8, (U32, F32), &[U32], body), &RANDOM, 8);
    let want = RANDOM.map(|w| (f64::from(w >> 8) / f64::from(1u32 << 24)) as f32);
    assert_eq!(got, want.map(f32::to_bits));
    assert!(want.iter().all(|x| (0.0..1.0).contains(x)));
}

#[test]
fn two_random_words_become_a_normal_float_by_box_muller() {
    // sqrt(-2 ln(1 - u1)) * cos(2 pi u2); `1 - u1` is never zero
    let one_minus = E::Sub(b(E::Const(1.0)), b(uniform(l(0))));
    let radius = un(
        UnaryOp::Sqrt,
        mul(E::Const(-2.0), un(UnaryOp::Log, one_minus)),
    );
    let angle = mul(E::Const(std::f64::consts::TAU), uniform(l(1)));
    let body = vec![
        load(0, mul(tid(), u(2))),
        load(1, add(mul(tid(), u(2)), u(1))),
        store(tid(), mul(radius, un(UnaryOp::Cos, angle))),
    ];
    let got = run(&kernel(4, (U32, F32), &[U32, U32], body), &RANDOM, 4);
    for (pair, bits) in RANDOM.chunks(2).zip(got) {
        let unit = |w: u32| f64::from(w >> 8) / f64::from(1u32 << 24);
        let want = (-2.0 * (1.0 - unit(pair[0])).ln()).sqrt()
            * (std::f64::consts::TAU * unit(pair[1])).cos();
        let got = f64::from(f32::from_bits(bits));
        assert!(
            (got - want).abs() <= 1e-5,
            "{pair:x?}: {got} against {want}"
        );
    }
}
