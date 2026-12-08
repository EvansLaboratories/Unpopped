// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Int4 to `Fp8E4M3FN` through a lookup table, with a reordering pack.** Each input word holds eight signed int4 codes,
//! code 0 lowest. Each is replaced by the E4M3FN byte of its value, and the bytes are packed so that output word `2w`
//! holds the even codes of input word `w` and word `2w + 1` the odd ones.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{I32, U32};

const WORDS: usize = 3;

/// The E4M3FN byte of each int4 code: codes 0..=7 are the values 0..=7, codes 8..=15 are -8..=-1.
const TABLE: [u32; 16] = [
    0x00, 0x38, 0x40, 0x44, 0x48, 0x4A, 0x4C, 0x4E, 0xD0, 0xCE, 0xCC, 0xCA, 0xC8, 0xC4, 0xC0, 0xB8,
];

fn cu(v: u32) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn bin(op: BinaryOp, a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Binary(op, Box::new(a), Box::new(b))
}

fn at(buffer: u32, index: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![index],
    }
}

fn to_i32(e: ScalarExpr) -> ScalarExpr {
    let spec = CastSpec {
        to: I32,
        round: RoundMode::NearestEven,
        sat: Saturation::Wrap,
    };
    ScalarExpr::Cast(Box::new(e), spec)
}

/// Build and store output word `2w + h`.
fn half_word(h: u32, code: fn(u32, u32) -> u32) -> Vec<Stmt> {
    let w = || to_i32(ScalarExpr::Exec(ExecId::ThreadIdx(0)));
    let mut body = Vec::new();
    let out = 2 + h;
    body.push(Stmt::Let {
        local: out,
        init: cu(0),
    });
    for j in 0..4 {
        let entry = 4 + 4 * h + j;
        let shifted = bin(BinaryOp::Shr, ScalarExpr::Local(0), cu(4 * code(h, j)));
        let index = to_i32(bin(BinaryOp::BitAnd, shifted, cu(15)));
        body.push(Stmt::Load {
            local: entry,
            place: at(1, index),
        });
        body.push(Stmt::Assign {
            local: out,
            value: bin(
                BinaryOp::BitOr,
                ScalarExpr::Local(out),
                bin(BinaryOp::Shl, ScalarExpr::Local(entry), cu(8 * j)),
            ),
        });
    }
    let index = ScalarExpr::Add(
        Box::new(ScalarExpr::Mul(
            Box::new(w()),
            Box::new(ScalarExpr::ConstInt(2, I32)),
        )),
        Box::new(ScalarExpr::ConstInt(i128::from(h), I32)),
    );
    body.push(Stmt::Store {
        place: at(2, index),
        value: ScalarExpr::Local(out),
    });
    body
}

/// One thread per input word. `code(h, j)` is the input code that lands in byte `j` of output word `2w + h`.
/// Locals: 0 the input word, 2 and 3 the two output words, 4..12 the table entries.
fn reencode(code: fn(u32, u32) -> u32) -> KernelFn {
    let w = || to_i32(ScalarExpr::Exec(ExecId::ThreadIdx(0)));
    let mut body = vec![Stmt::Load {
        local: 0,
        place: at(0, w()),
    }];
    body.extend((0..2).flat_map(|h| half_word(h, code)));
    KernelFn::new(
        "int4_to_fp8",
        U32,
        vec![
            Param::buffer("codes", U32, BufferRole::Read, Some(1)),
            Param::buffer("table", U32, BufferRole::Read, Some(1)),
            Param::buffer("bytes", U32, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(U32); 12],
        Block(body),
    )
    .with_launch(LaunchShape::new([WORDS as u32, 1, 1], [1, 1, 1]))
}

fn input() -> [u32; WORDS] {
    [0x7654_3210, 0xFEDC_BA98, 0x1F80_2E71]
}

fn run(k: &KernelFn) -> Vec<i128> {
    check_kernel(k).expect("checks");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_u32(&[WORDS as i64], &input())),
        KernelArg::Buffer(TypedBuffer::from_u32(&[16], &TABLE)),
        KernelArg::Buffer(TypedBuffer::from_u32(&[2 * WORDS as i64], &[0; 2 * WORDS])),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(out) = &args[2] else {
        unreachable!()
    };
    out.to_i128_vec()
}

#[test]
fn even_and_odd_codes_are_gathered_into_their_own_words() {
    let got = run(&reencode(|h, j| 2 * j + h));
    // word 0 holds codes 0..=7 in order: evens 0,2,4,6 then odds 1,3,5,7, byte 0 lowest
    assert_eq!(got[..2], [0x4C48_4000, 0x4E4A_4438]);
    let want: Vec<i128> = input()
        .iter()
        .flat_map(|&word| {
            [0, 1].map(|h| {
                (0..4).fold(0u32, |acc, j| {
                    acc | TABLE[(word >> (4 * (2 * j + h)) & 15) as usize] << (8 * j)
                })
            })
        })
        .map(i128::from)
        .collect();
    assert_eq!(got, want);
}

#[test]
fn packing_the_codes_in_order_gives_other_words() {
    let got = run(&reencode(|h, j| 4 * h + j));
    assert_eq!(got[..2], [0x4440_3800, 0x4E4C_4A48]);
}
