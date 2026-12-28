// SPDX-License-Identifier: MIT OR Apache-2.0
//! `UnaryOp::Popc` on a packed value: the per-field vector popcount (ROADMAP U75). Each lane of the packed value is counted
//! at the lane's own width and the result is a packed value of the same lane type. The expected values come from an
//! independent per-bit loop, never `count_ones`.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{ScalarExpr, UnaryOp};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

fn at_tid(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::Exec(ExecId::ThreadIdx(0))],
    }
}

/// `out[tid] = bitcast<u32>(popc(bitcast<elem x lanes>(in[tid])))`.
fn kernel(elem: ElementKind, lanes: u8, n: u32) -> KernelFn {
    let word = ElementKind::U32;
    let packed = ScalarExpr::BitcastPacked(Box::new(ScalarExpr::Local(0)), elem, lanes);
    let counted = ScalarExpr::Unary(UnaryOp::Popc, Box::new(packed));
    let mut k = KernelFn::new(
        "popc_lanes",
        ElementKind::I32,
        vec![
            Param::buffer("in", word, BufferRole::Read, Some(1)),
            Param::buffer("out", word, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(word)],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: at_tid(0),
            },
            Stmt::Store {
                place: at_tid(1),
                value: ScalarExpr::Bitcast(Box::new(counted), word),
            },
        ]),
    );
    k.launch = Some(LaunchShape::new([n, 1, 1], [1, 1, 1]));
    k
}

/// Per-field count of `word`, `field` bits per lane, written back in the same lanes (no std bit intrinsics).
fn reference(word: u32, field: u32) -> u32 {
    let mut out = 0u32;
    for lane in 0..(32 / field) {
        let mut c = 0u32;
        for b in 0..field {
            if (word >> (lane * field + b)) & 1 == 1 {
                c += 1;
            }
        }
        out |= c << (lane * field);
    }
    out
}

fn run(elem: ElementKind, lanes: u8, words: &[u32]) -> Vec<u32> {
    let k = kernel(elem, lanes, words.len() as u32);
    assert_eq!(check_kernel(&k), Ok(()), "{elem:?}x{lanes} is well formed");
    let n = words.len() as i64;
    let data: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::new(ElementKind::U32, vec![n], vec![1], data)),
        KernelArg::Buffer(TypedBuffer::new(
            ElementKind::U32,
            vec![n],
            vec![1],
            vec![0u8; 4 * words.len()],
        )),
    ];
    run_launch(&k, &mut args).unwrap_or_else(|e| panic!("{elem:?}x{lanes}: {e:?}"));
    let KernelArg::Buffer(out) = &args[1] else {
        unreachable!()
    };
    out.bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

const WORDS: [u32; 7] = [
    0,
    1,
    u32::MAX,
    0x8000_0000,
    0x0F0F_0F0F,
    0x6996_9669,
    0x0123_89AB,
];

#[test]
fn per_field_popcount_matches_the_per_bit_reference() {
    for (elem, lanes, field) in [
        (ElementKind::U8, 4, 8),
        (ElementKind::I8, 4, 8),
        (ElementKind::U16, 2, 16),
        (ElementKind::I16, 2, 16),
    ] {
        let got = run(elem, lanes, &WORDS);
        let want: Vec<u32> = WORDS.iter().map(|w| reference(*w, field)).collect();
        assert_eq!(got, want, "{elem:?}x{lanes}");
    }
}

#[test]
fn per_field_popcount_counts_each_field_not_the_word() {
    // 0xFF00_FF01: bytes 01, FF, 00, FF -> counts 1, 8, 0, 8; the word's own popcount would be 17
    assert_eq!(run(ElementKind::U8, 4, &[0xFF00_FF01]), vec![0x0800_0801]);
}
