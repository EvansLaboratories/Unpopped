// SPDX-License-Identifier: MIT OR Apache-2.0
//! **U19: the PTX 1-bit `mma.sync.aligned` templates lift to `Stmt::Mma` with the shipped `B1` atoms.** `.b32` register `r`
//! holds fragment elements `32r..32r+31`, low to high (PTX ISA 9.5 s9.7.16.5.13). The value check runs the lifted kernel on
//! the oracle against the same atom's fragments counted by a triple loop over the logical matrices.
//!
//! Patent column: outside as read for the b1 mma atom; the packed/vector popc statement stays held; findings not advice.

use unpopped::exec::LaunchShape;
use unpopped::kernel::{KernelFn, Stmt};
use unpopped::mma::{BitOp, MmaAtom};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

/// The Baracuda `sm89` wrapper shape: `int32_t&` accumulators of an inlined helper, bound to array elements.
fn source(template: &str) -> String {
    format!(
        "void mma(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, \
                  int32_t &d0, int32_t &d1, int32_t &d2, int32_t &d3) {{ \
           asm volatile(\"{template}\" : \"+r\"(d0), \"+r\"(d1), \"+r\"(d2), \"+r\"(d3) \
             : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1)); }}\n\
         void k(const uint32_t* a, const uint32_t* b, int32_t* d) {{ \
           int lane = threadIdx.x; int32_t acc[2][4]; \
           for (int r = 0; r < 4; ++r) acc[1][r] = lane * 10 + r; \
           mma(a[lane*4], a[lane*4+1], a[lane*4+2], a[lane*4+3], b[lane*2], b[lane*2+1], \
               acc[1][0], acc[1][1], acc[1][2], acc[1][3]); \
           for (int r = 0; r < 4; ++r) d[lane*4+r] = acc[1][r]; }}"
    )
}

const XOR: &str = "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n";

fn lift(src: &str) -> Result<KernelFn, KernelLiftError> {
    lift_kernel_launched(
        &C,
        src,
        "k",
        LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32),
    )
}

fn words(n: u32, seed: u32) -> Vec<u32> {
    (0..n)
        .map(|i| (i + seed).wrapping_mul(2_654_435_761).rotate_left(i % 31))
        .collect()
}

fn buffer(w: &[u32], ty: unpopped_vocab::ElementKind) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::new(
        ty,
        vec![w.len() as i64],
        vec![1],
        w.iter().flat_map(|x| x.to_le_bytes()).collect(),
    ))
}

/// What the instruction computes: every fragment bit placed through the atom's layout, then counted by a triple loop.
fn expected(op: BitOp, a: &[u32], b: &[u32]) -> Vec<i32> {
    // PTX ISA 9.5 Figures 103-106, as in `unpopped`'s `mma_atoms_b1.rs`
    let (mut ma, mut mb) = (vec![0u32; 16 * 256], vec![0u32; 256 * 8]);
    for lane in 0..32u32 {
        let (gid, tig) = (lane >> 2, lane % 4);
        for i in 0..128u32 {
            let (row, col) = (gid + 8 * ((i / 32) % 2), tig * 32 + i % 32 + 128 * (i / 64));
            ma[(row * 256 + col) as usize] = a[(lane * 4 + i / 32) as usize] >> (i % 32) & 1;
        }
        for i in 0..64u32 {
            let row = tig * 32 + i % 32 + 128 * (i / 32);
            mb[(row * 8 + gid) as usize] = b[(lane * 2 + i / 32) as usize] >> (i % 32) & 1;
        }
    }
    let mut out = Vec::new();
    for lane in 0..32u32 {
        let (gid, tig) = (lane >> 2, lane % 4);
        for i in 0..4u32 {
            let (row, col) = (gid + 8 * (i / 2), tig * 2 + i % 2);
            let count: u32 = (0..256u32)
                .map(|k| {
                    let (x, y) = (ma[(row * 256 + k) as usize], mb[(k * 8 + col) as usize]);
                    match op {
                        BitOp::And => x & y,
                        _ => x ^ y,
                    }
                })
                .sum();
            out.push((lane * 10 + i + count) as i32);
        }
    }
    out
}

#[test]
fn the_b1_template_lifts_to_the_shipped_atom_and_computes() {
    let (a, b) = (words(128, 1), words(64, 7));
    let mut seen = Vec::new();
    for op in [BitOp::Xor, BitOp::And] {
        let template = match op {
            BitOp::And => XOR.replace(".xor.", ".and."),
            _ => XOR.to_string(),
        };
        let k = lift(&source(&template)).unwrap_or_else(|e| panic!("{e}"));
        let atom = MmaAtom::nvidia_m16n8k256_b1_s32(op);
        assert!(
            k.body
                .0
                .iter()
                .any(|s| matches!(s, Stmt::Mma { atom: x, .. } if *x == atom)),
            "no mma statement: {:?}",
            k.body
        );
        let mut args = vec![
            buffer(&a, unpopped_vocab::ElementKind::U32),
            buffer(&b, unpopped_vocab::ElementKind::U32),
            buffer(&[0; 128], unpopped_vocab::ElementKind::I32),
        ];
        run_launch(&k, &mut args).expect("runs");
        let KernelArg::Buffer(d) = &args[2] else {
            unreachable!("d is a buffer")
        };
        let got: Vec<i32> = d
            .raw_bytes()
            .chunks(4)
            .map(|w| i32::from_le_bytes(w.try_into().unwrap()))
            .collect();
        assert_eq!(got, expected(op, &a, &b), "{op:?}");
        seen.push(got);
    }
    assert_ne!(seen[0], seen[1]);
}

#[test]
fn other_shapes_of_the_template_decline() {
    // control: the exact template lifts (above); each of these differs from it in one respect
    for template in [
        XOR.replace(".aligned", ""),
        XOR.replace("m16n8k256", "m16n8k512"),
        XOR.replace(".xor.", ".or."),
        XOR.replace("{%8, %9}", "{%8}"),
        // a result written to a register that is an input
        XOR.replacen("{%0, %1, %2, %3}", "{%4, %5, %6, %7}", 1),
        XOR.replace("{%4, %5, %6, %7}", "{%4, %5, %6, %10}"),
    ] {
        let got = lift(&source(&template));
        assert!(
            matches!(got, Err(KernelLiftError::NotYetLifted { .. })),
            "{template}: {got:?}"
        );
    }
}

#[test]
fn a_template_split_over_adjacent_literals_is_read_whole() {
    // as Baracuda's wrapper writes it: the mnemonic in one literal, the operands in the next
    let split = XOR.replacen(
        ".popc ",
        ".popc \"
               \"",
        1,
    );
    assert_ne!(split, XOR);
    lift(&source(&split)).unwrap_or_else(|e| panic!("{e}"));
}
