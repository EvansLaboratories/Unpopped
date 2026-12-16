// SPDX-License-Identifier: MIT OR Apache-2.0
//! **1-bit `TileMma`** (ROADMAP U75; lowered to the `.b1` atom or a scalar-word `popc`): `B1` operand tiles carrying `and` or
//! `xor`, the set bits of the combined row and column counted a 32-bit word at a time into an `S32` sum with `C` (PTX ISA 9.5
//! section 9.7.16.4.5, `wmma.mma.{and,xor}.popc` `m8n8k128`).

use unpopped::exec::{AllocDecl, LaunchShape};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, Param, Place, Stmt, check_kernel};
use unpopped::mma::BitOp;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{B1, I32, U32};

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![u(0)],
    }
}

fn mma(n: u32, k: u32, allocs: [AllocDecl; 4]) -> KernelFn {
    let load = |d: u32, per_row: u32| Stmt::TileLoad {
        d,
        src: at(d),
        elements_per_row: u(per_row.into()),
        origin: [u(0), u(0)],
        transpose: false,
    };
    let body = vec![
        load(0, k),
        load(1, n),
        load(2, n),
        Stmt::TileMma {
            d: 3,
            a: 0,
            b: 1,
            c: 2,
        },
        Stmt::TileStore {
            a: 3,
            dst: at(3),
            elements_per_row: u(n.into()),
            origin: [u(0), u(0)],
            transpose: false,
        },
    ];
    let params = ["a", "b", "c", "d"]
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let role = if i == 3 {
                BufferRole::Write
            } else {
                BufferRole::Read
            };
            Param::buffer(*name, allocs[i].elem, role, Some(1))
        })
        .collect();
    KernelFn::new("tile_b1", I32, params, vec![], Block(body))
        .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
        .with_allocs(allocs.to_vec())
}

fn tiles(m: u32, n: u32, k: u32, a: BitOp, b: BitOp) -> [AllocDecl; 4] {
    [
        AllocDecl::b1_tile("a", m, k, a),
        AllocDecl::b1_tile("b", k, n, b),
        AllocDecl::tile("c", I32, m, n),
        AllocDecl::tile("d", I32, m, n),
    ]
}

fn bits(xs: &[u8]) -> TypedBuffer {
    let bytes: Vec<u8> = xs
        .chunks(8)
        .map(|c| c.iter().enumerate().fold(0, |b, (i, &x)| b | (x << i)))
        .collect();
    TypedBuffer::from_packed_bytes(B1, &[xs.len() as i64], &bytes)
}

fn ints(xs: &[i32]) -> TypedBuffer {
    TypedBuffer::new(
        I32,
        vec![xs.len() as i64],
        vec![1],
        xs.iter().flat_map(|x| x.to_le_bytes()).collect(),
    )
}

#[test]
fn the_m8n8k128_form_counts_the_combined_bits_and_adds_c() {
    let values = |seed: u32, len: u32| -> Vec<u8> {
        (0..len)
            .map(|i| ((seed.wrapping_mul(2_654_435_761).wrapping_add(i * 40_503)) >> 9) as u8 & 1)
            .collect()
    };
    let (a, b) = (values(1, 8 * 128), values(2, 128 * 8));
    let c: Vec<i32> = (0..64).map(|i| i * 1000 - 7).collect();
    let mut seen = Vec::new();
    for op in [BitOp::And, BitOp::Xor] {
        let kernel = mma(8, 128, tiles(8, 8, 128, op, op));
        assert_eq!(check_kernel(&kernel), Ok(()));
        let mut args = vec![
            KernelArg::Buffer(bits(&a)),
            KernelArg::Buffer(bits(&b)),
            KernelArg::Buffer(ints(&c)),
            KernelArg::Buffer(ints(&[0; 64])),
        ];
        run_launch(&kernel, &mut args).unwrap();
        let KernelArg::Buffer(out) = &args[3] else {
            unreachable!("d is a buffer")
        };
        let got: Vec<i32> = out
            .bytes
            .chunks(4)
            .map(|w| i32::from_le_bytes(w.try_into().unwrap()))
            .collect();
        let mut want = c.clone();
        for r in 0..8 {
            for col in 0..8 {
                for i in 0..128 {
                    let (x, y) = (a[r * 128 + i], b[i * 8 + col]);
                    want[r * 8 + col] += i32::from(match op {
                        BitOp::And => x & y,
                        _ => x ^ y,
                    });
                }
            }
        }
        assert_eq!(got, want, "{op:?}");
        seen.push(got);
    }
    assert_ne!(seen[0], seen[1], "the two operations differ on this data");
}

#[test]
fn the_forms_ptx_does_not_name_are_refused() {
    let (and, xor) = (BitOp::And, BitOp::Xor);
    let why = |k: &KernelFn| format!("{:?}", check_kernel(k).expect_err("refused"));
    // control: one operation on both operands is admitted
    assert_eq!(check_kernel(&mma(2, 2, tiles(2, 2, 2, and, and))), Ok(()));
    let got = why(&mma(2, 2, tiles(2, 2, 2, and, xor)));
    assert!(got.contains("different bit operations"), "{got}");
    let mut plain = tiles(2, 2, 2, and, and);
    plain[0] = AllocDecl::tile("a", B1, 2, 2);
    let got = why(&mma(2, 2, plain));
    assert!(got.contains("bit operation"), "{got}");
    let mut wrong = tiles(2, 2, 2, and, and);
    wrong[0].elem = I32;
    let got = why(&mma(2, 2, wrong));
    assert!(got.contains("bit operation"), "{got}");
    let mut stored = mma(2, 2, tiles(2, 2, 2, and, and));
    stored.params[3] = Param::buffer("d", B1, BufferRole::Write, Some(1));
    stored.body.0[4] = Stmt::TileStore {
        a: 0,
        dst: at(3),
        elements_per_row: u(2),
        origin: [u(0), u(0)],
        transpose: false,
    };
    let got = why(&stored);
    assert!(got.contains("sub-byte tile"), "{got}");
}

/// The accumulator is 32 bits: a `C` near the top of `i32` plus the bit count wraps, as the hardware's does.
#[test]
fn the_sum_wraps_to_thirty_two_bits() {
    let ones = vec![1u8; 8 * 128];
    let c = vec![i32::MAX - 5; 64];
    let kernel = mma(8, 128, tiles(8, 8, 128, BitOp::And, BitOp::And));
    let mut args = vec![
        KernelArg::Buffer(bits(&ones)),
        KernelArg::Buffer(bits(&ones)),
        KernelArg::Buffer(ints(&c)),
        KernelArg::Buffer(ints(&[0; 64])),
    ];
    run_launch(&kernel, &mut args).unwrap();
    let KernelArg::Buffer(out) = &args[3] else {
        unreachable!("d is a buffer")
    };
    let got: Vec<i32> = out
        .bytes
        .chunks(4)
        .map(|w| i32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    // every bit is set, so each cell adds 128 to `i32::MAX - 5` and wraps
    assert_eq!(got, vec![(i32::MAX - 5).wrapping_add(128); 64]);
    assert!(got[0] < 0, "the sum really wrapped");
}
