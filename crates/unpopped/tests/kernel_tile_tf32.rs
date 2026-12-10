// SPDX-License-Identifier: MIT OR Apache-2.0
//! **TF32 tiles** (ROADMAP U73, `docs/design-tf32-tile.md`): an `F32` tile flagged TF32 has its elements rounded to 10
//! mantissa bits (ties away from zero, the atom path's rule) before a `TileMma`'s products; the `wmma` `m16n16k8`
//! `f32.tf32.tf32.f32` form (PTX ISA 9.5 section 9.7.16.4).

use unpopped::exec::{AllocDecl, LaunchShape};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{F16, F32, F64, U32};

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![u(0)],
    }
}

/// `D = A.B + C` over `m x k`, `k x n`, `m x n` tiles with the allocations given, loaded from row-major `F32` buffers.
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
    KernelFn::new("tile_tf32", F32, params, vec![], Block(body))
        .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
        .with_allocs(allocs.to_vec())
}

fn tiles(m: u32, n: u32, k: u32, tf32: [bool; 4]) -> [AllocDecl; 4] {
    let shapes = [("a", m, k), ("b", k, n), ("c", m, n), ("d", m, n)];
    std::array::from_fn(|i| {
        let (name, rows, cols) = shapes[i];
        if tf32[i] {
            AllocDecl::tf32_tile(name, rows, cols)
        } else {
            AllocDecl::tile(name, F32, rows, cols)
        }
    })
}

const OPERANDS: [bool; 4] = [true, true, false, false];

fn buf(xs: &[f32]) -> TypedBuffer {
    TypedBuffer::new(
        F32,
        vec![xs.len() as i64],
        vec![1],
        xs.iter().flat_map(|x| x.to_le_bytes()).collect(),
    )
}

fn run(m: u32, n: u32, k: u32, tf32: [bool; 4], a: &[f32], b: &[f32], c: &[f32]) -> Vec<f32> {
    let kernel = mma(n, k, tiles(m, n, k, tf32));
    assert_eq!(check_kernel(&kernel), Ok(()));
    let mut args = vec![
        KernelArg::Buffer(buf(a)),
        KernelArg::Buffer(buf(b)),
        KernelArg::Buffer(buf(c)),
        KernelArg::Buffer(buf(&vec![0.0; c.len()])),
    ];
    run_launch(&kernel, &mut args).unwrap();
    let KernelArg::Buffer(out) = &args[3] else {
        unreachable!("d is a buffer")
    };
    out.bytes
        .chunks(4)
        .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

#[test]
fn the_operands_are_rounded_not_truncated_and_not_kept() {
    // 1 + 3/4096: kept at full precision it stays; truncated to 10 bits it is 1; rounded it is 1 + 1/1024.
    let x = 1.0 + 3.0 * 2f32.powi(-12);
    let rounded = 1.0 + 2f32.powi(-10);
    assert_eq!(run(1, 1, 1, OPERANDS, &[x], &[1.0], &[0.0]), [rounded]);
    assert_eq!(run(1, 1, 1, OPERANDS, &[1.0], &[x], &[0.0]), [rounded]);
    // control: the same values over plain F32 tiles keep every bit, and C is never rounded to tf32
    assert_eq!(run(1, 1, 1, [false; 4], &[x], &[1.0], &[0.0]), [x]);
    assert_eq!(run(1, 1, 1, OPERANDS, &[0.0], &[1.0], &[x]), [x]);
}

#[test]
fn the_m16n16k8_form_matches_a_hand_product() {
    let values = |seed: u32, len: u32| -> Vec<f32> {
        (0..len)
            .map(|i| ((seed * 31 + i * 7) % 11) as f32 - 5.0)
            .collect()
    };
    let (a, b, c) = (values(1, 128), values(2, 128), values(3, 256));
    let mut want = c.clone();
    for r in 0..16 {
        for col in 0..16 {
            for i in 0..8 {
                want[r * 16 + col] += a[r * 8 + i] * b[i * 16 + col];
            }
        }
    }
    assert_eq!(run(16, 16, 8, OPERANDS, &a, &b, &c), want);
}

fn why(k: &KernelFn) -> String {
    format!("{:?}", check_kernel(k).expect_err("refused"))
}

#[test]
fn the_flag_is_refused_where_there_is_no_tf32_form() {
    // control: both operands flagged is admitted.
    assert_eq!(check_kernel(&mma(2, 2, tiles(2, 2, 2, OPERANDS))), Ok(()));
    for (tf32, part) in [
        ([true, false, false, false], "one TF32 operand"),
        ([false, true, false, false], "one TF32 operand"),
        ([true, true, true, false], "TF32 tile as C or D"),
        ([true, true, false, true], "TF32 tile as C or D"),
        ([false, false, true, true], "TF32 tile as C or D"),
    ] {
        let got = why(&mma(2, 2, tiles(2, 2, 2, tf32)));
        assert!(got.contains(part), "{tf32:?}: {got}");
    }
    let mut wide = tiles(2, 2, 2, OPERANDS);
    for i in [2, 3] {
        wide[i].elem = F64;
    }
    let got = why(&mma(2, 2, wide));
    assert!(got.contains("F32 C and D"), "{got}");
    let mut half = tiles(2, 2, 2, OPERANDS);
    half[0].elem = F16;
    let got = why(&mma(2, 2, half));
    assert!(got.contains("TF32 flag on a tile that is not F32"), "{got}");
}

#[test]
fn the_flag_is_not_written_when_false_and_survives_a_round_trip() {
    let plain = serde_json::to_string(&AllocDecl::tile("a", F32, 2, 2)).unwrap();
    assert!(!plain.contains("tf32"), "{plain}");
    let flagged = AllocDecl::tf32_tile("a", 2, 2);
    let text = serde_json::to_string(&flagged).unwrap();
    assert_eq!(serde_json::from_str::<AllocDecl>(&text).unwrap(), flagged);
}
