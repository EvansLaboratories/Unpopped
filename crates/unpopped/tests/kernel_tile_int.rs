// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Integer `TileMma`** (ROADMAP U74): `S8`/`U8`/`I4`/`U4` operand tiles into an `S32` accumulator, the integer and
//! sub-byte `wmma.mma` types (PTX ISA 9.5 section 9.7.16.4.5, pp. 528-529: `.atype` equals `.btype`, C and D are `.s32`,
//! the accumulation wraps). `.satfinite` is not modelled.

use unpopped::exec::{AllocDecl, LaunchShape};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, F32, I4, I8, I32, U4, U8, U32};

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![u(0)],
    }
}

/// `D = A.B + C` over `m x k`, `k x n`, `m x n` tiles, row-major buffers `a`, `b`, `c` into `d`.
fn mma(m: u32, n: u32, k: u32, ta: ElementKind, tb: ElementKind, acc: ElementKind) -> KernelFn {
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
    KernelFn::new(
        "tile_int",
        I32,
        vec![
            Param::buffer("a", ta, BufferRole::Read, Some(1)),
            Param::buffer("b", tb, BufferRole::Read, Some(1)),
            Param::buffer("c", acc, BufferRole::Read, Some(1)),
            Param::buffer("d", acc, BufferRole::Write, Some(1)),
        ],
        vec![],
        Block(body),
    )
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
    .with_allocs(vec![
        AllocDecl::tile("a", ta, m, k),
        AllocDecl::tile("b", tb, k, n),
        AllocDecl::tile("c", acc, m, n),
        AllocDecl::tile("d", acc, m, n),
    ])
}

fn buf(ty: ElementKind, xs: &[i64]) -> TypedBuffer {
    let shape = [xs.len() as i64];
    match ty {
        I4 | U4 => {
            let bytes: Vec<u8> = xs
                .chunks(2)
                .map(|p| (p[0] as u8 & 0xF) | ((p.get(1).copied().unwrap_or(0) as u8) << 4))
                .collect();
            TypedBuffer::from_packed_bytes(ty, &shape, &bytes)
        }
        I8 | U8 => TypedBuffer::new(
            ty,
            shape.to_vec(),
            vec![1],
            xs.iter().map(|&x| x as u8).collect(),
        ),
        I32 => TypedBuffer::new(
            ty,
            shape.to_vec(),
            vec![1],
            xs.iter().flat_map(|&x| (x as i32).to_le_bytes()).collect(),
        ),
        other => panic!("no encoder for {other:?}"),
    }
}

/// Values spanning the whole range of `ty`, so a signed/unsigned mix-up changes the answer.
fn values(ty: ElementKind, seed: i64, len: u32) -> Vec<i64> {
    let (lo, span) = match ty {
        I8 => (-128, 256),
        U8 => (0, 256),
        I4 => (-8, 16),
        U4 => (0, 16),
        _ => (-1000, 2001),
    };
    (0..i64::from(len))
        .map(|i| lo + (seed * 977 + i * 389).rem_euclid(span))
        .collect()
}

fn run(m: u32, n: u32, k: u32, ty: ElementKind, a: &[i64], b: &[i64], c: &[i64]) -> Vec<i32> {
    let kernel = mma(m, n, k, ty, ty, I32);
    assert_eq!(check_kernel(&kernel), Ok(()), "{ty:?} {m}x{n}x{k}");
    let mut args = vec![
        KernelArg::Buffer(buf(ty, a)),
        KernelArg::Buffer(buf(ty, b)),
        KernelArg::Buffer(buf(I32, c)),
        KernelArg::Buffer(buf(I32, &vec![0; c.len()])),
    ];
    run_launch(&kernel, &mut args).unwrap();
    let KernelArg::Buffer(out) = &args[3] else {
        unreachable!("d is a buffer")
    };
    out.bytes
        .chunks(4)
        .map(|w| i32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

/// The hand product, wrapping at 32 bits.
fn want(m: u32, n: u32, k: u32, a: &[i64], b: &[i64], c: &[i64]) -> Vec<i32> {
    let (m, n, k) = (m as usize, n as usize, k as usize);
    let mut d = Vec::new();
    for r in 0..m {
        for col in 0..n {
            let s = (0..k).fold(c[r * n + col], |s, i| s + a[r * k + i] * b[i * n + col]);
            d.push(s as i32);
        }
    }
    d
}

#[test]
fn the_wmma_integer_shapes_match_a_hand_product() {
    for (ty, shapes) in [
        (I8, &[(16, 16, 16), (8, 32, 16), (32, 8, 16)][..]),
        (U8, &[(16, 16, 16), (8, 32, 16), (32, 8, 16)][..]),
        (I4, &[(8, 8, 32)][..]),
        (U4, &[(8, 8, 32)][..]),
    ] {
        for &(m, n, k) in shapes {
            let a = values(ty, 1, m * k);
            let b = values(ty, 2, k * n);
            let c = values(I32, 3, m * n);
            assert_eq!(
                run(m, n, k, ty, &a, &b, &c),
                want(m, n, k, &a, &b, &c),
                "{ty:?} {m}x{n}x{k}"
            );
        }
    }
}

#[test]
fn the_accumulation_wraps_at_32_bits() {
    let max = i64::from(i32::MAX);
    assert_eq!(run(1, 1, 1, I8, &[1], &[1], &[max]), [i32::MIN]);
    assert_eq!(run(1, 1, 1, I8, &[-1], &[1], &[-max - 1]), [i32::MAX]);
}

#[test]
fn the_types_ptx_does_not_name_are_refused() {
    // control: the same shape over equal operand types into I32 is admitted.
    assert_eq!(check_kernel(&mma(2, 2, 2, I8, I8, I32)), Ok(()));
    for (ta, tb, acc) in [
        (I8, U8, I32),
        (I4, U4, I32),
        (I32, I32, I32),
        (I8, I8, F32),
        (U4, U4, F32),
        (F32, F32, I32),
    ] {
        assert!(
            check_kernel(&mma(2, 2, 2, ta, tb, acc)).is_err(),
            "{ta:?} {tb:?} into {acc:?}"
        );
    }
}

#[test]
fn a_sub_byte_tile_is_not_stored() {
    // a store of a sub-byte element outside a Private allocation is refused for a Store; a TileStore is no way around it
    for ty in [I4, U4] {
        let mut kernel = mma(2, 2, 2, ty, ty, I32);
        kernel.params[3] = Param::buffer("d", ty, BufferRole::Write, Some(1));
        kernel.body.0[4] = Stmt::TileStore {
            a: 0,
            dst: at(3),
            elements_per_row: u(2),
            origin: [u(0), u(0)],
            transpose: false,
        };
        let want = KernelError::Tile {
            alloc: 0,
            why: "a TileStore of a sub-byte tile",
        };
        assert_eq!(check_kernel(&kernel), Err(want), "{ty:?}");
    }
}
