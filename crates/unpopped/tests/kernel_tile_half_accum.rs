// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`TileMma` into an `F16` or `BF16` accumulator** (ROADMAP U72): the WMMA `.f16` accumulator (PTX ISA 9.5 section
//! 9.7.16.4) and Apple's `half` `simdgroup_matrix`. The contract is `Stmt::Mma`'s half-width accumulator: exact `f64`
//! products, `C` plus the products in ascending `k`, **one** rounding to the accumulator type. The inputs below are chosen
//! so that rounding after each product, or rounding through `f32` first, gives a different answer.

use unpopped::exec::{AllocDecl, LaunchShape};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, Bf16, F16, F32, U32};

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![u(0)],
    }
}

/// `d = a.b + c` with `a` `1 x k`, `b` `k x 1`.
fn dot(k: u32, elem: ElementKind, acc: ElementKind) -> KernelFn {
    let load = |d: u32, per_row: u32| Stmt::TileLoad {
        d,
        src: at(d),
        elements_per_row: u(per_row.into()),
        origin: [u(0), u(0)],
        transpose: false,
    };
    let body = vec![
        load(0, k),
        load(1, 1),
        load(2, 1),
        Stmt::TileMma {
            d: 3,
            a: 0,
            b: 1,
            c: 2,
        },
        Stmt::TileStore {
            a: 3,
            dst: at(3),
            elements_per_row: u(1),
            origin: [u(0), u(0)],
            transpose: false,
        },
    ];
    KernelFn::new(
        "tile_dot",
        acc,
        vec![
            Param::buffer("a", elem, BufferRole::Read, Some(1)),
            Param::buffer("b", elem, BufferRole::Read, Some(1)),
            Param::buffer("c", acc, BufferRole::Read, Some(1)),
            Param::buffer("d", acc, BufferRole::Write, Some(1)),
        ],
        vec![],
        Block(body),
    )
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
    .with_allocs(vec![
        AllocDecl::tile("a", elem, 1, k),
        AllocDecl::tile("b", elem, k, 1),
        AllocDecl::tile("c", acc, 1, 1),
        AllocDecl::tile("d", acc, 1, 1),
    ])
}

fn buf(ty: ElementKind, xs: &[f64]) -> TypedBuffer {
    let bytes = xs
        .iter()
        .flat_map(|&x| match ty {
            F16 => half::f16::from_f64(x).to_le_bytes(),
            Bf16 => half::bf16::from_f64(x).to_le_bytes(),
            other => panic!("not a half type: {other:?}"),
        })
        .collect();
    TypedBuffer::new(ty, vec![xs.len() as i64], vec![1], bytes)
}

fn run(a: &[f64], b: &[f64], c: f64, elem: ElementKind, acc: ElementKind) -> f64 {
    let kernel = dot(a.len() as u32, elem, acc);
    assert_eq!(check_kernel(&kernel), Ok(()), "{elem:?} into {acc:?}");
    let mut args = vec![
        KernelArg::Buffer(buf(elem, a)),
        KernelArg::Buffer(buf(elem, b)),
        KernelArg::Buffer(buf(acc, &[c])),
        KernelArg::Buffer(buf(acc, &[0.0])),
    ];
    run_launch(&kernel, &mut args).unwrap();
    let KernelArg::Buffer(out) = &args[3] else {
        unreachable!("d is a buffer")
    };
    let raw = [out.bytes[0], out.bytes[1]];
    match acc {
        F16 => half::f16::from_le_bytes(raw).to_f64(),
        _ => half::bf16::from_le_bytes(raw).to_f64(),
    }
}

fn pow(e: i32) -> f64 {
    2f64.powi(e)
}

#[test]
fn the_sum_is_rounded_once_not_after_each_product() {
    // f16 at 2048 has a spacing of 2: 2048 + 1 + 1 is 2050 summed exactly, 2048 if rounded after each step.
    for elem in [F16, Bf16] {
        assert_eq!(run(&[1.0, 1.0], &[1.0, 1.0], 2048.0, elem, F16), 2050.0);
        // bf16 at 256 has a spacing of 2.
        assert_eq!(run(&[1.0, 1.0], &[1.0, 1.0], 256.0, elem, Bf16), 258.0);
    }
}

#[test]
fn the_sum_is_not_rounded_through_f32_first() {
    // 1 + half an f16 spacing + a bit far below f32's precision: rounding once goes up, through f32 it ties to even (1.0).
    let (a, b) = ([1.0, pow(-5), pow(-13)], [1.0, pow(-6), pow(-13)]);
    assert_eq!(run(&a, &b, 0.0, F16, F16), 1.0 + pow(-10));
    let (a, b) = ([1.0, pow(-4), pow(-17)], [1.0, pow(-4), pow(-17)]);
    assert_eq!(run(&a, &b, 0.0, Bf16, Bf16), 1.0 + pow(-7));
}

#[test]
fn a_half_accumulator_over_a_wider_operand_is_refused() {
    // control: the same shape over half operands is admitted by the tests above.
    for acc in [F16, Bf16] {
        assert!(check_kernel(&dot(2, F32, acc)).is_err(), "F32 into {acc:?}");
    }
}

/// FP8 operands into an `F32` accumulator (the cooperative-matrix FP8 product).
#[test]
fn fp8_operands_sum_into_f32() {
    use unpopped_vocab::{Fp8E4M3FN, Fp8E5M2};
    let fp8 = |ty: ElementKind, xs: &[f32]| {
        let bytes = xs
            .iter()
            .map(|&x| match ty {
                ElementKind::Fp8E4M3FN => Fp8E4M3FN::from_f32(x).0,
                _ => Fp8E5M2::from_f32(x).0,
            })
            .collect();
        KernelArg::Buffer(TypedBuffer::new(ty, vec![xs.len() as i64], vec![1], bytes))
    };
    let word = |x: f32| {
        KernelArg::Buffer(TypedBuffer::new(
            F32,
            vec![1],
            vec![1],
            x.to_le_bytes().to_vec(),
        ))
    };
    for elem in [ElementKind::Fp8E4M3FN, ElementKind::Fp8E5M2] {
        let kernel = dot(2, elem, F32);
        assert_eq!(check_kernel(&kernel), Ok(()), "{elem:?}");
        let mut args = vec![
            fp8(elem, &[3.0, -2.0]),
            fp8(elem, &[1.5, 4.0]),
            word(0.25),
            word(0.0),
        ];
        run_launch(&kernel, &mut args).unwrap();
        let KernelArg::Buffer(out) = &args[3] else {
            unreachable!("d is a buffer")
        };
        // 3 * 1.5 + -2 * 4 + 0.25
        assert_eq!(out.bytes, (-3.25f32).to_le_bytes(), "{elem:?}");
        // no half accumulator over an 8-bit float
        assert!(check_kernel(&dot(2, elem, F16)).is_err(), "{elem:?}");
    }
}
