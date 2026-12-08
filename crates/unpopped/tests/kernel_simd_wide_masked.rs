// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Wide SIMD values, other lane-wise operators, and masked or strided SIMD access** (union rows Mojo 52 and 55),
//! composed from what the IR has: an 8 x `F32` (256-bit) value is two packed locals; an operator with no packed form
//! (divide, square root) is applied per `Extract`ed lane and `Pack`ed again; a masked or strided access is one
//! `MaskedLoad`, `Load` or `MaskedStore` per lane. None of these is a single vector node, and the test claims none.

use unpopped::exec::LaunchShape;
use unpopped::ir::{ScalarExpr, UnaryOp};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{F32, U32};

fn at(buffer: u32, i: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::ConstInt(i128::from(i), U32)],
    }
}

fn local(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
}

fn lane(vector: u32, i: u8) -> ScalarExpr {
    ScalarExpr::Extract(Box::new(local(vector)), i)
}

/// Buffers `a` (read) and `out`, zero-filled to `out_len`.
fn run(locals: Vec<LocalDecl>, body: Vec<Stmt>, a: &[f32], out_len: usize) -> Vec<f32> {
    let params = vec![
        Param::buffer("a", F32, BufferRole::Read, Some(1)),
        Param::buffer("out", F32, BufferRole::ReadWrite, Some(1)),
    ];
    let k = KernelFn::new("simd_wide", F32, params, locals, Block(body))
        .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    assert_eq!(check_kernel(&k), Ok(()));
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[a.len() as i64], a)),
        KernelArg::Buffer(TypedBuffer::from_f32(
            &[out_len as i64],
            &vec![-1.0; out_len],
        )),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(out) = &args[1] else {
        unreachable!("a buffer")
    };
    out.bytes
        .chunks(4)
        .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

const A: [f32; 16] = [
    4.0, 9.0, 16.0, 25.0, 36.0, 49.0, 64.0, 81.0, // value
    2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, // divisor
];

/// `out[0..8] = a[0..8] / a[8..16]`, `out[8..16] = sqrt(a[0..8])`; `divisor_half` picks the divisor of the upper half.
fn wide(divisor_half: u32) -> Vec<f32> {
    // locals 0..4 hold `a` as four vectors; 4..8 the four results
    let mut body: Vec<Stmt> = (0..4)
        .map(|v| Stmt::Load {
            local: v,
            place: at(0, 4 * v),
        })
        .collect();
    for half in 0..2u32 {
        let divisor = if half == 0 { 2 } else { divisor_half };
        let quotient = (0..4)
            .map(|i| ScalarExpr::Div(Box::new(lane(half, i)), Box::new(lane(divisor, i))))
            .collect();
        let root = (0..4)
            .map(|i| ScalarExpr::Unary(UnaryOp::Sqrt, Box::new(lane(half, i))))
            .collect();
        for (n, value) in [(0, quotient), (1, root)] {
            let to = 4 + 2 * n + half;
            body.push(Stmt::Let {
                local: to,
                init: ScalarExpr::Pack(value),
            });
            body.push(Stmt::Store {
                place: at(1, 8 * n + 4 * half),
                value: local(to),
            });
        }
    }
    run(vec![LocalDecl::packed(F32, 4); 8], body, &A, 16)
}

#[test]
fn a_256_bit_value_divides_and_takes_roots_lane_by_lane() {
    let want: Vec<f32> = (0..8)
        .map(|i| A[i] / A[8 + i])
        .chain((0..8).map(|i| A[i].sqrt()))
        .collect();
    assert_eq!(wide(3), want);
    assert_ne!(wide(2), want, "the upper half needs its own divisor");
}

/// Lane `i` reads `a[i * stride]` where `mask[i]`, else 100; the result is stored where `mask[i]` into `out[i]`.
/// Lanes past the end of `a` are masked off, so the access is never made.
fn masked_strided(mask: [bool; 4], stride: u32) -> Vec<f32> {
    let flag = |i: usize| ScalarExpr::ConstInt(i128::from(mask[i]), U32);
    // locals: 0..4 the lanes, 4 the packed result
    let mut body: Vec<Stmt> = (0..4)
        .map(|i| Stmt::MaskedLoad {
            local: i,
            place: at(0, i * stride),
            mask: flag(i as usize),
            fill: ScalarExpr::Const(100.0),
        })
        .collect();
    body.push(Stmt::Let {
        local: 4,
        init: ScalarExpr::Pack((0..4).map(local).collect()),
    });
    body.extend((0..4u8).map(|i| Stmt::MaskedStore {
        place: at(1, i.into()),
        value: lane(4, i),
        mask: flag(i.into()),
    }));
    let mut locals = vec![LocalDecl::scalar(F32); 4];
    locals.push(LocalDecl::packed(F32, 4));
    run(locals, body, &A[..7], 4)
}

#[test]
fn a_masked_strided_access_touches_only_the_true_lanes() {
    // stride 3 over 7 elements: lane 3 would read a[9], and is masked off
    assert_eq!(
        masked_strided([true, false, true, false], 3),
        [4.0, -1.0, 64.0, -1.0]
    );
    assert_ne!(
        masked_strided([true, false, true, false], 2),
        [4.0, -1.0, 64.0, -1.0]
    );
}
