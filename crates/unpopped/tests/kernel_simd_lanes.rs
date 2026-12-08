// SPDX-License-Identifier: MIT OR Apache-2.0
//! **SIMD shuffle, interleave, rotate and reductions over packed locals** (union rows Mojo 53 and 54). The IR has no node for
//! any of them: each is a `Pack` of `Extract`s of vectors loaded whole, or a fold of the lanes. Inputs are `a = 1, -7, 3, 4`
//! and `b = 10, 20, 30, 40`; the expected arrays are written by hand. A wrong lane map fails by value.

use unpopped::exec::LaunchShape;
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{F32, U32};

const IN: [f32; 8] = [1.0, -7.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];

fn at(buffer: u32, i: i64) -> Place {
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::ConstInt(i128::from(i), U32)],
    }
}

/// Lane `i` of the 8-lane view `a ++ b` (locals 0 and 1).
fn lane(i: u8) -> ScalarExpr {
    let local = ScalarExpr::Local(u32::from(i / 4));
    ScalarExpr::Extract(Box::new(local), i % 4)
}

/// `a` and `b` are loaded as two vectors; each of `values` is stored at its index of `out`.
fn run(values: Vec<ScalarExpr>) -> Vec<f32> {
    let mut body = vec![
        Stmt::Load {
            local: 0,
            place: at(0, 0),
        },
        Stmt::Load {
            local: 1,
            place: at(0, 4),
        },
    ];
    let n = values.len();
    for (i, value) in values.into_iter().enumerate() {
        let local = 2 + i as u32;
        body.push(Stmt::Let { local, init: value });
        body.push(Stmt::Store {
            place: at(1, i as i64),
            value: ScalarExpr::Local(local),
        });
    }
    let mut locals = vec![LocalDecl::packed(F32, 4); 2];
    locals.extend(vec![LocalDecl::scalar(F32); n]);
    let params = vec![
        Param::buffer("in", F32, BufferRole::Read, Some(1)),
        Param::buffer("out", F32, BufferRole::ReadWrite, Some(1)),
    ];
    let k = KernelFn::new("simd", F32, params, locals, Block(body))
        .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    assert_eq!(check_kernel(&k), Ok(()), "well formed");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[8], &IN)),
        KernelArg::Buffer(TypedBuffer::from_f32(&[n as i64], &vec![0.0; n])),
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

fn shuffled(map: &[u8]) -> Vec<f32> {
    run(map.iter().map(|&i| lane(i)).collect())
}

#[test]
fn interleave_and_deinterleave_place_every_lane() {
    assert_eq!(
        shuffled(&[0, 4, 1, 5, 2, 6, 3, 7]),
        [1.0, 10.0, -7.0, 20.0, 3.0, 30.0, 4.0, 40.0]
    );
    assert_eq!(
        shuffled(&[0, 2, 4, 6, 1, 3, 5, 7]),
        [1.0, 3.0, 10.0, 30.0, -7.0, 4.0, 20.0, 40.0]
    );
}

#[test]
fn rotate_reverse_and_a_two_vector_shuffle_place_every_lane() {
    // rotate left by 1, then reverse, then an arbitrary mask over both vectors
    assert_eq!(shuffled(&[1, 2, 3, 0]), [-7.0, 3.0, 4.0, 1.0]);
    assert_eq!(shuffled(&[3, 2, 1, 0]), [4.0, 3.0, -7.0, 1.0]);
    assert_eq!(shuffled(&[7, 0, 0, 5]), [40.0, 1.0, 1.0, 20.0]);
}

/// A left fold of the four lanes of `a`.
fn reduce(f: impl Fn(ScalarExpr, ScalarExpr) -> ScalarExpr) -> ScalarExpr {
    (1..4).fold(lane(0), |acc, i| f(acc, lane(i)))
}

fn pick(op: BinaryOp, a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    let keep = ScalarExpr::Binary(op, Box::new(a.clone()), Box::new(b.clone()));
    ScalarExpr::Select(Box::new(keep), Box::new(a), Box::new(b))
}

#[test]
fn sum_product_max_and_min_reductions_fold_every_lane() {
    let got = run(vec![
        reduce(|a, b| ScalarExpr::Add(Box::new(a), Box::new(b))),
        reduce(|a, b| ScalarExpr::Mul(Box::new(a), Box::new(b))),
        reduce(|a, b| pick(BinaryOp::CmpGt, a, b)),
        reduce(|a, b| pick(BinaryOp::CmpLt, a, b)),
    ]);
    assert_eq!(got, [1.0, -84.0, 4.0, -7.0]);
}

#[test]
fn an_off_by_one_rotate_and_a_reduction_that_drops_a_lane_fail_by_value() {
    assert_ne!(shuffled(&[2, 3, 0, 1]), shuffled(&[1, 2, 3, 0]));
    let three = (1..3).fold(lane(0), |a, i| {
        ScalarExpr::Add(Box::new(a), Box::new(lane(i)))
    });
    assert_eq!(run(vec![three]), [-3.0], "not 1");
}
