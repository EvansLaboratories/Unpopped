// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Round 32: edges of the oracle's integer index evaluation** (`eval_int_op` and the `CoordInt` / `ConstInt` leaves in
//! `oracle/expr_eval.rs`) at 1- and 2-byte widths and at I32. Each operator is read through a `Select` over a coordinate, so a
//! swapped `Min` / `Max` or a flipped comparison changes a stored value; the narrow `CoordInt` is compared before any store can wrap
//! it again. Each test names the mutant it was written against.

use unpopped::ir::{BinaryOp, Expr, OpDef, coord_int, konst, konst_int};
use unpopped::oracle::{TypedBuffer, evaluate};
use unpopped::plan::build_plan;
use unpopped_vocab::{ArchSku, ElementKind, OpCategory, OperandDesc, structure_key};

const F32: ElementKind = ElementKind::F32;

fn int_op(name: &str, body: Expr, out: ElementKind) -> OpDef {
    let mut op = OpDef::elementwise(name, 1, &[F32], body);
    op.out_dtype = Some(out);
    op
}

fn run(op: &OpDef, n: i64, out: ElementKind) -> TypedBuffer {
    let a = OperandDesc::new(1, &[n], &[1], F32, 256);
    let o = OperandDesc::new(1, &[n], &[1], out, 256);
    let operands = vec![a, o];
    let key = structure_key(OpCategory::UnaryElementwise, &operands, ArchSku::Sm89);
    let plan = build_plan(op, &key);
    evaluate(
        &plan,
        &operands,
        &[TypedBuffer::from_f32(&[n], &vec![0.0; n as usize])],
        &[],
    )
    .into_iter()
    .next()
    .expect("one output")
}

const NARROW: [ElementKind; 5] = [
    ElementKind::I8,
    ElementKind::U8,
    ElementKind::I16,
    ElementKind::U16,
    ElementKind::I32,
];

/// `Max` / `Min` of a coordinate and 4, over eight elements, at every narrow width and I32.
#[test]
fn min_and_max_pick_the_larger_and_the_smaller() {
    for t in NARROW {
        let c = || coord_int(0, t);
        let max = run(
            &int_op("mx", c().binary(BinaryOp::Max, konst_int(4, t)), t),
            8,
            t,
        );
        let min = run(
            &int_op("mn", c().binary(BinaryOp::Min, konst_int(4, t)), t),
            8,
            t,
        );
        for i in 0..8usize {
            assert_eq!(max.bits_at(i), i.max(4) as u128, "{t:?} max at {i}");
            assert_eq!(min.bits_at(i), i.min(4) as u128, "{t:?} min at {i}");
        }
    }
}

/// Each comparison against 3, read as `Select(cmp, 1, 0)`, true exactly where the relation holds.
#[test]
fn each_comparison_is_true_exactly_where_its_relation_holds() {
    let cases: [(BinaryOp, fn(usize) -> bool); 6] = [
        (BinaryOp::CmpEq, |i| i == 3),
        (BinaryOp::CmpNe, |i| i != 3),
        (BinaryOp::CmpLt, |i| i < 3),
        (BinaryOp::CmpLe, |i| i <= 3),
        (BinaryOp::CmpGt, |i| i > 3),
        (BinaryOp::CmpGe, |i| i >= 3),
    ];
    for t in NARROW {
        for (op, holds) in cases {
            let cond = coord_int(0, t).binary(op, konst_int(3, t));
            let body = cond.select(konst_int(1, t), konst_int(0, t));
            let got = run(&int_op("cmp", body, t), 8, t);
            for i in 0..8usize {
                assert_eq!(got.bits_at(i), u128::from(holds(i)), "{t:?} {op:?} at {i}");
            }
        }
    }
}

/// A coordinate past the narrow type's range wraps to the type's width, and a comparison sees the wrapped value: 300 is 44 at U8
/// (below 100), 200 is -56 at I8 (below 0), 70000 is 4464 at U16 (below 5000). Against a coordinate typed wider this compares the
/// unwrapped number instead.
#[test]
fn a_comparison_sees_a_narrow_coordinate_wrapped_to_its_width() {
    let cases = [
        (ElementKind::U8, 301_i64, 300_usize, 100_i64),
        (ElementKind::I8, 256, 200, 0),
        (ElementKind::U16, 70001, 70000, 5000),
    ];
    for (t, n, at, limit) in cases {
        let cond = coord_int(0, t).binary(BinaryOp::CmpLt, konst_int(i128::from(limit), t));
        let body = cond.select(konst_int(1, t), konst_int(0, t));
        let got = run(&int_op("wrapcmp", body, t), n, t);
        assert_eq!(
            got.bits_at(at),
            1,
            "{t:?}: coordinate {at} wraps below {limit}"
        );
        // control: coordinates that fit are compared as they are
        assert_eq!(
            got.bits_at(1),
            u128::from(1 < limit),
            "{t:?}: 1 against {limit}"
        );
        assert_eq!(
            got.bits_at(limit as usize + 100),
            0,
            "{t:?}: {} is not below {limit}",
            limit + 100
        );
    }
}

/// A float condition is rounded to the compute dtype before it is tested against zero: 1e-50 is zero in F32, so the else arm is taken.
#[test]
fn a_float_select_condition_is_rounded_to_the_compute_dtype_first() {
    let t = ElementKind::I32;
    let tiny = konst(1.0e-50).select(konst_int(7, t), konst_int(9, t));
    assert_eq!(run(&int_op("tiny", tiny, t), 1, t).bits_at(0), 9);
    // control: a condition that survives the rounding takes the first arm
    let one = konst(1.0).select(konst_int(7, t), konst_int(9, t));
    assert_eq!(run(&int_op("one", one, t), 1, t).bits_at(0), 7);
}

/// A sum that wraps at the narrow width compares equal to the wrapped value (255 + 1 is 0 at U8).
#[test]
fn a_wrapped_narrow_sum_compares_as_its_wrapped_value() {
    let t = ElementKind::U8;
    let sum = konst_int(255, t) + konst_int(1, t);
    let body = sum
        .binary(BinaryOp::CmpEq, konst_int(0, t))
        .select(konst_int(1, t), konst_int(0, t));
    assert_eq!(run(&int_op("wrapeq", body, t), 1, t).bits_at(0), 1);
}
