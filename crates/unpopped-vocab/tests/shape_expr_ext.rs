// SPDX-License-Identifier: MIT OR Apache-2.0
//! The experimental `Tuple` (`0x0D`) and `Select` (`0x0E`) shape expressions (KISS-OPS-6.20-0013, -0014, board 740).

use unpopped_vocab::shape_expr::{
    Axis, CodecDecline, DimExpr, DimValue, Extent, ShapeDecline, ShapeExpr, decode_shape,
    encode_shape,
};
use unpopped_vocab::shape_expr_ext::{
    CompareOp, ExtDecline, ExtShape, MAX_NESTING, ShapeValue, decode_ext_shape, encode_ext_shape,
    eval_ext_shape,
};

fn same(i: u8) -> ExtShape {
    ExtShape::Core(ShapeExpr::SameAs(i))
}

fn known(dims: &[i64]) -> Vec<Extent> {
    dims.iter().map(|&d| Extent::Known(d)).collect()
}

fn select(op: CompareOp, value: DimExpr, constant: i64, then: ExtShape, els: ExtShape) -> ExtShape {
    ExtShape::Select {
        op,
        value,
        constant,
        then: Box::new(then),
        els: Box::new(els),
    }
}

fn dim0() -> DimExpr {
    DimExpr::Extent(0, Axis::Idx(0))
}

#[test]
fn a_tuple_has_the_pinned_bytes() {
    let t = ExtShape::Tuple(vec![same(0), same(1)]);
    // tag, count, then each child u16-LE length-prefixed
    let want = [0x0D, 2, 2, 0, 0x01, 0, 2, 0, 0x01, 1];
    assert_eq!(encode_ext_shape(&t).unwrap(), want);
    assert_eq!(decode_ext_shape(&want).unwrap(), t);
    // the empty tuple is its own blob, not a scalar shape
    assert_eq!(
        encode_ext_shape(&ExtShape::Tuple(Vec::new())).unwrap(),
        [0x0D, 0]
    );
}

#[test]
fn a_select_has_the_pinned_bytes() {
    let s = select(CompareOp::Ge, DimExpr::Const(5), -2, same(0), same(1));
    let mut want = vec![0x0E, 5, 9, 0, 0x03];
    want.extend_from_slice(&5i64.to_le_bytes());
    want.extend_from_slice(&(-2i64).to_le_bytes());
    want.extend_from_slice(&[2, 0, 0x01, 0, 2, 0, 0x01, 1]);
    assert_eq!(encode_ext_shape(&s).unwrap(), want);
    assert_eq!(decode_ext_shape(&want).unwrap(), s);
}

#[test]
fn the_core_codec_still_declines_both_tags() {
    assert_eq!(
        decode_shape(&[0x0D, 0]),
        Err(CodecDecline::UnknownTag(0x0D))
    );
    assert_eq!(decode_shape(&[0x0E]), Err(CodecDecline::UnknownTag(0x0E)));
    // and a core shape is the same bytes either way
    assert_eq!(
        encode_ext_shape(&same(3)).unwrap(),
        encode_shape(&ShapeExpr::SameAs(3))
    );
}

#[test]
fn each_operator_holds_and_fails_at_its_boundary() {
    let a = known(&[7]);
    let ops: &[&[Extent]] = &[&a, &a];
    let cases = [
        (CompareOp::Eq, [false, true, false]),
        (CompareOp::Ne, [true, false, true]),
        (CompareOp::Lt, [false, false, true]),
        (CompareOp::Le, [false, true, true]),
        (CompareOp::Gt, [true, false, false]),
        (CompareOp::Ge, [true, true, false]),
    ];
    // the constant is 6, 7 and 8 against a value of 7
    for (op, expected) in cases {
        for (constant, want) in [6, 7, 8].into_iter().zip(expected) {
            let s = select(op, dim0(), constant, same(0), ExtShape::Tuple(Vec::new()));
            let got = eval_ext_shape(&s, ops, &[]).unwrap();
            let then = ShapeValue::Shape(vec![DimValue::Known(7)]);
            assert_eq!(
                got,
                if want {
                    then
                } else {
                    ShapeValue::Tuple(Vec::new())
                },
                "{op:?} {constant}"
            );
        }
    }
}

#[test]
fn the_comparison_is_signed() {
    let s = select(CompareOp::Lt, DimExpr::Const(-1), 0, same(0), same(1));
    let a = known(&[1]);
    let b = known(&[2]);
    let got = eval_ext_shape(&s, &[&a, &b], &[]).unwrap();
    assert_eq!(got, ShapeValue::Shape(vec![DimValue::Known(1)]));
}

#[test]
fn only_the_chosen_branch_is_evaluated() {
    let a = known(&[1]);
    // the other branch names operand 9, which would decline if it were reached
    let s = select(CompareOp::Eq, DimExpr::Const(1), 1, same(0), same(9));
    assert_eq!(
        eval_ext_shape(&s, &[&a], &[]).unwrap(),
        ShapeValue::Shape(vec![DimValue::Known(1)])
    );
    let s = select(CompareOp::Eq, DimExpr::Const(1), 2, same(0), same(9));
    assert_eq!(
        eval_ext_shape(&s, &[&a], &[]),
        Err(ShapeDecline::OperandOutOfRange { operand: 9 })
    );
}

#[test]
fn a_gap_anywhere_inside_makes_the_whole_value_a_gap() {
    let a = vec![Extent::Known(2), Extent::Symbolic];
    let b = known(&[3]);
    let ops: &[&[Extent]] = &[&a, &b];
    // a gap in one element, two levels down
    let t = ExtShape::Tuple(vec![same(1), ExtShape::Tuple(vec![same(1), same(0)])]);
    assert_eq!(eval_ext_shape(&t, ops, &[]).unwrap(), ShapeValue::Gap);
    // no gap: a tuple of values
    let t = ExtShape::Tuple(vec![same(1), ExtShape::Tuple(vec![same(1)])]);
    assert!(matches!(
        eval_ext_shape(&t, ops, &[]).unwrap(),
        ShapeValue::Tuple(_)
    ));
    // a gap in the compared value chooses neither branch
    let s = select(
        CompareOp::Eq,
        DimExpr::Extent(0, Axis::Last),
        0,
        same(1),
        same(9),
    );
    assert_eq!(eval_ext_shape(&s, ops, &[]).unwrap(), ShapeValue::Gap);
}

#[test]
fn a_decline_in_an_element_is_a_decline_of_the_tuple() {
    let a = known(&[1]);
    let t = ExtShape::Tuple(vec![same(0), same(5)]);
    assert_eq!(
        eval_ext_shape(&t, &[&a], &[]),
        Err(ShapeDecline::OperandOutOfRange { operand: 5 })
    );
}

#[test]
fn branches_may_differ_in_kind_and_rank() {
    let a = known(&[2, 3]);
    let tuple = ExtShape::Tuple(vec![same(0), same(0)]);
    let s = select(CompareOp::Gt, dim0(), 1, tuple, same(0));
    assert!(
        matches!(eval_ext_shape(&s, &[&a], &[]).unwrap(), ShapeValue::Tuple(v) if v.len() == 2)
    );
    let s = select(
        CompareOp::Gt,
        dim0(),
        5,
        ExtShape::Tuple(vec![same(0)]),
        same(0),
    );
    assert_eq!(
        eval_ext_shape(&s, &[&a], &[]).unwrap(),
        ShapeValue::Shape(vec![DimValue::Known(2), DimValue::Known(3)])
    );
}

#[test]
fn eight_levels_are_the_limit_counting_tuple_and_select_together() {
    let mut e = same(0);
    for level in 0..MAX_NESTING {
        e = if level % 2 == 0 {
            ExtShape::Tuple(vec![e])
        } else {
            select(CompareOp::Eq, DimExpr::Const(0), 0, e, same(0))
        };
    }
    let bytes = encode_ext_shape(&e).expect("eight levels encode");
    assert_eq!(decode_ext_shape(&bytes).unwrap(), e);
    let nine = ExtShape::Tuple(vec![e]);
    assert_eq!(encode_ext_shape(&nine), Err(ExtDecline::TooDeep));
    // a reader declines a blob that nests nine, which an encoder may not have made
    let mut blob = bytes.clone();
    let mut wrapped = vec![0x0D, 1];
    wrapped.extend_from_slice(&(blob.len() as u16).to_le_bytes());
    wrapped.append(&mut blob);
    assert_eq!(decode_ext_shape(&wrapped), Err(ExtDecline::TooDeep));
}

#[test]
fn malformed_blobs_decline_and_never_panic() {
    // an op byte outside 0..=5
    let mut bad_op = encode_ext_shape(&select(
        CompareOp::Eq,
        DimExpr::Const(0),
        0,
        same(0),
        same(1),
    ))
    .unwrap();
    bad_op[1] = 6;
    assert_eq!(decode_ext_shape(&bad_op), Err(ExtDecline::BadCompareOp(6)));
    // a count that promises more children than the blob carries
    assert_eq!(
        decode_ext_shape(&[0x0D, 2, 2, 0, 0x01, 0]),
        Err(ExtDecline::Codec(CodecDecline::Truncated))
    );
    // trailing bytes after a complete tuple
    assert_eq!(
        decode_ext_shape(&[0x0D, 1, 2, 0, 0x01, 0, 0xFF]),
        Err(ExtDecline::Codec(CodecDecline::TrailingBytes))
    );
    // a child that is not a shape expression
    assert_eq!(
        decode_ext_shape(&[0x0D, 1, 1, 0, 0x42]),
        Err(ExtDecline::Codec(CodecDecline::UnknownTag(0x42)))
    );
    // every prefix of a good blob declines or decodes, never panics
    let good = encode_ext_shape(&select(
        CompareOp::Le,
        DimExpr::Extent(0, Axis::Last),
        3,
        ExtShape::Tuple(vec![same(0), same(1)]),
        same(0),
    ))
    .unwrap();
    for n in 0..good.len() {
        assert!(decode_ext_shape(&good[..n]).is_err(), "prefix {n}");
    }
    assert!(decode_ext_shape(&good).is_ok());
}

#[test]
fn a_tuple_of_more_than_255_cannot_be_encoded() {
    let t = ExtShape::Tuple(vec![same(0); 256]);
    assert_eq!(encode_ext_shape(&t), Err(ExtDecline::TooManyElements(256)));
}
