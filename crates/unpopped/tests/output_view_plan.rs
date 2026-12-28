// SPDX-License-Identifier: MIT OR Apache-2.0
//! An output view at the plan layer (`OpDef::out_view`, ROADMAP U125): the gate refuses it unless the caller says it stores
//! through one, the oracle stores each coordinate at the view's element, and the ill-formed forms are refused by name.

use unpopped::ir::{Expr, OpDef, ScalarExpr, View, WriteCombine, WriteIndex};
use unpopped::kernel_lift::{LiftDecline, lift_elementwise_opdef};
use unpopped::oracle::{TypedBuffer, evaluate, evaluate_onto};
use unpopped::pattern::{PatternError, derive_pattern};
use unpopped::plan::{PlanError, Schedule, try_build_plan, try_build_plan_output_view};
use unpopped::recipe::semantics_dag;
use unpopped::shape::{ShapeError, ShapeRuleForm, output_shape, shape_rule_form};
use unpopped_vocab::{ArchSku, ElementKind, OpCategory, OperandDesc, StructureKey, structure_key};

const F32: ElementKind = ElementKind::F32;

fn dense(shape: &[i64]) -> OperandDesc {
    let mut strides = vec![1i64; shape.len()];
    for d in (0..shape.len().saturating_sub(1)).rev() {
        strides[d] = strides[d + 1] * shape[d + 1];
    }
    OperandDesc::new(shape.len(), shape, &strides, F32, 256)
}

fn operands() -> Vec<OperandDesc> {
    vec![dense(&[2, 3]), dense(&[2, 3])]
}

fn key(ops: &[OperandDesc]) -> StructureKey {
    structure_key(OpCategory::UnaryElementwise, ops, ArchSku::Sm89)
}

fn copy() -> OpDef {
    OpDef::elementwise("copy", 1, &[F32], Expr(ScalarExpr::Input(0)))
}

fn layout(shape: &[i64], stride: &[i64]) -> View {
    View::Layout {
        shape: shape.to_vec(),
        stride: stride.to_vec(),
    }
}

fn buf(values: &[f32], shape: &[i64], stride: &[i64]) -> TypedBuffer {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    TypedBuffer::new(F32, shape.to_vec(), stride.to_vec(), bytes)
}

fn values(b: &TypedBuffer) -> Vec<f32> {
    b.bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

const SRC: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];

#[test]
fn the_gate_refuses_an_output_view_unless_the_caller_says_it_stores_through_one() {
    let ops = operands();
    let key = key(&ops);
    let op = copy().with_output_view(layout(&[2, 3], &[5, 1]));
    match try_build_plan(&op, &key) {
        Err(PlanError::InadmissibleOpInCell { detail }) => {
            assert!(detail.contains("output_views"), "{detail}")
        }
        other => panic!("expected the output-view refusal, got {other:?}"),
    }
    let plan = try_build_plan_output_view(&op, &key).expect("admitted");
    assert_eq!(plan.schedule, Schedule::Strided);
    assert_eq!(plan.out_view, &op.out_view);
    // without a view both entries build the same plan
    assert!(try_build_plan(&copy(), &key).is_ok());
    // no pattern grammar says where an output view stores, so none is derived
    assert_eq!(derive_pattern(&op), Err(PatternError::ViewUnsupported));
}

#[test]
fn the_oracle_stores_each_coordinate_at_the_views_element() {
    let ops = operands();
    let key = key(&ops);
    // rows 5 apart, columns adjacent: a 2x3 window into a 2x5 tensor
    let op = copy().with_output_view(layout(&[2, 3], &[5, 1]));
    let plan = try_build_plan_output_view(&op, &key).unwrap();
    let inputs = [buf(&SRC, &[2, 3], &[3, 1])];
    let out = evaluate(&plan, &ops, &inputs, &[]);
    assert_eq!(values(&out[0]), [1.0, 2.0, 3.0, 0.0, 0.0, 4.0, 5.0, 6.0]);
    // over a filled, longer tensor the elements outside the window keep their value
    let base = buf(&[-1.0; 10], &[2, 3], &[5, 1]);
    let out = evaluate_onto(&plan, &ops, &inputs, &[], vec![base]);
    assert_eq!(
        values(&out[0]),
        [1.0, 2.0, 3.0, -1.0, -1.0, 4.0, 5.0, 6.0, -1.0, -1.0]
    );
}

#[test]
fn a_transposing_output_view_stores_column_major() {
    let ops = operands();
    let key = key(&ops);
    let op = copy().with_output_view(layout(&[2, 3], &[1, 2]));
    let plan = try_build_plan_output_view(&op, &key).unwrap();
    let out = evaluate(&plan, &ops, &[buf(&SRC, &[2, 3], &[3, 1])], &[]);
    assert_eq!(values(&out[0]), [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
}

fn gate(op: &OpDef) {
    let ops = operands();
    let _ = try_build_plan_output_view(op, &key(&ops));
}

#[test]
#[should_panic(expected = "store two coordinates at one element")]
fn a_view_that_overlaps_is_refused() {
    // row 1 starts at element 2, where row 0 still has its last column
    gate(&copy().with_output_view(layout(&[2, 3], &[2, 1])));
}

#[test]
#[should_panic(expected = "store two coordinates at one element")]
fn a_zero_stride_on_a_long_axis_is_refused() {
    gate(&copy().with_output_view(layout(&[2, 3], &[0, 1])));
}

#[test]
fn a_zero_stride_on_an_axis_of_one_is_admitted() {
    let ops = vec![dense(&[1, 3]), dense(&[1, 3])];
    let op = copy().with_output_view(layout(&[1, 3], &[0, 1]));
    assert!(try_build_plan_output_view(&op, &key(&ops)).is_ok());
}

#[test]
#[should_panic(expected = "v1 admits only a Layout output view")]
fn only_a_layout_is_an_output_view() {
    gate(&copy().with_output_view(View::Permute { perm: vec![1, 0] }));
}

#[test]
#[should_panic(expected = "a scatter both decide the store address")]
fn an_output_view_with_a_scatter_is_refused() {
    let mut op = copy().with_output_view(layout(&[2, 3], &[5, 1]));
    op.n_inputs = 2;
    op.write_index = WriteIndex::ScatterIndexed {
        index_operand: 1,
        axis: 0,
        combine: WriteCombine::Assign,
        oob: unpopped::ir::OobPolicy::Skip,
        index_dtype: ElementKind::I32,
    };
    let ops = vec![dense(&[2, 3]), dense(&[2, 3]), dense(&[2, 3])];
    let _ = try_build_plan_output_view(&op, &key(&ops));
}

#[test]
#[should_panic(expected = "single-output")]
fn an_output_view_on_a_multi_output_op_is_refused() {
    let body = || Expr(ScalarExpr::Input(0));
    let op = OpDef::elementwise_multi("two", 1, &[F32], vec![body(), body()])
        .with_output_view(layout(&[2, 3], &[5, 1]));
    let ops = vec![dense(&[2, 3]); 3];
    let _ = try_build_plan_output_view(&op, &key(&ops));
}

#[test]
fn an_output_view_has_no_shape_rule_no_recipe_and_no_kernel_lift() {
    let op = copy().with_output_view(layout(&[2, 3], &[5, 1]));
    assert!(matches!(
        output_shape(&op, &[vec![2, 3]]),
        Err(ShapeError::NotDerivable { .. })
    ));
    assert!(matches!(
        shape_rule_form(&op, &[vec![2, 3]]),
        ShapeRuleForm::NotDerivable { .. }
    ));
    assert!(matches!(
        lift_elementwise_opdef(&op, F32, 2),
        Err(LiftDecline::UnsupportedForm("an output view"))
    ));
    assert_eq!(semantics_dag(&op), None);
}
