// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`oracle::evaluate_onto`: a destination the caller pre-filled** (ROADMAP E11). `evaluate` starts
//! every output zeroed, so a gather's `OobPolicy::Skip` ("leave the cell alone") and `ZeroFill`
//! ("write zero") gave the same bytes. Starting from the caller's image tells them apart, and shows a
//! scatter keeping the cells it never targets and combining into the ones it does.

use unpopped::ir::{OobPolicy, OpDef};
use unpopped::oracle::{TypedBuffer, evaluate, evaluate_onto};
use unpopped::plan::try_build_plan;
use unpopped_vocab::{ArchSku, ElementKind, OpCategory, OperandDesc, try_structure_key};

const F32: ElementKind = ElementKind::F32;
const I32: ElementKind = ElementKind::I32;

fn desc(dtype: ElementKind) -> OperandDesc {
    OperandDesc::new(2, &[1, 4], &[4, 1], dtype, 256)
}

fn floats(b: &TypedBuffer) -> Vec<f32> {
    b.bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Run `op` over `[1, 4]` operands, onto `start` when given.
fn run(op: &OpDef, inputs: &[TypedBuffer; 2], start: Option<&[f32]>) -> Vec<f32> {
    let ops = [desc(F32), desc(I32), desc(F32)];
    let key = try_structure_key(OpCategory::BinaryElementwise, &ops, ArchSku::Sm89).expect("a key");
    let plan = try_build_plan(op, &key).expect("the op plans");
    let out = match start {
        Some(s) => evaluate_onto(
            &plan,
            &ops,
            inputs,
            &[],
            vec![TypedBuffer::from_f32(&[1, 4], s)],
        ),
        None => evaluate(&plan, &ops, inputs, &[]),
    };
    floats(&out[0])
}

fn inputs(index: [i32; 4]) -> [TypedBuffer; 2] {
    [
        TypedBuffer::from_f32(&[1, 4], &[10.0, 20.0, 30.0, 40.0]),
        TypedBuffer::from_i32(&[1, 4], &index),
    ]
}

const START: [f32; 4] = [-1.0, -2.0, -3.0, -4.0];

#[test]
fn skip_keeps_the_callers_cell_and_zero_fill_overwrites_it() {
    // Lanes 1 and 2 are out of range, above and below.
    let given = inputs([3, 9, -1, 0]);
    let skip = OpDef::gather("s", &[F32], 1, OobPolicy::Skip, I32);
    let zero = OpDef::gather("z", &[F32], 1, OobPolicy::ZeroFill, I32);
    assert_eq!(run(&skip, &given, Some(&START)), [40.0, -2.0, -3.0, 10.0]);
    assert_eq!(run(&zero, &given, Some(&START)), [40.0, 0.0, 0.0, 10.0]);
    // Control: from the zeroed start the two are the same bytes.
    assert_eq!(run(&skip, &given, None), run(&zero, &given, None));
}

#[test]
fn a_scatter_leaves_untargeted_cells_and_adds_into_the_callers_values() {
    // Targets 0 twice, 2 once, and one out of range: cells 1 and 3 are never written.
    let given = inputs([0, 2, 0, 7]);
    let assign = OpDef::scatter("a", &[F32], 1, I32);
    let add = OpDef::scatter_add("p", &[F32], 1, I32);
    assert_eq!(run(&assign, &given, Some(&START)), [30.0, -2.0, 20.0, -4.0]);
    assert_eq!(run(&add, &given, Some(&START)), [39.0, -2.0, 17.0, -4.0]);
}

#[test]
#[should_panic(expected = "evaluate_onto")]
fn a_destination_with_the_wrong_layout_is_refused() {
    let ops = [desc(F32), desc(I32), desc(F32)];
    let key = try_structure_key(OpCategory::BinaryElementwise, &ops, ArchSku::Sm89).expect("a key");
    let op = OpDef::gather("s", &[F32], 1, OobPolicy::Skip, I32);
    let plan = try_build_plan(&op, &key).expect("the op plans");
    let short = vec![TypedBuffer::from_f32(&[1, 2], &[0.0, 0.0])];
    let _ = evaluate_onto(&plan, &ops, &inputs([0, 1, 2, 3]), &[], short);
}
