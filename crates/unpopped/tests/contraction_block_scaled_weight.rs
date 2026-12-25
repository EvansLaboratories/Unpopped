// SPDX-License-Identifier: MIT OR Apache-2.0
//! I5 (`docs/design-packed-weight-contraction.md`): an `F32` activation times an `I8` weight with a shared `F32` scale per block
//! of `K`, `out[m,n] = sum over k of a[m,k] * w[k,n] * scale[k / block, n]`. The expected values are worked out by hand from
//! that sentence, not taken from the oracle.

use unpopped::ir::{AccumSpec, ContractionAxes, OpDef, reduced};
use unpopped::kernel_lift::lift_contraction_opdef;
use unpopped::oracle::{TypedBuffer, evaluate};
use unpopped::plan::{ContractionDecline, PlanError, try_build_plan};
use unpopped_vocab::{
    ArchSku, CellFacts, ContractionRoles, ElementKind, OperandDesc, derive_structure_key,
};

const F32: ElementKind = ElementKind::F32;
const I8: ElementKind = ElementKind::I8;

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// `[1, 4]` activations times a `[4, 2]` weight with a `[2, 2]` scale (block 2); `tweak` may spoil the op or the key facts.
fn run_with(
    weight: ElementKind,
    block: u32,
    tweak: impl Fn(&mut OpDef, &mut CellFacts),
) -> Result<Vec<f32>, PlanError> {
    let a = TypedBuffer::new(F32, vec![1, 4], vec![4, 1], f32s(&[1.0, 2.0, 3.0, 4.0]));
    let w: Vec<i8> = vec![1, -2, 3, 4, -5, 6, 7, -8];
    let w = TypedBuffer::new(
        weight,
        vec![4, 2],
        vec![2, 1],
        w.iter().map(|&x| x as u8).collect(),
    );
    let s = TypedBuffer::new(F32, vec![2, 2], vec![2, 1], f32s(&[0.5, 2.0, 0.25, -1.0]));
    let ops = [
        OperandDesc::new(2, &[1, 4], &[4, 1], F32, 256),
        OperandDesc::new(2, &[4, 2], &[2, 1], weight, 256),
        OperandDesc::new(2, &[2, 2], &[2, 1], F32, 256),
        OperandDesc::new(2, &[1, 2], &[2, 1], F32, 256),
    ];
    let mut facts = CellFacts::new();
    facts.contraction_declared = true;
    facts.weight_operand = Some(1);
    facts.contraction_roles = Some(ContractionRoles::gemm(2, 0));
    facts.accumulator = Some(F32);
    let mut op = OpDef::contraction(
        "mm_q8",
        &[F32, weight, F32],
        ContractionAxes::matmul(),
        reduced(0),
    )
    .with_accum(AccumSpec::BlockScaled { block });
    op.n_inputs = 3;
    tweak(&mut op, &mut facts);
    let key = derive_structure_key(&ops, &facts, ArchSku::Sm89).expect("a key");
    let plan = try_build_plan(&op, &key)?;
    let out = evaluate(&plan, &ops, &[a, w, s], &[]).remove(0);
    assert_eq!(out.dtype, F32);
    Ok(out
        .bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

#[test]
fn each_block_of_k_is_scaled_by_its_own_column_scale() {
    // column 0: 1*1*0.5 + 2*3*0.5 + 3*-5*0.25 + 4*7*0.25 = 0.5 + 3 - 3.75 + 7 = 6.75
    // column 1: 1*-2*2 + 2*4*2 + 3*6*-1 + 4*-8*-1 = -4 + 16 - 18 + 32 = 26
    assert_eq!(run_with(I8, 2, |_, _| {}), Ok(vec![6.75, 26.0]));
}

#[test]
fn the_block_width_changes_which_scale_a_row_of_k_reads() {
    // block 4 reads scale row 0 for every k, which is (0.5, 2): column 0 is (1 + 6 - 15 + 28) * 0.5 = 10, column 1 is
    // (-2 + 8 + 18 - 32) * 2 = -16. A single-row scale, so the second row of the scale operand is never read
    assert_eq!(run_with(I8, 4, |_, _| {}), Ok(vec![10.0, -16.0]));
}

#[test]
fn the_form_declines_by_name_when_it_does_not_fit() {
    let decline = |r: Result<Vec<f32>, PlanError>| match r {
        Err(PlanError::UnservableContraction(ContractionDecline::BlockScaleMismatch {
            detail,
        })) => detail,
        other => panic!("expected BlockScaleMismatch, got {other:?}"),
    };
    assert!(decline(run_with(I8, 0, |_, _| {})).contains("at least 1"));
    assert!(
        decline(run_with(ElementKind::F16, 2, |_, _| {})).contains("F32 and the weight I8 or U8")
    );
    assert!(decline(run_with(I8, 2, |op, _| op.n_inputs = 2)).contains("scale operand"));
    assert!(
        decline(run_with(I8, 2, |op, _| {
            if let unpopped::ir::Access::Contraction { epilogue, .. } = &mut op.access {
                *epilogue = unpopped::ir::ScalarExpr::Const(1.0);
            }
        }))
        .contains("Reduced(0)")
    );
}

#[test]
fn the_kernel_lift_refuses_the_policy_by_name() {
    let op = OpDef::contraction(
        "mm_q8",
        &[F32, I8, F32],
        ContractionAxes::matmul(),
        reduced(0),
    )
    .with_accum(AccumSpec::BlockScaled { block: 2 });
    let err = lift_contraction_opdef(&op, F32).expect_err("the lift models the f64 sum only");
    assert!(
        format!("{err:?}").contains("accumulation policy"),
        "{err:?}"
    );
}
