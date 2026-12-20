// SPDX-License-Identifier: MIT OR Apache-2.0
//! `try_build_plan_multi_batch`: a contraction with several `Batch` axes (`lhs [B1, .., M, K] . rhs [B1, .., K, N] -> [B1, .., M, N]`)
//! plans and runs on the oracle, which runs over the product of the batch extents, first axis slowest. The default entry,
//! `try_build_plan`, still refuses the same op by name.

use unpopped::ir::{AxisRole, ContractionAxes, OpDef, reduced};
use unpopped::oracle::{TypedBuffer, evaluate};
use unpopped::plan::{try_build_plan, try_build_plan_multi_batch};
use unpopped_vocab::{
    ArchSku, CellFacts, ContractionRoles, ElementKind, OperandDesc, derive_structure_key,
};

const F32: ElementKind = ElementKind::F32;
const M: usize = 3;
const K: usize = 4;
const N: usize = 2;

fn row_major(shape: &[usize]) -> Vec<i64> {
    let mut strides = vec![1_i64; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1] as i64;
    }
    strides
}

fn buffer(shape: &[usize], f: impl Fn(&[usize]) -> f32) -> TypedBuffer {
    let total: usize = shape.iter().product();
    let mut bytes = Vec::new();
    for lin in 0..total {
        let mut idx = vec![0; shape.len()];
        let mut rest = lin;
        for (slot, extent) in idx.iter_mut().zip(shape).rev() {
            *slot = rest % extent;
            rest /= extent;
        }
        bytes.extend(f(&idx).to_le_bytes());
    }
    TypedBuffer::new(
        F32,
        shape.iter().map(|&d| d as i64).collect(),
        row_major(shape),
        bytes,
    )
}

/// The linear batch index of `bs` over extents `ext`, the first axis slowest.
fn linear(bs: &[usize], ext: &[usize]) -> usize {
    bs.iter().zip(ext).fold(0, |acc, (b, e)| acc * e + b)
}

fn lhs_value(b: usize, m: usize, k: usize) -> f32 {
    (1 + b * 11 + m * 7 + k * 3) as f32 * 0.5
}
fn rhs_value(b: usize, k: usize, n: usize) -> f32 {
    ((b * 3 + k * 5) as f32 - 6.0) * 0.25 + n as f32
}

struct Cell {
    ops: [OperandDesc; 3],
    inputs: [TypedBuffer; 2],
    op: OpDef,
    key: unpopped_vocab::StructureKey,
}

fn cell(b_ext: &[usize]) -> Cell {
    let nb = b_ext.len();
    let shape = |tail: [usize; 2]| [b_ext, &tail].concat();
    let lhs = buffer(&shape([M, K]), |i| {
        lhs_value(linear(&i[..nb], b_ext), i[nb], i[nb + 1])
    });
    let rhs = buffer(&shape([K, N]), |i| {
        rhs_value(linear(&i[..nb], b_ext), i[nb], i[nb + 1])
    });
    let out_shape = shape([M, N]);
    let out_strides = row_major(&out_shape);
    let to_i64 = |s: &[usize]| s.iter().map(|&d| d as i64).collect::<Vec<_>>();
    let desc = |b: &TypedBuffer| OperandDesc::new(b.shape.len(), &b.shape, &b.strides, F32, 256);
    let ops = [
        desc(&lhs),
        desc(&rhs),
        OperandDesc::new(nb + 2, &to_i64(&out_shape), &out_strides, F32, 256),
    ];
    let mut facts = CellFacts::new();
    facts.contraction_declared = true;
    facts.weight_operand = Some(1);
    facts.contraction_roles = Some(ContractionRoles::gemm(nb + 2, nb));
    let key = derive_structure_key(&ops, &facts, ArchSku::Sm89).expect("a key");
    let batch = vec![AxisRole::Batch; nb];
    let axes = ContractionAxes {
        lhs: [batch.clone(), vec![AxisRole::FreeM, AxisRole::ContractedK]].concat(),
        rhs: [batch, vec![AxisRole::ContractedK, AxisRole::FreeN]].concat(),
    };
    Cell {
        ops,
        inputs: [lhs, rhs],
        op: OpDef::contraction("mm_multi_batch", &[F32], axes, reduced(0)),
        key,
    }
}

fn reference(b_ext: &[usize]) -> Vec<f32> {
    let nbl: usize = b_ext.iter().product();
    (0..nbl)
        .flat_map(|b| (0..M).flat_map(move |m| (0..N).map(move |n| (b, m, n))))
        .map(|(b, m, n)| {
            (0..K)
                .map(|k| f64::from(lhs_value(b, m, k)) * f64::from(rhs_value(b, k, n)))
                .sum::<f64>() as f32
        })
        .collect()
}

fn run(b_ext: &[usize]) -> Vec<f32> {
    let c = cell(b_ext);
    let plan = try_build_plan_multi_batch(&c.op, &c.key).expect("the multi-batch entry plans it");
    let out = evaluate(&plan, &c.ops, &c.inputs, &[]).remove(0);
    out.bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn two_batch_axes_run_over_their_product() {
    assert_eq!(run(&[2, 3]), reference(&[2, 3]));
}

#[test]
fn three_batch_axes_run_over_their_product() {
    assert_eq!(run(&[2, 2, 3]), reference(&[2, 2, 3]));
}

#[test]
fn one_batch_axis_through_the_multi_entry_is_the_plain_batched_contraction() {
    assert_eq!(run(&[4]), reference(&[4]));
}

#[test]
fn the_default_entry_still_refuses_two_batch_axes_by_name() {
    let c = cell(&[2, 3]);
    let msg = format!("{:?}", try_build_plan(&c.op, &c.key).expect_err("refused"));
    assert!(
        msg.contains("contraction operands must be rank-2 or rank-3"),
        "{msg}"
    );
    assert!(try_build_plan_multi_batch(&c.op, &c.key).is_ok());
}
