// SPDX-License-Identifier: MIT OR Apache-2.0
//! `try_build_plan_multi_k`: a contraction whose K is declared as several `ContractedK` axes (`lhs [M, K1, .., Kn] . rhs [K1, ..,
//! Kn, N] -> [M, N]`) plans and runs on the oracle, which sums over the product of the K extents in ascending order. The default
//! entry, `try_build_plan`, still refuses the same op by name.

use unpopped::ir::{AxisRole, ContractionAxes, OpDef, reduced};
use unpopped::oracle::{TypedBuffer, evaluate};
use unpopped::plan::{try_build_plan, try_build_plan_multi_k};
use unpopped_vocab::{
    ArchSku, AxisRef, CellFacts, ContractionRoles, ElementKind, OperandDesc, derive_structure_key,
};

const F32: ElementKind = ElementKind::F32;
const M: usize = 3;
const N: usize = 2;

fn lhs_value(m: usize, k: usize) -> f32 {
    (1 + m * 7 + k * 3) as f32 * 0.5
}
fn rhs_value(k: usize, n: usize) -> f32 {
    ((k * 5) as f32 - 6.0) * 0.25 + n as f32
}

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

/// The linear K index of the K coordinates `ks` over extents `ext`, the first axis slowest.
fn linear(ks: &[usize], ext: &[usize]) -> usize {
    ks.iter().zip(ext).fold(0, |acc, (k, e)| acc * e + k)
}

/// Run `lhs [M, K..] . rhs [K.., N]` through the multi-K entry and return `[M, N]`.
fn run(k_ext: &[usize]) -> Vec<f32> {
    let mut lhs_shape = vec![M];
    lhs_shape.extend(k_ext);
    let mut rhs_shape = k_ext.to_vec();
    rhs_shape.push(N);
    let lhs = buffer(&lhs_shape, |i| lhs_value(i[0], linear(&i[1..], k_ext)));
    let rhs = buffer(&rhs_shape, |i| {
        rhs_value(linear(&i[..k_ext.len()], k_ext), i[k_ext.len()])
    });
    let desc = |b: &TypedBuffer| OperandDesc::new(b.shape.len(), &b.shape, &b.strides, F32, 256);
    let c = OperandDesc::new(2, &[M as i64, N as i64], &[N as i64, 1], F32, 256);
    let ops = [desc(&lhs), desc(&rhs), c];
    let more: Vec<AxisRef> = (2..=k_ext.len()).map(|a| AxisRef::new(0, a)).collect();
    let mut facts = CellFacts::new();
    facts.contraction_declared = true;
    facts.weight_operand = Some(1);
    facts.contraction_roles = Some(
        ContractionRoles::new(
            AxisRef::new(0, 0),
            AxisRef::new(1, k_ext.len()),
            AxisRef::new(0, 1),
        )
        .with_k_more_axes(&more),
    );
    let key = derive_structure_key(&ops, &facts, ArchSku::Sm89).expect("a key");
    let mut l = vec![AxisRole::FreeM];
    l.extend(vec![AxisRole::ContractedK; k_ext.len()]);
    let mut r = vec![AxisRole::ContractedK; k_ext.len()];
    r.push(AxisRole::FreeN);
    let op = OpDef::contraction(
        "mm_multi_k",
        &[F32],
        ContractionAxes { lhs: l, rhs: r },
        reduced(0),
    );
    let plan = try_build_plan_multi_k(&op, &key).expect("the multi-K entry plans it");
    let out = evaluate(&plan, &ops, &[lhs, rhs], &[]).remove(0);
    out.bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn reference(k_ext: &[usize]) -> Vec<f32> {
    let k: usize = k_ext.iter().product();
    (0..M)
        .flat_map(|m| (0..N).map(move |n| (m, n)))
        .map(|(m, n)| {
            (0..k)
                .map(|kk| f64::from(lhs_value(m, kk)) * f64::from(rhs_value(kk, n)))
                .sum::<f64>() as f32
        })
        .collect()
}

#[test]
fn two_k_axes_sum_over_their_product() {
    assert_eq!(run(&[4, 5]), reference(&[4, 5]));
}

#[test]
fn three_k_axes_sum_over_their_product() {
    assert_eq!(run(&[2, 3, 2]), reference(&[2, 3, 2]));
}

#[test]
fn one_k_axis_through_the_multi_entry_is_the_plain_contraction() {
    assert_eq!(run(&[6]), reference(&[6]));
}

#[test]
fn the_default_entry_still_refuses_two_k_axes_by_name() {
    let ops = [
        OperandDesc::new(3, &[3, 4, 5], &[20, 5, 1], F32, 256),
        OperandDesc::new(3, &[4, 5, 2], &[10, 2, 1], F32, 256),
        OperandDesc::new(2, &[3, 2], &[2, 1], F32, 256),
    ];
    let mut facts = CellFacts::new();
    facts.contraction_declared = true;
    facts.weight_operand = Some(1);
    facts.contraction_roles = Some(
        ContractionRoles::new(AxisRef::new(0, 0), AxisRef::new(1, 2), AxisRef::new(0, 1))
            .with_k_more_axes(&[AxisRef::new(0, 2)]),
    );
    let key = derive_structure_key(&ops, &facts, ArchSku::Sm89).expect("a key");
    let axes = ContractionAxes {
        lhs: vec![
            AxisRole::FreeM,
            AxisRole::ContractedK,
            AxisRole::ContractedK,
        ],
        rhs: vec![
            AxisRole::ContractedK,
            AxisRole::ContractedK,
            AxisRole::FreeN,
        ],
    };
    let op = OpDef::contraction("mm2k", &[F32], axes, reduced(0));
    let msg = format!("{:?}", try_build_plan(&op, &key).expect_err("refused"));
    assert!(msg.contains("exactly one ContractedK per operand"), "{msg}");
    assert!(try_build_plan_multi_k(&op, &key).is_ok());
}
