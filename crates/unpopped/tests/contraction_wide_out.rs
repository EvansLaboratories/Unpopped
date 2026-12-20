// SPDX-License-Identifier: MIT OR Apache-2.0
//! `try_build_plan_wide_out`: a float contraction whose `out_dtype` is `F32` (or `F64`) while its operands are `F16` or `Bf16`
//! plans and runs on the oracle, which stores the epilogue in the output dtype. The default entry, `try_build_plan`, still
//! refuses such an `out_dtype` on a float contraction.

use unpopped::ir::{ContractionAxes, OpDef, reduced};
use unpopped::oracle::{TypedBuffer, evaluate};
use unpopped::plan::{ContractionDecline, PlanError, try_build_plan, try_build_plan_wide_out};
use unpopped_vocab::{
    ArchSku, CellFacts, ContractionRoles, ElementKind, OperandDesc, derive_structure_key,
};

const M: usize = 2;
const K: usize = 3;
const N: usize = 2;

fn half_bits(kind: ElementKind, x: f32) -> [u8; 2] {
    match kind {
        ElementKind::F16 => half::f16::from_f32(x).to_le_bytes(),
        _ => half::bf16::from_f32(x).to_le_bytes(),
    }
}

fn half_value(kind: ElementKind, x: f32) -> f64 {
    match kind {
        ElementKind::F16 => f64::from(half::f16::from_f32(x)),
        _ => f64::from(half::bf16::from_f32(x)),
    }
}

fn a_val(m: usize, k: usize) -> f32 {
    0.1 * (1 + m * 3 + k) as f32
}
fn b_val(k: usize, n: usize) -> f32 {
    0.3 * (k as f32 + 1.0) - 0.2 * n as f32
}

struct Cell {
    ops: [OperandDesc; 3],
    inputs: [TypedBuffer; 2],
    op: OpDef,
    key: unpopped_vocab::StructureKey,
}

fn cell(dt: ElementKind, out: ElementKind) -> Cell {
    let bytes = |f: &dyn Fn(usize, usize) -> f32, r: usize, c: usize| {
        let mut v = Vec::new();
        for i in 0..r {
            for j in 0..c {
                v.extend(half_bits(dt, f(i, j)));
            }
        }
        v
    };
    let lhs = TypedBuffer::new(
        dt,
        vec![M as i64, K as i64],
        vec![K as i64, 1],
        bytes(&a_val, M, K),
    );
    let rhs = TypedBuffer::new(
        dt,
        vec![K as i64, N as i64],
        vec![N as i64, 1],
        bytes(&b_val, K, N),
    );
    let ops = [
        OperandDesc::new(2, &[M as i64, K as i64], &[K as i64, 1], dt, 256),
        OperandDesc::new(2, &[K as i64, N as i64], &[N as i64, 1], dt, 256),
        OperandDesc::new(2, &[M as i64, N as i64], &[N as i64, 1], out, 256),
    ];
    let mut facts = CellFacts::new();
    facts.contraction_declared = true;
    facts.weight_operand = Some(1);
    facts.contraction_roles = Some(ContractionRoles::gemm(2, 0));
    facts.accumulator = Some(out);
    let key = derive_structure_key(&ops, &facts, ArchSku::Sm89).expect("a key");
    let mut op = OpDef::contraction("mm_wide", &[dt], ContractionAxes::matmul(), reduced(0));
    op.out_dtype = Some(out);
    Cell {
        ops,
        inputs: [lhs, rhs],
        op,
        key,
    }
}

fn run(dt: ElementKind, out: ElementKind) -> Vec<f64> {
    let c = cell(dt, out);
    let plan = try_build_plan_wide_out(&c.op, &c.key).expect("the wide-out entry plans it");
    let r = evaluate(&plan, &c.ops, &c.inputs, &[]).remove(0);
    assert_eq!(r.dtype, out, "the result is stored in the output dtype");
    match out {
        ElementKind::F32 => r
            .bytes
            .chunks(4)
            .map(|b| f64::from(f32::from_le_bytes(b.try_into().unwrap())))
            .collect(),
        _ => r
            .bytes
            .chunks(8)
            .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
            .collect(),
    }
}

fn reference(dt: ElementKind) -> Vec<f64> {
    (0..M)
        .flat_map(|m| (0..N).map(move |n| (m, n)))
        .map(|(m, n)| {
            (0..K)
                .map(|k| half_value(dt, a_val(m, k)) * half_value(dt, b_val(k, n)))
                .sum::<f64>()
        })
        .collect()
}

fn close(got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= tol * w.abs().max(1.0), "{g} vs {w}");
    }
}

#[test]
fn f16_operands_store_an_f32_result() {
    close(
        &run(ElementKind::F16, ElementKind::F32),
        &reference(ElementKind::F16),
        1e-6,
    );
}

#[test]
fn bf16_operands_store_an_f32_result() {
    close(
        &run(ElementKind::Bf16, ElementKind::F32),
        &reference(ElementKind::Bf16),
        1e-6,
    );
}

#[test]
fn f16_operands_store_an_f64_result() {
    close(
        &run(ElementKind::F16, ElementKind::F64),
        &reference(ElementKind::F16),
        1e-12,
    );
}

#[test]
fn the_default_entry_still_refuses_a_wide_out_dtype() {
    let c = cell(ElementKind::F16, ElementKind::F32);
    let refused = std::panic::catch_unwind(|| try_build_plan(&c.op, &c.key).map(|_| ()));
    assert!(
        refused.is_err(),
        "the default entry admits a wide out_dtype"
    );
    assert!(try_build_plan_wide_out(&c.op, &c.key).is_ok());
}

#[test]
fn a_cell_that_does_not_fit_declines_by_name() {
    // the key carries an F16 output while the op says F32
    let mut c = cell(ElementKind::F16, ElementKind::F32);
    let mut facts = CellFacts::new();
    facts.contraction_declared = true;
    facts.weight_operand = Some(1);
    facts.contraction_roles = Some(ContractionRoles::gemm(2, 0));
    facts.accumulator = Some(ElementKind::F16);
    c.ops[2] = OperandDesc::new(2, &[2, 2], &[2, 1], ElementKind::F16, 256);
    c.key = derive_structure_key(&c.ops, &facts, ArchSku::Sm89).expect("a key");
    assert!(matches!(
        try_build_plan_wide_out(&c.op, &c.key),
        Err(PlanError::UnservableContraction(
            ContractionDecline::WideOutMismatch { .. }
        ))
    ));
    // an output narrower than the operand
    let mut n = cell(ElementKind::F32, ElementKind::F32);
    n.op.out_dtype = Some(ElementKind::F16);
    assert!(matches!(
        try_build_plan_wide_out(&n.op, &n.key),
        Err(PlanError::UnservableContraction(
            ContractionDecline::WideOutMismatch { .. }
        ))
    ));
}
