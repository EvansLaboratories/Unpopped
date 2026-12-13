// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Operand major-ness of a plan-layer contraction** (union row CUDA 55): the role order of an operand says which of its
//! axes is `K`, so `[K,M]` is a column-major `[M,K]`. The plan evaluator and the kernel lift read each operand by its
//! roles; all four orders give the same product.

use unpopped::ir::{AxisRole, ContractionAxes, OpDef, reduced};
use unpopped::kernel_lift::lift_contraction_opdef;
use unpopped::oracle::kernel_eval::{KernelArg, run_kernel};
use unpopped::oracle::{TypedBuffer, evaluate};
use unpopped::plan::try_build_plan;
use unpopped_vocab::{
    ArchSku, AxisRef, CellFacts, ContractionRoles, ElementKind, OperandDesc, derive_structure_key,
};

const M: i64 = 3;
const K: i64 = 5;
const N: i64 = 4;

fn a(m: i64, k: i64) -> f64 {
    (7 * m + 3 * k - 8) as f64
}

fn b(k: i64, n: i64) -> f64 {
    (2 * k - 5 * n + 1) as f64
}

fn buf(shape: [i64; 2], f: impl Fn(i64, i64) -> f64) -> TypedBuffer {
    let bytes = (0..shape[0])
        .flat_map(|i| (0..shape[1]).map(move |j| (i, j)))
        .flat_map(|(i, j)| f(i, j).to_le_bytes())
        .collect();
    TypedBuffer::new(ElementKind::F64, shape.to_vec(), vec![shape[1], 1], bytes)
}

fn desc(t: &TypedBuffer) -> OperandDesc {
    OperandDesc::new(2, &t.shape, &t.strides, ElementKind::F64, 256)
}

/// The operands and the op for `lhs` stored `[K,M]` when `ta`, `rhs` stored `[N,K]` when `tb`.
fn case(ta: bool, tb: bool) -> (OpDef, TypedBuffer, TypedBuffer) {
    use AxisRole::{ContractedK, FreeM, FreeN};
    let lhs = if ta {
        buf([K, M], |k, m| a(m, k))
    } else {
        buf([M, K], a)
    };
    let rhs = if tb {
        buf([N, K], |n, k| b(k, n))
    } else {
        buf([K, N], b)
    };
    let order = |transposed, roles: [AxisRole; 2]| {
        let [x, y] = roles;
        if transposed { vec![y, x] } else { vec![x, y] }
    };
    let axes = ContractionAxes {
        lhs: order(ta, [FreeM, ContractedK]),
        rhs: order(tb, [ContractedK, FreeN]),
    };
    let op = OpDef::contraction("mm", &[ElementKind::F64], axes, reduced(0));
    (op, lhs, rhs)
}

fn product() -> Vec<u8> {
    (0..M)
        .flat_map(|m| (0..N).map(move |n| (0..K).map(|k| a(m, k) * b(k, n)).sum::<f64>()))
        .flat_map(f64::to_le_bytes)
        .collect()
}

const ORDERS: [(bool, bool); 4] = [(false, false), (true, false), (false, true), (true, true)];

#[test]
fn the_plan_evaluator_reads_operands_by_role() {
    for (ta, tb) in ORDERS {
        let (op, lhs, rhs) = case(ta, tb);
        let ops = vec![
            desc(&lhs),
            desc(&rhs),
            OperandDesc::new(2, &[M, N], &[N, 1], ElementKind::F64, 256),
        ];
        let mut facts = CellFacts::new();
        facts.contraction_declared = true;
        facts.weight_operand = Some(1);
        facts.contraction_roles = Some(ContractionRoles::new(
            AxisRef::new(0, usize::from(ta)),
            AxisRef::new(1, usize::from(!tb)),
            AxisRef::new(0, usize::from(!ta)),
        ));
        let key = derive_structure_key(&ops, &facts, ArchSku::Sm89);
        let key = key.unwrap_or_else(|e| panic!("{ta} {tb}: {e:?}"));
        let plan = try_build_plan(&op, &key).expect("plans");
        let got = evaluate(&plan, &ops, &[lhs, rhs], &[]).remove(0);
        assert_eq!(got.bytes, product(), "{ta} {tb}");
    }
}

#[test]
fn the_kernel_lift_reads_operands_by_role() {
    for (ta, tb) in ORDERS {
        let (op, lhs, rhs) = case(ta, tb);
        let k = lift_contraction_opdef(&op, ElementKind::F64).expect("lifts");
        let out = TypedBuffer::new(
            ElementKind::F64,
            vec![M, N],
            vec![N, 1],
            vec![0; (M * N * 8) as usize],
        );
        let extent = |v: i64| KernelArg::Int(i128::from(v));
        let mut args = vec![
            KernelArg::Buffer(lhs),
            KernelArg::Buffer(rhs),
            KernelArg::Buffer(out),
            extent(M),
            extent(N),
            extent(K),
        ];
        run_kernel(&k, &mut args).expect("runs");
        let KernelArg::Buffer(out) = &args[2] else {
            unreachable!("the output buffer")
        };
        assert_eq!(out.bytes, product(), "{ta} {tb}");
    }
}
