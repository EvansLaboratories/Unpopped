// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A per-row bias on a contraction** (ROADMAP U46, per-row broadcast). A bias that varies along `M` and is constant along
//! `N` is a full `[M,N]` C whose column stride is 0: the oracle reads physical strides, so it needs no new operand form.
//! The lifted kernel takes the same bias as a rank-1 `[M]` buffer (`ContractionExtra::PerRow`).
//!
//! The reference below is written without the oracle. The shapes are `3x5 . 5x4`, so a bias read at `n`, at `m` with the
//! wrong stride, or transposed is a different number, and every bias value is distinct.

use unpopped::ir::{OpDef, input, konst, reduced};
use unpopped::kernel::check_kernel;
use unpopped::kernel_lift::{ContractionExtra, lift_contraction_opdef_with};
use unpopped::oracle::kernel_eval::{KernelArg, run_kernel};
use unpopped::oracle::{TypedBuffer, evaluate};
use unpopped::plan::try_build_plan;
use unpopped_vocab::{
    ArchSku, CellFacts, ContractionRoles, ElementKind, OperandDesc, derive_structure_key,
};

const M: i64 = 3;
const K: i64 = 5;
const N: i64 = 4;

fn buf(shape: &[i64], f: impl Fn(usize) -> f64) -> TypedBuffer {
    let n: i64 = shape.iter().product();
    let bytes = (0..n as usize).flat_map(|i| f(i).to_le_bytes()).collect();
    let strides = (0..shape.len())
        .map(|i| shape[i + 1..].iter().product())
        .collect();
    TypedBuffer::new(ElementKind::F64, shape.to_vec(), strides, bytes)
}

fn val(i: usize) -> f64 {
    [0.3, -1.7, 2.9, 0.11, -0.45, 1.3, 0.77, -2.2][i % 8] * (1.0 + (i / 8) as f64 * 0.07)
}

fn op() -> OpDef {
    OpDef::contraction_bias(
        "dc",
        &[ElementKind::F64],
        reduced(0) * konst(2.0) + input(2) * konst(0.5),
    )
}

/// The operands as descriptors: lhs, rhs, the extra input as given, out.
fn descs(extra: &TypedBuffer) -> Vec<OperandDesc> {
    let d = |tb: &TypedBuffer| {
        OperandDesc::new(
            tb.shape.len(),
            &tb.shape,
            &tb.strides,
            ElementKind::F64,
            256,
        )
    };
    let (a, b) = (buf(&[M, K], val), buf(&[K, N], |i| val(i + 3)));
    vec![
        d(&a),
        d(&b),
        d(extra),
        OperandDesc::new(2, &[M, N], &[N, 1], ElementKind::F64, 256),
    ]
}

fn key_of(
    ops: &[OperandDesc],
) -> Result<unpopped_vocab::StructureKey, unpopped_vocab::DeriveDecline> {
    let mut facts = CellFacts::new();
    facts.contraction_declared = true;
    facts.weight_operand = Some(1);
    facts.contraction_roles = Some(ContractionRoles::gemm(2, 0));
    derive_structure_key(ops, &facts, ArchSku::Sm89)
}

/// The oracle's bytes for `lhs.rhs` with `extra` as `Input(2)`.
fn oracle(extra: &TypedBuffer) -> Vec<u8> {
    let (a, b) = (buf(&[M, K], val), buf(&[K, N], |i| val(i + 3)));
    let ops = descs(extra);
    let key = key_of(&ops).expect("the key derives");
    let op = op();
    let plan = try_build_plan(&op, &key).expect("plans");
    evaluate(&plan, &ops, &[a, b, extra.clone()], &[])
        .remove(0)
        .bytes
}

/// `2 * sum_k a[m,k] b[k,n] + 0.5 * c(m, n)`, written out, `k` ascending.
fn reference(c: impl Fn(i64, i64) -> f64) -> Vec<u8> {
    let (a, b) = (
        |m: i64, k: i64| val((m * K + k) as usize),
        |k: i64, n: i64| val((k * N + n) as usize + 3),
    );
    let mut out = Vec::new();
    for m in 0..M {
        for n in 0..N {
            let mut acc = 0.0f64;
            for k in 0..K {
                acc += a(m, k) * b(k, n);
            }
            out.extend((acc * 2.0 + c(m, n) * 0.5).to_le_bytes());
        }
    }
    out
}

/// The per-row bias values: one per output row.
fn row_value(m: i64) -> f64 {
    10.0 + m as f64 * 0.37
}

/// The bias as a full `[M,N]` C with column stride 0: its bytes are the `M` row values.
fn stride_zero_c() -> TypedBuffer {
    TypedBuffer::new(
        ElementKind::F64,
        vec![M, N],
        vec![1, 0],
        (0..M).flat_map(|m| row_value(m).to_le_bytes()).collect(),
    )
}

#[test]
fn a_stride_zero_c_is_a_bias_that_varies_along_m() {
    assert_eq!(oracle(&stride_zero_c()), reference(|m, _| row_value(m)));
    // The control: the per-column bias of the same values is a different answer (M differs from N).
    let per_column = buf(&[N], |i| row_value(i as i64));
    assert_ne!(oracle(&per_column), reference(|m, _| row_value(m)));
}

#[test]
fn the_lifted_per_row_kernel_agrees_with_the_oracle() {
    let want = oracle(&stride_zero_c());
    let kernel = lift_contraction_opdef_with(&op(), ElementKind::F64, ContractionExtra::PerRow)
        .expect("the per-row contraction lifts");
    assert_eq!(check_kernel(&kernel), Ok(()));
    let (a, b) = (buf(&[M, K], val), buf(&[K, N], |i| val(i + 3)));
    let out = TypedBuffer::new(
        ElementKind::F64,
        vec![M, N],
        vec![N, 1],
        vec![0u8; want.len()],
    );
    let mut args = vec![
        KernelArg::Buffer(a),
        KernelArg::Buffer(b),
        KernelArg::Buffer(out),
        KernelArg::Buffer(buf(&[M], |i| row_value(i as i64))),
    ];
    for e in [M, N, K] {
        args.push(KernelArg::Int(i128::from(e)));
    }
    run_kernel(&kernel, &mut args).expect("the kernel runs");
    let KernelArg::Buffer(got) = &args[2] else {
        unreachable!()
    };
    assert_eq!(got.bytes, want);
    // The per-column form of the same op reads `bias[n]`: a different kernel.
    let column =
        lift_contraction_opdef_with(&op(), ElementKind::F64, ContractionExtra::Bias).unwrap();
    assert_ne!(column, kernel);
}
