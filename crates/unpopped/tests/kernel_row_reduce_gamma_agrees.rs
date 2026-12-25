// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A row reduction with a second input, a per-column weight (RMS norm's gamma), agrees between the layers** (ROADMAP
//! I5). The weight is `input(1)`, broadcast over rows (stride 0 on the row axis) and varying along the feature axis.
//! The op oracle (`evaluate` of the plan) and the lifted kernel (`run_kernel`) must give the same row, within the
//! tolerance `kernel_row_reduce_agrees.rs` documents for an `F32` epilogue that computes with a stage value.
//! The weight is read in the epilogue only (the stage reads `input(0)`), so a lift that dropped or mis-indexed the
//! second input would move every column; the controls below prove the weight is non-trivial.

use unpopped::ir::{OpDef, ReduceOp, ReduceStage, UnaryOp, input, konst, reduced};
use unpopped::kernel::check_kernel;
use unpopped::kernel_lift::lift_row_reduce_opdef;
use unpopped::oracle::kernel_eval::{KernelArg, run_kernel};
use unpopped::oracle::{TypedBuffer, evaluate};
use unpopped::plan::try_build_plan;
use unpopped_vocab::{ArchSku, ElementKind, OpCategory, OperandDesc, try_structure_key};

const F32: ElementKind = ElementKind::F32;
const ROWS: i64 = 3;
const K: i64 = 5;

fn bytes(n: usize, f: impl Fn(usize) -> f32) -> Vec<u8> {
    (0..n).flat_map(|i| f(i).to_le_bytes()).collect()
}

fn x() -> TypedBuffer {
    let b = bytes((ROWS * K) as usize, |i| {
        ((i * 7 + 3) % 11) as f32 * 0.5 - 2.0
    });
    TypedBuffer::new(F32, vec![ROWS, K], vec![K, 1], b)
}

/// One weight per column, broadcast over the rows.
fn gamma(f: impl Fn(usize) -> f32) -> TypedBuffer {
    TypedBuffer::new(F32, vec![ROWS, K], vec![0, 1], bytes(K as usize, f))
}

/// `x / sqrt(mean(x * x) + eps) * gamma`.
fn rms_norm_gamma() -> OpDef {
    OpDef::row_reduce(
        "rms_gamma",
        2,
        &[F32, F32],
        vec![ReduceStage {
            pre: (input(0) * input(0)).0,
            op: ReduceOp::Mean,
        }],
        input(0) / (reduced(0) + konst(1.0e-3)).unary(UnaryOp::Sqrt) * input(1),
    )
}

/// The oracle's row and the kernel's, for this `x` and this `gamma`.
fn both(x: &TypedBuffer, g: &TypedBuffer) -> (Vec<f32>, Vec<f32>) {
    let desc = OperandDesc::new(2, &[ROWS, K], &[K, 1], F32, 256);
    let gdesc = OperandDesc::new(2, &[ROWS, K], &[0, 1], F32, 256);
    let ops = [desc, gdesc, desc];
    let key = try_structure_key(OpCategory::Softmax, &ops, ArchSku::Sm89).expect("a key");
    let op = rms_norm_gamma();
    let plan = try_build_plan(&op, &key).expect("a row reduction with a column weight plans");
    let want = evaluate(&plan, &ops, &[x.clone(), g.clone()], &[])
        .remove(0)
        .bytes;

    let kernel = lift_row_reduce_opdef(&op, F32, 2).expect("the weighted row reduction lifts");
    assert_eq!(check_kernel(&kernel), Ok(()));
    let mut args = vec![
        KernelArg::Buffer(x.clone()),
        KernelArg::Buffer(g.clone()),
        KernelArg::Buffer(TypedBuffer::new(
            F32,
            vec![ROWS, K],
            vec![K, 1],
            vec![0xAB; want.len()],
        )),
        KernelArg::Int(i128::from(ROWS)),
        KernelArg::Int(i128::from(K)),
    ];
    run_kernel(&kernel, &mut args).expect("the kernel runs");
    let KernelArg::Buffer(got) = &args[2] else {
        unreachable!()
    };
    let f = |b: &[u8]| -> Vec<f32> {
        b.chunks(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    (f(&want), f(&got.bytes[..want.len()]))
}

fn ulps(a: f32, b: f32) -> u64 {
    let key = |v: f32| {
        let i = v.to_bits() as i32;
        i64::from(if i < 0 { i32::MIN.wrapping_sub(i) } else { i })
    };
    key(a).abs_diff(key(b))
}

#[test]
fn a_column_weight_agrees_between_the_oracle_and_the_kernel() {
    let g = gamma(|j| 0.5 + j as f32 * 0.75);
    let (want, got) = both(&x(), &g);
    assert_eq!(want.len(), got.len());
    for (w, k) in want.iter().zip(&got) {
        assert!(ulps(*w, *k) <= 2, "oracle {w} vs kernel {k}");
    }
}

#[test]
fn the_weight_is_read_per_column_not_dropped_or_shared() {
    // Control: with every weight 1 the row is the unweighted norm; with a varying weight each column moves by exactly
    // its own weight, so a lift that ignored the input, or read one weight for every column, cannot match the oracle.
    let (ones, ones_k) = both(&x(), &gamma(|_| 1.0));
    let (varied, varied_k) = both(&x(), &gamma(|j| 1.0 + j as f32));
    for (i, (v, w)) in varied_k.iter().zip(&ones_k).enumerate() {
        let col = (i as i64 % K) as f32;
        let expect = w * (1.0 + col);
        assert!(
            (v - expect).abs() <= expect.abs() * 1e-6 + 1e-6,
            "column {col}: {v} vs {expect}"
        );
    }
    assert_ne!(ones, varied, "the oracle sees the weight too");
}
