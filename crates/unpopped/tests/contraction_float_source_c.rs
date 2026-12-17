// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A float source C of another dtype than D** (CUTLASS 31, CUDA 44; board 521 B). C is an ordinary `[M,N]` extra
//! input: no role hint, no key coordinate, no `OpAttrs` field. `D = 2 * (A.B) + 0.5 * C` with `A`, `B`, `D` `F32` and
//! `C` `F16`, `BF16` or `F64`: the oracle reads C in its own dtype and the epilogue runs in the plan's compute dtype.
//! The reference is written without the oracle, from the decoded C values (`half` is an independent codec).

use half::{bf16, f16};
use unpopped::ir::{OpDef, input, konst, reduced};
use unpopped::kernel::check_kernel;
use unpopped::kernel_lift::{ContractionExtra, lift_contraction_opdef_with_c};
use unpopped::oracle::kernel_eval::{KernelArg, run_kernel};
use unpopped::oracle::{TypedBuffer, evaluate};
use unpopped::plan::try_build_plan;
use unpopped_vocab::{
    ArchSku, CellFacts, ContractionRoles, ElementKind, OperandDesc, derive_structure_key,
};

const M: i64 = 3;
const K: i64 = 5;
const N: i64 = 4;

fn val(i: usize) -> f64 {
    [0.3, -1.7, 2.9, 0.11, -0.45, 1.3, 0.77, -2.2][i % 8] * (1.0 + (i / 8) as f64 * 0.07)
}

fn f32buf(shape: &[i64], f: impl Fn(usize) -> f64) -> TypedBuffer {
    let n: i64 = shape.iter().product();
    let bytes = (0..n as usize)
        .flat_map(|i| (f(i) as f32).to_le_bytes())
        .collect();
    TypedBuffer::new(ElementKind::F32, shape.to_vec(), vec![shape[1], 1], bytes)
}

/// C's `[M,N]` values as stored in `kind`, with the value the codec decodes each back to.
fn c_buf(kind: ElementKind) -> (TypedBuffer, Vec<f64>) {
    let raw = |i: usize| 10.0 + i as f64 * 0.37;
    let n = (M * N) as usize;
    let (bytes, dec): (Vec<u8>, Vec<f64>) = match kind {
        ElementKind::F16 => (
            (0..n)
                .flat_map(|i| f16::from_f64(raw(i)).to_le_bytes())
                .collect(),
            (0..n).map(|i| f16::from_f64(raw(i)).to_f64()).collect(),
        ),
        ElementKind::Bf16 => (
            (0..n)
                .flat_map(|i| bf16::from_f64(raw(i)).to_le_bytes())
                .collect(),
            (0..n).map(|i| bf16::from_f64(raw(i)).to_f64()).collect(),
        ),
        ElementKind::F64 => (
            (0..n).flat_map(|i| raw(i).to_le_bytes()).collect(),
            (0..n).map(raw).collect(),
        ),
        _ => unreachable!(),
    };
    (TypedBuffer::new(kind, vec![M, N], vec![N, 1], bytes), dec)
}

fn op() -> OpDef {
    OpDef::contraction_bias(
        "fc",
        &[ElementKind::F32],
        reduced(0) * konst(2.0) + input(2) * konst(0.5),
    )
}

fn oracle(c: &TypedBuffer) -> Vec<u8> {
    let (a, b) = (f32buf(&[M, K], val), f32buf(&[K, N], |i| val(i + 3)));
    let d = |tb: &TypedBuffer, kind| {
        OperandDesc::new(tb.shape.len(), &tb.shape, &tb.strides, kind, 256)
    };
    let ops = vec![
        d(&a, ElementKind::F32),
        d(&b, ElementKind::F32),
        d(c, c.dtype),
        OperandDesc::new(2, &[M, N], &[N, 1], ElementKind::F32, 256),
    ];
    let mut facts = CellFacts::new();
    facts.contraction_declared = true;
    facts.weight_operand = Some(1);
    facts.contraction_roles = Some(ContractionRoles::gemm(2, 0));
    let key = derive_structure_key(&ops, &facts, ArchSku::Sm89).expect("the key derives");
    let op = op();
    let plan = try_build_plan(&op, &key).expect("plans");
    evaluate(&plan, &ops, &[a, b, c.clone()], &[])
        .remove(0)
        .bytes
}

/// `2 * sum_k a b + 0.5 * c`, f32 operands widened to f64, the result rounded to f32.
fn reference(c: &[f64]) -> Vec<u8> {
    let (a, b) = (
        |m: i64, k: i64| f64::from(val((m * K + k) as usize) as f32),
        |k: i64, n: i64| f64::from(val((k * N + n) as usize + 3) as f32),
    );
    let mut out = Vec::new();
    for m in 0..M {
        for n in 0..N {
            let acc: f64 = (0..K).map(|k| a(m, k) * b(k, n)).sum();
            out.extend(((acc * 2.0 + c[(m * N + n) as usize] * 0.5) as f32).to_le_bytes());
        }
    }
    out
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn a_float_c_of_another_dtype_is_read_in_its_own_dtype() {
    for kind in [ElementKind::F16, ElementKind::Bf16, ElementKind::F64] {
        let (c, dec) = c_buf(kind);
        let (got, want) = (f32s(&oracle(&c)), f32s(&reference(&dec)));
        for (g, w) in got.iter().zip(&want) {
            assert!(
                (g - w).abs() <= 1e-4 * w.abs().max(1.0),
                "{kind:?}: {g} vs {w}"
            );
        }
    }
}

#[test]
fn the_lifted_kernel_agrees_with_the_oracle_for_each_c_dtype() {
    for kind in [ElementKind::F16, ElementKind::Bf16, ElementKind::F64] {
        let (c, _) = c_buf(kind);
        let want = oracle(&c);
        let kernel =
            lift_contraction_opdef_with_c(&op(), ElementKind::F32, ContractionExtra::FullC, kind)
                .expect("the source-C contraction lifts");
        assert_eq!(check_kernel(&kernel), Ok(()), "{kind:?}");
        let (a, b) = (f32buf(&[M, K], val), f32buf(&[K, N], |i| val(i + 3)));
        let out = TypedBuffer::new(
            ElementKind::F32,
            vec![M, N],
            vec![N, 1],
            vec![0u8; want.len()],
        );
        let mut args = vec![
            KernelArg::Buffer(a),
            KernelArg::Buffer(b),
            KernelArg::Buffer(out),
            KernelArg::Buffer(c),
        ];
        for e in [M, N, K] {
            args.push(KernelArg::Int(i128::from(e)));
        }
        run_kernel(&kernel, &mut args).expect("the kernel runs");
        let KernelArg::Buffer(got) = &args[2] else {
            unreachable!()
        };
        // a fused epilogue lifts in tolerance mode (`docs/ir-kernel-layer.md` 7.1): a few ulps at f32
        for (g, w) in f32s(&got.bytes).iter().zip(f32s(&want)) {
            assert!(
                (g - w).abs() <= 4.0 * f32::EPSILON * w.abs().max(1.0),
                "{kind:?}: {g} vs {w}"
            );
        }
    }
}

#[test]
fn a_c_of_the_compute_dtype_lifts_to_the_kernel_it_always_did() {
    let (op, f32k) = (op(), ElementKind::F32);
    assert!(
        lift_contraction_opdef_with_c(&op, f32k, ContractionExtra::FullC, f32k).is_ok(),
        "an F32 C on an F32 contraction lifts"
    );
    assert_eq!(
        lift_contraction_opdef_with_c(&op, f32k, ContractionExtra::FullC, f32k),
        unpopped::kernel_lift::lift_contraction_opdef_with(&op, f32k, ContractionExtra::FullC)
    );
    assert!(
        lift_contraction_opdef_with_c(&op, f32k, ContractionExtra::FullC, ElementKind::I32)
            .is_err()
    );
}

/// How many conversions a lifted kernel holds: one more where a C of another dtype is widened to the compute dtype.
fn casts(k: &unpopped::kernel::KernelFn) -> usize {
    format!("{k:?}").matches("Cast(").count()
}

#[test]
fn a_c_of_the_compute_dtype_is_not_converted_and_one_of_another_dtype_is_once() {
    // `lift_contraction_opdef_with` calls the `_with_c` function with the compute dtype, so comparing the two kernels compares
    // the function with itself: the conversion has to be counted
    let (op, f32k) = (op(), ElementKind::F32);
    let lift =
        |c| lift_contraction_opdef_with_c(&op, f32k, ContractionExtra::FullC, c).expect("lifts");
    let same = casts(&lift(f32k));
    for other in [ElementKind::F16, ElementKind::Bf16, ElementKind::F64] {
        assert_eq!(casts(&lift(other)), same + 1, "{other:?}");
    }
}
