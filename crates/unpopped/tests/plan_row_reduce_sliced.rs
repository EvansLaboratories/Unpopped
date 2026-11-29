// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A sliced row-streamed `RowReduce` input** (ROADMAP E20, `docs/options-e20-strided-rowreduce.md`): a rank-2 input whose last
//! axis has stride 1 and whose row stride `ld` is not the row length `k` (`x[:, a:a+k]` of a wider matrix). The plan gate admits it
//! **only for a backend that says it spells `row * ld + j`** (`Backend::strided_row_reduce`, default off), the oracle reads it that
//! way, and the result equals the dense result of the copied slice: the same elements in the same ascending order. A transposed,
//! broadcast or flipped streamed input, and a sliced one above rank 2, stay declined, typed, whatever the backend says.

use unpopped::backend::{Backend, DtypeSupport, GeneratedKernel, LowerError};
use unpopped::ir::{OpDef, ReduceOp, ReduceStage, input, reduced};
use unpopped::oracle::{TypedBuffer, evaluate};
use unpopped::plan::{IntegerOpsGate, KernelPlan, PlanError, try_build_plan, try_build_plan_for};
use unpopped_vocab::{
    ArchSku, ElementKind, OpCategory, OperandDesc, StructureKey, TargetId, try_structure_key,
};

const F32: ElementKind = ElementKind::F32;
const ROWS: i64 = 4;
const K: i64 = 5;
const LD: i64 = 8;

/// A backend as the plan gate sees one: only the E20 opt-in differs.
struct Gate(bool);
impl IntegerOpsGate for Gate {
    fn declares_total_integer_ops(&self) -> bool {
        false
    }
    fn declares_strided_row_reduce(&self) -> bool {
        self.0
    }
}

fn sum_op() -> OpDef {
    let stage = ReduceStage {
        pre: input(0).0,
        op: ReduceOp::Sum,
    };
    OpDef::row_reduce("rr", 1, &[F32], vec![stage], reduced(0))
}

fn key_for(rows: i64, x: &[i64], strides: &[i64]) -> (StructureKey, [OperandDesc; 2]) {
    let rank = x.len();
    let xd = OperandDesc::new(rank, x, strides, F32, 256);
    let dense: Vec<i64> = (0..x.len())
        .map(|d| x[d + 1..].iter().product::<i64>())
        .collect();
    let od = OperandDesc::new(rank, x, &dense, F32, 256);
    let _ = rows;
    let ops = [xd, od];
    let key = try_structure_key(OpCategory::Softmax, &ops, ArchSku::Sm89).expect("a key");
    (key, ops)
}

/// `ROWS` rows of `LD` elements: the first `K` of each row are the slice (`10 * row + col`), the rest padding no slice reads.
fn wide() -> TypedBuffer {
    let vals: Vec<f32> = (0..ROWS * LD)
        .map(|i| {
            let (r, c) = (i / LD, i % LD);
            if c < K { (10 * r + c) as f32 } else { 1.0e6 }
        })
        .collect();
    let bytes = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    TypedBuffer::new(F32, vec![ROWS, LD], vec![LD, 1], bytes)
}

/// The same slice copied dense.
fn dense() -> TypedBuffer {
    let vals: Vec<f32> = (0..ROWS * K)
        .map(|i| (10 * (i / K) + i % K) as f32)
        .collect();
    let bytes = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    TypedBuffer::new(F32, vec![ROWS, K], vec![K, 1], bytes)
}

fn run(strides: &[i64], opted: bool, src: &TypedBuffer) -> Vec<u8> {
    let (key, ops) = key_for(ROWS, &[ROWS, K], strides);
    let op = sum_op();
    let plan = try_build_plan_for(&op, &key, &Gate(opted)).expect("the plan builds");
    evaluate(&plan, &ops, std::slice::from_ref(src), &[])
        .remove(0)
        .bytes
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks(4)
        .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

#[test]
fn the_gate_admits_a_sliced_input_only_for_a_backend_that_opts_in() {
    let (key, _) = key_for(ROWS, &[ROWS, K], &[LD, 1]);
    // the default (and a backend that does not opt in) is refused, typed, with the reason
    let err = try_build_plan(&sum_op(), &key).map(|_| ()).unwrap_err();
    assert!(
        matches!(&err, PlanError::InadmissibleOpInCell { detail } if detail.contains("must be contiguous")),
        "{err:?}"
    );
    assert!(try_build_plan_for(&sum_op(), &key, &Gate(false)).is_err());
    // the control: the backend that says it spells the row stride plans it
    try_build_plan_for(&sum_op(), &key, &Gate(true))
        .expect("an opted-in backend plans a sliced input");
}

#[test]
fn the_oracle_sums_the_slice_and_not_the_padding_and_equals_the_dense_copy() {
    let sliced = f32s(&run(&[LD, 1], true, &wide()));
    let dense = f32s(&run(&[K, 1], false, &dense()));
    assert_eq!(
        sliced, dense,
        "the sliced result is the dense result of the copied slice"
    );
    // row r sums 10r + 0..K: 5 * 10r + 10, every element of the row's output
    for (r, row) in sliced.chunks(K as usize).enumerate() {
        let want = (50 * r + 10) as f32;
        assert!(row.iter().all(|&v| v == want), "row {r}: {row:?} != {want}");
    }
}

#[test]
fn a_transposed_a_broadcast_and_a_flipped_input_stay_declined_whatever_the_backend_says() {
    let declined = |shape: &[i64], strides: &[i64]| {
        let (key, _) = key_for(ROWS, shape, strides);
        matches!(
            try_build_plan_for(&sum_op(), &key, &Gate(true)),
            Err(PlanError::InadmissibleOpInCell { .. })
        )
    };
    assert!(
        declined(&[ROWS, K], &[1, ROWS]),
        "a transposed input (the reduced axis is strided)"
    );
    assert!(
        declined(&[ROWS, K], &[0, 1]),
        "a broadcast streamed input (every row the same)"
    );
    assert!(
        declined(&[ROWS, K], &[LD, -1]),
        "a flipped input (the reduction order would change)"
    );
    assert!(
        declined(&[2, 3, K], &[3 * LD, LD, 1]),
        "a sliced input above rank 2"
    );
}

#[test]
fn a_dense_input_plans_and_evaluates_the_same_whatever_the_backend_says() {
    let a = run(&[K, 1], false, &dense());
    let b = run(&[K, 1], true, &dense());
    assert_eq!(a, b);
}

/// A real `Backend` that overrides nothing, and one that opts in: the trait default is `false`, and the gate reads it through
/// `IntegerOpsGate`.
struct Plain;
struct Spells;
macro_rules! backend {
    ($t:ty, $on:expr) => {
        impl Backend for $t {
            fn name(&self) -> &str {
                "e20-test"
            }
            fn provider(&self) -> &str {
                "unpopped-tests"
            }
            fn supports_dtype(&self, _d: ElementKind, _t: TargetId) -> DtypeSupport {
                DtypeSupport::Supported
            }
            fn strided_row_reduce(&self) -> bool {
                $on
            }
            fn lower(&self, _p: &KernelPlan<'_>) -> Result<GeneratedKernel, LowerError> {
                Ok(GeneratedKernel::new("k".into(), "/* spelled */".into()))
            }
        }
    };
}
backend!(Spells, true);

impl Backend for Plain {
    fn name(&self) -> &str {
        "e20-test"
    }
    fn provider(&self) -> &str {
        "unpopped-tests"
    }
    fn supports_dtype(&self, _d: ElementKind, _t: TargetId) -> DtypeSupport {
        DtypeSupport::Supported
    }
    fn lower(&self, _p: &KernelPlan<'_>) -> Result<GeneratedKernel, LowerError> {
        Ok(GeneratedKernel::new("k".into(), "/* spelled */".into()))
    }
}

#[test]
fn a_backend_that_overrides_nothing_is_refused_and_one_that_opts_in_is_admitted() {
    let (key, _) = key_for(ROWS, &[ROWS, K], &[LD, 1]);
    assert!(!Plain.strided_row_reduce(), "the trait default is false");
    assert!(try_build_plan_for(&sum_op(), &key, &Plain).is_err());
    try_build_plan_for(&sum_op(), &key, &Spells).expect("a backend that opts in is admitted");
}

/// An older implementor of the gate trait that knows nothing of E20 gets the default: refused.
struct OnlyInts;
impl IntegerOpsGate for OnlyInts {
    fn declares_total_integer_ops(&self) -> bool {
        false
    }
}

#[test]
fn an_implementor_of_the_gate_that_knows_nothing_of_the_opt_in_is_refused() {
    let (key, _) = key_for(ROWS, &[ROWS, K], &[LD, 1]);
    assert!(try_build_plan_for(&sum_op(), &key, &OnlyInts).is_err());
}
