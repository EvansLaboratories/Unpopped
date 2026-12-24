// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A sliced streamed input of an innermost-axis `Scan`** (ROADMAP E20, `docs/options-e20-strided-rowreduce.md`): a rank-2 input whose
//! last axis has stride 1 and whose row stride `ld` is not the row length `k` (`x[:, a:a+k]` of a wider matrix). The plan gate admits it
//! **only for a backend that says it spells `row * ld + j`** (`Backend::strided_scan`, default off, separate from the `RowReduce`
//! opt-in), and the oracle's result equals the dense scan of the copied slice.

use unpopped::backend::{Backend, DtypeSupport, GeneratedKernel, LowerError};
use unpopped::ir::{OpDef, ReduceOp};
use unpopped::oracle::{TypedBuffer, evaluate};
use unpopped::plan::{IntegerOpsGate, KernelPlan, PlanError, try_build_plan, try_build_plan_for};
use unpopped_vocab::{
    ArchSku, ElementKind, OpCategory, OperandDesc, StructureKey, TargetId, try_structure_key,
};

const F32: ElementKind = ElementKind::F32;
const ROWS: i64 = 3;
const K: i64 = 4;
const LD: i64 = 7;

struct Gate {
    row_reduce: bool,
    scan: bool,
}
impl IntegerOpsGate for Gate {
    fn declares_total_integer_ops(&self) -> bool {
        false
    }
    fn declares_strided_row_reduce(&self) -> bool {
        self.row_reduce
    }
    fn declares_strided_scan(&self) -> bool {
        self.scan
    }
}
const OPTED: Gate = Gate {
    row_reduce: false,
    scan: true,
};

fn scan(axis: u8, reverse: bool, exclusive: bool) -> OpDef {
    OpDef::scan_simple("cumsum", &[F32], ReduceOp::Sum, axis, reverse, exclusive)
}

fn key_for(x: &[i64], strides: &[i64]) -> (StructureKey, [OperandDesc; 2]) {
    let rank = x.len();
    let dense: Vec<i64> = (0..rank).map(|d| x[d + 1..].iter().product()).collect();
    let ops = [
        OperandDesc::new(rank, x, strides, F32, 256),
        OperandDesc::new(rank, x, &dense, F32, 256),
    ];
    let key = try_structure_key(OpCategory::Scan, &ops, ArchSku::Sm89).expect("a key");
    (key, ops)
}

fn buffer(width: i64) -> TypedBuffer {
    // the first K of each row are the slice; anything past it is padding no slice may read
    let bytes = (0..ROWS * width)
        .map(|i| {
            let (r, c) = (i / width, i % width);
            if c < K {
                (10 * r + c + 1) as f32
            } else {
                1.0e6
            }
        })
        .flat_map(f32::to_le_bytes)
        .collect();
    TypedBuffer::new(F32, vec![ROWS, K], vec![width, 1], bytes)
}

fn run(op: &OpDef, strides: &[i64], src: &TypedBuffer) -> Vec<u8> {
    let (key, ops) = key_for(&[ROWS, K], strides);
    let plan = try_build_plan_for(op, &key, &OPTED).expect("the plan builds");
    evaluate(&plan, &ops, std::slice::from_ref(src), &[])
        .remove(0)
        .bytes
}

fn declined(r: Result<KernelPlan<'_>, PlanError>) -> bool {
    matches!(r, Err(PlanError::InadmissibleOpInCell { .. }))
}

#[test]
fn the_gate_admits_a_sliced_scan_only_for_the_scan_opt_in() {
    let op = scan(1, false, false);
    let (key, _) = key_for(&[ROWS, K], &[LD, 1]);
    assert!(declined(try_build_plan(&op, &key)));
    let row_reduce_only = Gate {
        row_reduce: true,
        scan: false,
    };
    assert!(declined(try_build_plan_for(&op, &key, &row_reduce_only)));
    try_build_plan_for(&op, &key, &OPTED).expect("the scan opt-in plans it");
}

#[test]
fn the_oracle_scans_the_slice_and_equals_the_dense_copy() {
    for (reverse, exclusive) in [(false, false), (true, false), (false, true), (true, true)] {
        let op = scan(1, reverse, exclusive);
        assert_eq!(
            run(&op, &[LD, 1], &buffer(LD)),
            run(&op, &[K, 1], &buffer(K)),
            "reverse {reverse}, exclusive {exclusive}"
        );
    }
    // the values themselves, so two equally misaddressed runs cannot agree: the last row of an inclusive forward sum
    let out = run(&scan(1, false, false), &[LD, 1], &buffer(LD));
    let last: Vec<f32> = out[out.len() - 16..]
        .chunks(4)
        .map(|w| f32::from_le_bytes(w.try_into().expect("four bytes")))
        .collect();
    assert_eq!(last, [21.0, 43.0, 66.0, 90.0]);
}

#[test]
fn other_layouts_stay_declined_whatever_the_backend_says() {
    let op = scan(1, false, false);
    for (what, shape, strides) in [
        ("transposed", vec![ROWS, K], vec![1, ROWS]),
        ("broadcast", vec![ROWS, K], vec![0, 1]),
        ("flipped", vec![ROWS, K], vec![LD, -1]),
        (
            "sliced above rank 2",
            vec![2, ROWS, K],
            vec![ROWS * LD, LD, 1],
        ),
    ] {
        let axis = (shape.len() - 1) as u8;
        let op = scan(axis, false, false);
        let (key, _) = key_for(&shape, &strides);
        assert!(declined(try_build_plan_for(&op, &key, &OPTED)), "{what}");
    }
    // a scan off the innermost axis keeps requiring a dense input
    let outer = scan(0, false, false);
    let (key, _) = key_for(&[ROWS, K], &[LD, 1]);
    assert!(declined(try_build_plan_for(&outer, &key, &OPTED)));
    let (dense, _) = key_for(&[ROWS, K], &[K, 1]);
    try_build_plan_for(&op, &dense, &OPTED).expect("the dense control plans");
}

struct B(bool);
impl Backend for B {
    fn name(&self) -> &str {
        "b"
    }
    fn provider(&self) -> &str {
        "b"
    }
    fn supports_dtype(&self, _d: ElementKind, _t: TargetId) -> DtypeSupport {
        DtypeSupport::Supported
    }
    fn strided_scan(&self) -> bool {
        self.0
    }
    fn lower(&self, _p: &KernelPlan<'_>) -> Result<GeneratedKernel, LowerError> {
        unimplemented!("never lowered here")
    }
}

#[test]
fn a_backend_is_asked_through_its_trait_method() {
    let op = scan(1, false, false);
    let (key, _) = key_for(&[ROWS, K], &[LD, 1]);
    assert!(declined(try_build_plan_for(&op, &key, &B(false))));
    try_build_plan_for(&op, &key, &B(true)).expect("an opted-in backend plans it");
}
