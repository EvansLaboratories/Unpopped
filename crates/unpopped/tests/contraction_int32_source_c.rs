// SPDX-License-Identifier: MIT OR Apache-2.0
//! A source `C` on an integer-policy contraction (CUTLASS 31, CUDA 44): `D = A.B + C` with `A`, `B` of `I8` and an `I32`
//! accumulator, `C` and `D` both `I32`. `C` is an ordinary `[M, N]` extra input, `Input(2)`, named by no role hint, no key
//! coordinate and no `OpAttrs` field; the epilogue is `Reduced(0) + Input(2)`. `Int32` wraps the sum to 32 bits;
//! `Int32Sat` clamps it into the `i32` range. The expected values are written out below without the oracle: every `C` cell
//! is distinct, so a read at `[n]`, `[m]` or the wrong stride is a different number, and two cells sit at the `i32` edge so
//! the wrap and the clamp differ.

use unpopped::ir::{AccumSpec, OpDef, input, reduced};
use unpopped::oracle::{TypedBuffer, evaluate};
use unpopped::plan::{ContractionDecline, PlanError, try_build_plan};
use unpopped_vocab::{
    ArchSku, CellFacts, ContractionRoles, ElementKind as E, OperandDesc, derive_structure_key,
};

const M: usize = 2;
const K: usize = 4;
const N: usize = 3;

fn a(m: usize, k: usize) -> i8 {
    [1, -2, 3, 127, -128, 5, -6, 7][(m * K + k) % 8]
}

fn b(k: usize, n: usize) -> i8 {
    [4, -5, 6, -128, 127, 9, 2, -3][(k * N + n) % 8]
}

/// The `[M, N]` addend: distinct per cell, two cells at the `i32` edge.
fn c(m: usize, n: usize) -> i32 {
    match (m, n) {
        (0, 2) => i32::MAX,
        (1, 0) => i32::MIN,
        _ => 1000 + (m * N + n) as i32 * 37,
    }
}

fn dot(m: usize, n: usize) -> i64 {
    (0..K)
        .map(|k| i64::from(a(m, k)) * i64::from(b(k, n)))
        .sum()
}

/// The source `C` buffer: the `[N]` row `c(0, n)`, or the `[M, N]` matrix.
fn c_buffer(rank1: bool, c: &dyn Fn(usize, usize) -> i32) -> TypedBuffer {
    if rank1 {
        TypedBuffer::new(
            E::I32,
            vec![N as i64],
            vec![1],
            (0..N).flat_map(|n| c(0, n).to_le_bytes()).collect(),
        )
    } else {
        TypedBuffer::new(
            E::I32,
            vec![M as i64, N as i64],
            vec![N as i64, 1],
            (0..M * N)
                .flat_map(|i| c(i / N, i % N).to_le_bytes())
                .collect(),
        )
    }
}

/// The four operand descriptions: `A`, `B`, the source `C` and `D`.
fn operands(c_dtype: E, rank1: bool) -> [OperandDesc; 4] {
    let (m, k, n) = (M as i64, K as i64, N as i64);
    [
        OperandDesc::new(2, &[m, k], &[k, 1], E::I8, 256),
        OperandDesc::new(2, &[k, n], &[n, 1], E::I8, 256),
        if rank1 {
            OperandDesc::new(1, &[n], &[1], c_dtype, 256)
        } else {
            OperandDesc::new(2, &[m, n], &[n, 1], c_dtype, 256)
        },
        OperandDesc::new(2, &[m, n], &[n, 1], E::I32, 256),
    ]
}

fn cell(accum: AccumSpec, c_dtype: E, epilogue: unpopped::ir::Expr) -> Result<Vec<i32>, PlanError> {
    cell_with(accum, c_dtype, epilogue, false)
}

/// `rank1`: `C` is the `[N]` row `c(0, n)` instead of the `[M, N]` matrix.
fn cell_with(
    accum: AccumSpec,
    c_dtype: E,
    epilogue: unpopped::ir::Expr,
    rank1: bool,
) -> Result<Vec<i32>, PlanError> {
    cell_over(accum, c_dtype, epilogue, (rank1, &c))
}

/// [`cell_with`] over the addend `c_at(m, n)` (`rank1` as there).
fn cell_over(
    accum: AccumSpec,
    c_dtype: E,
    epilogue: unpopped::ir::Expr,
    (rank1, c_at): (bool, &dyn Fn(usize, usize) -> i32),
) -> Result<Vec<i32>, PlanError> {
    let lhs = TypedBuffer::new(
        E::I8,
        vec![M as i64, K as i64],
        vec![K as i64, 1],
        (0..M * K).map(|i| a(i / K, i % K) as u8).collect(),
    );
    let rhs = TypedBuffer::new(
        E::I8,
        vec![K as i64, N as i64],
        vec![N as i64, 1],
        (0..K * N).map(|i| b(i / N, i % N) as u8).collect(),
    );
    let cb = c_buffer(rank1, c_at);
    let ops = operands(c_dtype, rank1);
    let mut facts = CellFacts::new();
    facts.contraction_declared = true;
    facts.weight_operand = Some(1);
    facts.contraction_roles = Some(ContractionRoles::gemm(2, 0));
    facts.accumulator = Some(E::I32);
    let mut op =
        OpDef::contraction_bias("mm_c", &[E::I8, E::I8, c_dtype], epilogue).with_accum(accum);
    op.out_dtype = Some(E::I32);
    let key = derive_structure_key(&ops, &facts, ArchSku::Sm89).expect("a key");
    let plan = try_build_plan(&op, &key)?;
    let out = evaluate(&plan, &ops, &[lhs, rhs, cb], &[]).remove(0);
    assert_eq!(out.dtype, E::I32, "D is stored as i32");
    Ok(out
        .bytes
        .chunks(4)
        .map(|w| i32::from_le_bytes(w.try_into().unwrap()))
        .collect())
}

fn reference(f: impl Fn(i64, i64) -> i32) -> Vec<i32> {
    (0..M)
        .flat_map(|m| (0..N).map(move |n| (m, n)))
        .map(|(m, n)| f(dot(m, n), i64::from(c(m, n))))
        .collect()
}

#[test]
fn int32_adds_the_source_c_at_its_own_cell_and_wraps() {
    let got = cell(AccumSpec::Int32, E::I32, reduced(0) + input(2)).expect("plans");
    assert_eq!(got, reference(|d, c| (d + c) as i32));
    // the control: the edge cells really wrap (a clamp would give i32::MAX and i32::MIN)
    assert_ne!(got[2], i32::MAX);
    assert_eq!(got[2], i32::MAX.wrapping_add(dot(0, 2) as i32));
    // and the same cell with no C is only the dot product, so the addend moved the value
    let plain = cell(AccumSpec::Int32, E::I32, reduced(0)).expect("plans");
    assert_eq!(plain, reference(|d, _| d as i32));
    assert_ne!(plain, got);
}

#[test]
fn int32_sat_clamps_the_sum_with_c() {
    let got = cell(
        AccumSpec::Int32Sat { k_step: 2 },
        E::I32,
        reduced(0) + input(2),
    )
    .expect("plans");
    let clamp = |x: i64| x.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
    assert_eq!(got, reference(|d, c| clamp(d + c)));
    // the two edge cells sit at the clamp, which differs from the wrapped value
    assert_eq!(dot(0, 2) > 0, got[2] == i32::MAX);
    assert_eq!(dot(1, 0) < 0, got[3] == i32::MIN);
}

#[test]
fn a_source_c_that_is_not_i32_or_not_an_added_input_is_a_typed_decline() {
    let declined = |r: Result<Vec<i32>, PlanError>, needle: &str| match r {
        Err(PlanError::UnservableContraction(ContractionDecline::IntegerPolicyMismatch {
            detail,
        })) => assert!(detail.contains(needle), "{detail}"),
        other => panic!("expected a decline mentioning {needle:?}, got {other:?}"),
    };
    declined(
        cell(AccumSpec::Int32, E::F32, reduced(0) + input(2)),
        "source C must be I32",
    );
    declined(
        cell(AccumSpec::Int32, E::I32, reduced(0) * input(2)),
        "Reduced(0) + Input(i)",
    );
    declined(
        cell(AccumSpec::Int32, E::I32, input(2) + reduced(0)),
        "Reduced(0) + Input(i)",
    );
}

/// A rank-1 `C` is the `[N]` row broadcast down the rows: `D[m, n] = dot(m, n) + C[n]`.
#[test]
fn a_rank_one_source_c_is_added_along_the_columns() {
    let got = cell_with(AccumSpec::Int32, E::I32, reduced(0) + input(2), true).expect("plans");
    assert_eq!(
        got,
        reference_with(|d, _, n| (d + i64::from(c(0, n))) as i32)
    );
    // the control: the rows differ in the dot product, and a full-matrix read would give another number
    assert_ne!(
        got,
        cell(AccumSpec::Int32, E::I32, reduced(0) + input(2)).expect("plans")
    );
}

fn reference_with(f: impl Fn(i64, i64, usize) -> i32) -> Vec<i32> {
    (0..M)
        .flat_map(|m| (0..N).map(move |n| (m, n)))
        .map(|(m, n)| f(dot(m, n), i64::from(c(m, n)), n))
        .collect()
}

/// The source `C` is an extra input past `A` and `B` and inside the operand list: `Input(0)`, `Input(1)` and `Input(3)` (one
/// past the three inputs), and a sum that does not begin with `Reduced(0)`, are each refused in the epilogue rule's words.
#[test]
fn the_source_c_must_be_an_extra_input_added_to_the_reduction() {
    let words = "Reduced(0) + Input(i)";
    for (what, e) in [
        ("Input(0)", reduced(0) + input(0)),
        ("Input(1)", reduced(0) + input(1)),
        ("Input(3), one past the inputs", reduced(0) + input(3)),
        ("a C added to itself", input(2) + input(2)),
    ] {
        match cell(AccumSpec::Int32, E::I32, e) {
            Err(PlanError::UnservableContraction(ContractionDecline::IntegerPolicyMismatch {
                detail,
            })) => assert!(detail.contains(words), "{what}: {detail}"),
            other => panic!("{what}: expected the epilogue decline, got {other:?}"),
        }
    }
}

/// An addend whose only edge cell is the positive one: `C[1, 1] = i32::MAX` beside a positive dot product (1335).
fn c_high(m: usize, n: usize) -> i32 {
    if (m, n) == (1, 1) {
        i32::MAX
    } else {
        1000 + (m * N + n) as i32 * 37
    }
}

#[test]
fn a_sum_past_the_top_of_i32_clamps_for_the_saturating_policy_and_wraps_for_the_other() {
    assert!(dot(1, 1) > 0, "the cell must overflow upward");
    let sat = cell_over(
        AccumSpec::Int32Sat { k_step: 2 },
        E::I32,
        reduced(0) + input(2),
        (false, &c_high),
    )
    .expect("plans");
    let clamp = |x: i64| x.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
    assert_eq!(sat[N + 1], i32::MAX, "clamped at the top");
    assert_eq!(
        sat,
        reference_with(|d, c, _| clamp(d + c))
            .into_iter()
            .enumerate()
            .map(|(i, _)| {
                let (m, n) = (i / N, i % N);
                clamp(dot(m, n) + i64::from(c_high(m, n)))
            })
            .collect::<Vec<_>>()
    );
    let wrap = cell_over(
        AccumSpec::Int32,
        E::I32,
        reduced(0) + input(2),
        (false, &c_high),
    )
    .expect("plans");
    assert_eq!(
        wrap[N + 1],
        i32::MAX.wrapping_add(dot(1, 1) as i32),
        "wrapped past the top"
    );
    assert_ne!(wrap[N + 1], i32::MAX);
}

#[test]
fn only_an_i32_source_c_is_taken_and_only_beside_reduced_zero() {
    let declined = |r: Result<Vec<i32>, PlanError>, needle: &str, what: &str| match r {
        Err(PlanError::UnservableContraction(ContractionDecline::IntegerPolicyMismatch {
            detail,
        })) => assert!(detail.contains(needle), "{what}: {detail}"),
        other => panic!("{what}: expected a decline mentioning {needle:?}, got {other:?}"),
    };
    // every other width and signedness of an integer C is refused by name, not just a float
    for dtype in [E::I8, E::U8, E::I16, E::U32, E::I64] {
        declined(
            cell(AccumSpec::Int32, dtype, reduced(0) + input(2)),
            "source C must be I32",
            &format!("{dtype:?}"),
        );
    }
    // the sum is with the first reduction's value, not another
    declined(
        cell(AccumSpec::Int32, E::I32, reduced(1) + input(2)),
        "Reduced(0) + Input(i)",
        "Reduced(1)",
    );
}
