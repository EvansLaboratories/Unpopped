// SPDX-License-Identifier: MIT OR Apache-2.0
//! Section of the plan gate; split from `plan.rs` (ROADMAP U30). Paths unchanged.

use super::*;

/// `true` if a contraction epilogue references only admissible leaves: `Reduced(0)`
/// (the K-sum), constants, and — when `n_inputs > 2` — the fused bias `Input(i)`
/// for `2 <= i < n_inputs` (a per-column `[N]` bias broadcast over the M rows).
/// Never `Input(0)`/`Input(1)` (lhs/rhs are consumed by the contraction, not the
/// epilogue), `Param`, another reduced stage, or `Coord`. For `n_inputs == 2` no
/// `Input` is admitted, so this is byte-identical to the plain-contraction
/// "Reduced(0) only" rule.
pub(super) fn contraction_epilogue_admissible(e: &crate::ir::ScalarExpr, n_inputs: u8) -> bool {
    use crate::ir::ScalarExpr as E;
    match e {
        E::Reduced(0) | E::Const(_) => true,
        // A fused bias leaf: Input(i), 2 <= i < n_inputs.
        E::Input(i) => *i >= 2 && *i < n_inputs,
        // Coord rejects here too: a contraction epilogue iterates the (m, n)
        // output space, not an elementwise cell's — Coord's v1 semantics are
        // Elementwise-only (`check_coord_admissibility` fires first with the
        // targeted message; this arm keeps the predicate honest regardless).
        E::Param(_)
        | E::Reduced(_)
        | E::Coord(_)
        | E::CoordInt(..)
        | E::ConstInt(..)
        | E::Local(_)
        | E::Exec(_) => false,
        E::Unary(_, x) => contraction_epilogue_admissible(x, n_inputs),
        E::Cast(x, _)
        | E::Bitcast(x, _)
        | E::Qualified(x, _)
        | E::Extract(x, _)
        | E::Field(x, _)
        | E::BitcastPacked(x, ..) => contraction_epilogue_admissible(x, n_inputs),
        E::Pack(xs) | E::Aggregate(xs) | E::ExternPure { args: xs, .. } => xs
            .iter()
            .all(|x| contraction_epilogue_admissible(x, n_inputs)),
        E::Add(a, b) | E::Sub(a, b) | E::Mul(a, b) | E::Div(a, b) | E::Binary(_, a, b) => {
            contraction_epilogue_admissible(a, n_inputs)
                && contraction_epilogue_admissible(b, n_inputs)
        }
        E::Select(c, a, b) | E::Fma(c, a, b) | E::IntOp3(_, c, a, b) => {
            contraction_epilogue_admissible(c, n_inputs)
                && contraction_epilogue_admissible(a, n_inputs)
                && contraction_epilogue_admissible(b, n_inputs)
        }
    }
}

/// Validate that a [`crate::ir::ContractionAxes`] role assignment is legal for
/// operands of the given ranks: the role vector must match the operand's rank,
/// each side must carry exactly the free role it's allowed to produce (`lhs` ⇒
/// one `FreeM`, no `FreeN`; `rhs` ⇒ one `FreeN`, no `FreeM`), exactly one
/// `ContractedK` per operand (multi-K-group contraction is deferred past v1),
/// and `lhs`/`rhs` must agree on how many `Batch` axes they carry. A pure
/// predicate over roles only — it does not look at concrete extents/strides.
/// Consulted by [`build_plan`]'s `Access::Contraction` arm.
#[cfg(test)]
pub(crate) fn validate_contraction_roles(
    axes: &crate::ir::ContractionAxes,
    lhs_rank: usize,
    rhs_rank: usize,
) -> Result<(), String> {
    validate_contraction_roles_with(axes, lhs_rank, rhs_rank, RoleScope::default())
}

/// Each side carries exactly the free role it may produce: `lhs` one `FreeM` and no `FreeN`, `rhs` one `FreeN` and no `FreeM`.
fn check_free_roles(axes: &crate::ir::ContractionAxes) -> Result<(), String> {
    use crate::ir::AxisRole::{FreeM, FreeN};
    let count =
        |v: &[crate::ir::AxisRole], r: crate::ir::AxisRole| v.iter().filter(|&&x| x == r).count();
    if count(&axes.lhs, FreeM) != 1 {
        return Err("lhs must have exactly one FreeM".into());
    }
    if count(&axes.lhs, FreeN) != 0 {
        return Err("lhs must not carry FreeN".into());
    }
    if count(&axes.rhs, FreeN) != 1 {
        return Err("rhs must have exactly one FreeN".into());
    }
    if count(&axes.rhs, FreeM) != 0 {
        return Err("rhs must not carry FreeM".into());
    }
    Ok(())
}

/// Which role sets a plan entry admits beyond one `ContractedK` and at most one `Batch` per operand. The default admits neither.
#[derive(Clone, Copy, Default)]
pub(super) struct RoleScope {
    /// Further `ContractedK` axes (the same count on both operands; K ascends over their product).
    pub(super) multi_k: bool,
    /// Further `Batch` axes (the same count on both operands, outermost; the batch ascends over their product).
    pub(super) multi_batch: bool,
    /// An `F32` or `F64` output on a float contraction (the epilogue is stored in the output dtype).
    pub(super) wide_out: bool,
}

/// [`validate_contraction_roles`], with `scope` admitting the role sets of [`super::try_build_plan_multi_k`] and
/// [`super::try_build_plan_multi_batch`].
pub(super) fn validate_contraction_roles_with(
    axes: &crate::ir::ContractionAxes,
    lhs_rank: usize,
    rhs_rank: usize,
    scope: RoleScope,
) -> Result<(), String> {
    use crate::ir::AxisRole::*;
    if axes.lhs.len() != lhs_rank || axes.rhs.len() != rhs_rank {
        return Err("role vector length must equal operand rank".into());
    }
    check_free_roles(axes)?;
    let count =
        |v: &[crate::ir::AxisRole], r: crate::ir::AxisRole| v.iter().filter(|&&x| x == r).count();
    // single K-group in v1
    let (lhs_k, rhs_k) = (count(&axes.lhs, ContractedK), count(&axes.rhs, ContractedK));
    if scope.multi_k {
        if lhs_k == 0 || lhs_k != rhs_k {
            return Err("lhs and rhs must carry the same, nonzero ContractedK count".into());
        }
    } else if lhs_k != 1 || rhs_k != 1 {
        return Err("v1: exactly one ContractedK per operand (multi-group deferred)".into());
    }
    // Batch structure — v1 lowers a SINGLE batch coordinate (`blockIdx.z`), so a
    // contraction operand is rank-2 (no Batch) or rank-3 (exactly one Batch); 2+
    // Batch axes (rank >= 4) cannot be emitted (the emitter's `ext(Batch)` has no
    // second batch coordinate). Each operand's Batch count must equal `rank - 2`,
    // and lhs/rhs must agree — a batched matmul needs BOTH operands batched (a
    // rank-3 · rank-2 pair is illegal).
    let any_rank = scope.multi_k || scope.multi_batch;
    if !any_rank && (!matches!(lhs_rank, 2 | 3) || !matches!(rhs_rank, 2 | 3)) {
        return Err("v1: contraction operands must be rank-2 or rank-3".into());
    }
    let lhs_batch = count(&axes.lhs, Batch);
    let rhs_batch = count(&axes.rhs, Batch);
    if scope.multi_batch {
        // any number of Batch axes: the count only has to agree (below), and the operands must keep an M, an N and a K
    } else if scope.multi_k {
        if lhs_batch > 1 || rhs_batch > 1 {
            return Err("v1: at most one Batch axis (single batch coord)".into());
        }
    } else if lhs_batch != lhs_rank - 2 || rhs_batch != rhs_rank - 2 {
        return Err(
            "v1: rank-3 carries exactly one Batch and rank-2 none (single batch coord)".into(),
        );
    }
    if lhs_batch != rhs_batch {
        return Err("lhs and rhs must share the same batch-axis count".into());
    }
    Ok(())
}

/// The contraction cell's admissibility, as a typed refusal: everything the
/// `Access::Contraction` arm of `build_plan_core` used to assert, plus the two facts a
/// key derived from declared roles can now get wrong against the op (`BatchDisagrees`)
/// and against every emitter (`BatchNotOutermost`). Not a contraction: `Ok`.
///
/// Expected role-vector length is the key's rank, NOT `axes.*.len()` (which would make
/// the length check vacuous): a malformed OpDef whose roles disagree with the keyed
/// rank is refused here before it can panic downstream.
pub(super) fn check_contraction(
    op: &OpDef,
    key: &StructureKey,
    scope: RoleScope,
) -> Result<(), PlanError> {
    use crate::ir::AxisRole;
    let Access::Contraction {
        ref axes,
        ref epilogue,
        ref accum,
    } = op.access
    else {
        return Ok(());
    };
    let decline = |d| Err(PlanError::UnservableContraction(d));
    if let Some((want, k_step)) = accum_policy_fit(accum) {
        if !want.contains(&key.dtype) || k_step == 0 {
            return decline(ContractionDecline::AccumPolicyMismatch {
                dtype: key.dtype,
                k_step,
            });
        }
    }
    let rank = key.rank as usize;
    if let Err(detail) = validate_contraction_roles_with(axes, rank, rank, scope) {
        return decline(ContractionDecline::RolesInvalid { detail });
    }
    let Some(c) = key.contraction else {
        return decline(ContractionDecline::KeyHasNoContractionFacts);
    };
    if scope.wide_out {
        if let Some(detail) = wide_out_decline(op, key, &c) {
            return decline(ContractionDecline::WideOutMismatch { detail });
        }
    }
    if let Some(step) = accum_integer_step(accum) {
        let why = integer_policy_decline(op, key, &c, step);
        if let Some(detail) = why {
            return decline(ContractionDecline::IntegerPolicyMismatch { detail });
        }
    }
    if let AccumSpec::BlockScaled { block } = *accum {
        if let Some(detail) = block_scale_decline(op, key, &c, block) {
            return decline(ContractionDecline::BlockScaleMismatch { detail });
        }
    }
    if !contraction_epilogue_admissible(epilogue, op.n_inputs) {
        return decline(ContractionDecline::EpilogueInadmissible);
    }
    let op_batched = axes.lhs.contains(&AxisRole::Batch);
    let key_batched = c.batch.is_some();
    if op_batched != key_batched {
        return decline(ContractionDecline::BatchDisagrees {
            op_batched,
            key_batched,
        });
    }
    if key_batched {
        // A broadcast (stride-0) batch axis occupies no storage, so it is exempt.
        let nb = axes.lhs.iter().filter(|r| **r == AxisRole::Batch).count();
        for (operand, order) in [(0, c.lhs_order), (1, c.rhs_order)] {
            let outermost = (0..nb).all(|i| usize::from(order.perm()[i]) < nb);
            if !key.operands[operand].bcast.is_set(0) && !outermost {
                return decline(ContractionDecline::BatchNotOutermost { operand });
            }
        }
    }
    Ok(())
}

/// Why a wide output does not fit the op and key, if it does not.
fn wide_out_decline(
    op: &OpDef,
    key: &StructureKey,
    c: &unpopped_vocab::ContractionKey,
) -> Option<String> {
    // no `out_dtype`: the output is the operand dtype, which is the default entry's own case
    let od = op.out_dtype?;
    let (Access::Contraction { accum, .. }, dt) = (&op.access, key.dtype) else {
        return None;
    };
    let width = |t: ElementKind| match t {
        ElementKind::F16 | ElementKind::Bf16 => Some(16),
        ElementKind::F32 => Some(32),
        ElementKind::F64 => Some(64),
        _ => None,
    };
    if !matches!(dt, ElementKind::F16 | ElementKind::Bf16 | ElementKind::F32)
        || !matches!(od, ElementKind::F32 | ElementKind::F64)
    {
        Some(format!(
            "operands must be F16, Bf16 or F32 and the output F32 or F64, got {dt:?} and {od:?}"
        ))
    } else if width(od) < width(dt) {
        Some(format!(
            "the output {od:?} is narrower than the operand {dt:?}"
        ))
    } else if accum_policy_fit(accum).is_some() || accum_integer_step(accum).is_some() {
        Some("an accumulation policy states its own output".to_string())
    } else if c.out != od {
        Some(format!(
            "the key must carry the output dtype (CellFacts::accumulator), got {:?}, the op says {od:?}",
            c.out
        ))
    } else {
        None
    }
}

/// Why an integer accumulation policy does not fit the op and key, if it does not.
fn integer_policy_decline(
    op: &OpDef,
    key: &StructureKey,
    c: &unpopped_vocab::ContractionKey,
    step: Option<u32>,
) -> Option<String> {
    let Access::Contraction { ref epilogue, .. } = op.access else {
        return None;
    };
    let int8 = |t| matches!(t, ElementKind::I8 | ElementKind::U8);
    if !int8(key.dtype) || !int8(c.wdt) {
        Some(format!(
            "operands must be I8 or U8, got {:?} and {:?}",
            key.dtype, c.wdt
        ))
    } else if c.acc != ElementKind::I32 || c.out != ElementKind::I32 {
        Some(format!(
            "the key must carry an I32 accumulator and output (CellFacts::accumulator), got {:?} and {:?}",
            c.acc, c.out
        ))
    } else if op.out_dtype != Some(ElementKind::I32) {
        Some(format!(
            "the op's out_dtype must be Some(I32), got {:?}",
            op.out_dtype
        ))
    } else if step == Some(0) {
        Some("k_step must be at least 1".to_string())
    } else {
        int_epilogue_decline(epilogue, op.n_inputs, key)
    }
}

/// Why a block-scaled weight policy does not fit the op and key, if it does not.
fn block_scale_decline(
    op: &OpDef,
    key: &StructureKey,
    c: &unpopped_vocab::ContractionKey,
    block: u32,
) -> Option<String> {
    use crate::ir::AxisRole;
    let Access::Contraction {
        ref axes,
        ref epilogue,
        ..
    } = op.access
    else {
        return None;
    };
    let k_axes = axes
        .lhs
        .iter()
        .filter(|r| **r == AxisRole::ContractedK)
        .count();
    if block == 0 {
        Some("the block must be at least 1".to_string())
    } else if key.dtype != ElementKind::F32 || !matches!(c.wdt, ElementKind::I8 | ElementKind::U8) {
        Some(format!(
            "the activation must be F32 and the weight I8 or U8, got {:?} and {:?}",
            key.dtype, c.wdt
        ))
    } else if c.acc != ElementKind::F32 || c.out != ElementKind::F32 {
        Some(format!(
            "the key must carry an F32 accumulator and output, got {:?} and {:?}",
            c.acc, c.out
        ))
    } else if op.n_inputs != 3 || key.operands.get(2).map(|o| o.dtype) != Some(ElementKind::F32) {
        Some("Input(2) must be the F32 scale operand and the op must have 3 inputs".to_string())
    } else if !matches!(epilogue, crate::ir::ScalarExpr::Reduced(0)) {
        Some("the epilogue must be Reduced(0)".to_string())
    } else if k_axes != 1 {
        Some(format!("exactly one K axis is supported, got {k_axes}"))
    } else {
        None
    }
}

/// Why an integer policy's epilogue is refused: it is the identity `Reduced(0)`, or `Reduced(0) + Input(i)` with `Input(i)` an
/// ordinary `I32` source C (`2 <= i < n_inputs`, no role hint; the oracle reads it at `[m, n]`, or `[n]` for a rank-1 one).
fn int_epilogue_decline(
    epilogue: &crate::ir::ScalarExpr,
    n_inputs: u8,
    key: &StructureKey,
) -> Option<String> {
    use crate::ir::ScalarExpr as E;
    match epilogue {
        E::Reduced(0) => None,
        E::Add(l, r) => match (&**l, &**r) {
            (E::Reduced(0), E::Input(i)) if *i >= 2 && *i < n_inputs => {
                let have = key.operands.get(usize::from(*i)).map(|o| o.dtype);
                (have != Some(ElementKind::I32))
                    .then(|| format!("the source C must be I32, got {have:?}"))
            }
            _ => {
                Some("the epilogue must be Reduced(0) or Reduced(0) + Input(i), i >= 2".to_string())
            }
        },
        _ => Some("the epilogue must be Reduced(0) or Reduced(0) + Input(i), i >= 2".to_string()),
    }
}

/// For an integer accumulation policy: `Some(None)` for [`AccumSpec::Int32`], `Some(Some(k_step))` for
/// [`AccumSpec::Int32Sat`]; `None` for every other policy.
pub(crate) fn accum_integer_step(accum: &AccumSpec) -> Option<Option<u32>> {
    match *accum {
        AccumSpec::Int32 => Some(None),
        AccumSpec::Int32Sat { k_step } => Some(Some(k_step)),
        _ => None,
    }
}

/// The operand dtypes a reduced-precision accumulation policy admits and its `k_step`; `None` for [`AccumSpec::WideFloat`].
pub(super) fn accum_policy_fit(accum: &AccumSpec) -> Option<(&'static [ElementKind], u32)> {
    match *accum {
        AccumSpec::Tf32 { k_step }
        | AccumSpec::Tf32x3 { k_step }
        | AccumSpec::Bf16x3 { k_step }
        | AccumSpec::Bf16x6 { k_step } => Some((&[ElementKind::F32], k_step)),
        AccumSpec::F16Accum { k_step } => Some((&[ElementKind::F16], k_step)),
        AccumSpec::Fp8FastAccum {
            k_step,
            promote_every,
            mantissa_bits,
        } => {
            // a zero promotion interval or a mantissa width outside 1..=23 is reported as `k_step` 0, the decline's one number
            let valid = promote_every >= 1 && (1..=23).contains(&mantissa_bits);
            Some((
                &[ElementKind::Fp8E4M3FN, ElementKind::Fp8E5M2],
                if valid { k_step } else { 0 },
            ))
        }
        _ => None,
    }
}
