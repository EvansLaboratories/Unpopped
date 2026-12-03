// SPDX-License-Identifier: MIT OR Apache-2.0
//! Multi-output elementwise stores: store collection, compute-type spellings, store-cast stripping and predicate helpers (split out of `lib.rs`, ROADMAP U39 slice C2).

use super::*;

/// The `(index, rhs)` of each store to `{out}0 .. {out}{n-1}`: refused when one has no store, when `{out}{n}` is stored
/// (an undeclared output), or when the stores are not all at one index.
pub(crate) fn multi_stores<'t>(
    tree: &'t Tree,
    src: &str,
    out: &str,
    n: usize,
) -> Result<Vec<(String, Node<'t>)>, LiftError> {
    let out_of = |k: usize| format!("{out}{k}");
    if find_out_store(tree.root_node(), src, &out_of(n)).is_some() {
        return Err(LiftError::Unrecognized(format!(
            "a store to `{}` but only {n} output(s) declared",
            out_of(n)
        )));
    }
    let mut stores = Vec::with_capacity(n);
    for k in 0..n {
        let store = find_out_store(tree.root_node(), src, &out_of(k))
            .ok_or_else(|| LiftError::Unrecognized(format!("no `{}[i] = ..` store", out_of(k))))?;
        stores.push(store);
    }
    if stores.iter().any(|(i, _)| *i != stores[0].0) {
        return Err(LiftError::Unrecognized(
            "the output stores are not all at one index".into(),
        ));
    }
    Ok(stores)
}

/// C spellings of a compute dtype, for the casts that are the identity on it (`float` on `F32`).
pub(crate) fn compute_spellings(dtypes: &[ElementKind]) -> &'static [&'static str] {
    match dtypes.first() {
        Some(ElementKind::F32 | ElementKind::F32Strict) => &["float"],
        Some(ElementKind::F64) => &["double"],
        _ => &[],
    }
}

/// C spellings of `U8`, for the store-site conversion of a mask output (`(uint8_t)tmp0`).
pub(crate) const U8_SPELLINGS: &[&str] = &["uint8_t", "unsigned char", "uchar"];

/// `rhs` without the conversion to the output's own element type that a store carries (the IR applies it at
/// the store site, so it is not part of the body): `(uint8_t)v` and `((uint8_t)v)` give `v`.
pub(crate) fn strip_store_cast<'t>(rhs: Node<'t>, src: &str, spellings: &[&str]) -> Node<'t> {
    match rhs.kind() {
        "parenthesized_expression" => rhs
            .named_child(0)
            .map_or(rhs, |c| strip_store_cast(c, src, spellings)),
        "cast_expression" => {
            let ty = rhs
                .child_by_field_name("type")
                .and_then(|t| t.utf8_text(src.as_bytes()).ok())
                .map(str::trim);
            match (ty, rhs.child_by_field_name("value")) {
                (Some(t), Some(v)) if spellings.contains(&t) => v,
                _ => rhs,
            }
        }
        _ => rhs,
    }
}

/// A `U8` mask output's body must be a comparison. The Slang emitter spells a comparison as the 0/1 float
/// `(c ? 1.0 : 0.0)`; that is exactly `c` as a mask, so `Select(c, 1.0, 0.0)` with `c` a comparison is `c`.
pub(crate) fn predicate_of(e: ScalarExpr) -> ScalarExpr {
    match e {
        ScalarExpr::Select(c, one, zero)
            if matches!(*c, ScalarExpr::Binary(op, ..) if is_cmp(op))
                && matches!(*one, ScalarExpr::Const(v) if v == 1.0)
                && matches!(*zero, ScalarExpr::Const(v) if v == 0.0) =>
        {
            *c
        }
        other => other,
    }
}

pub(crate) fn is_cmp(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::CmpEq
            | BinaryOp::CmpNe
            | BinaryOp::CmpLt
            | BinaryOp::CmpLe
            | BinaryOp::CmpGt
            | BinaryOp::CmpGe
    )
}
