// SPDX-License-Identifier: MIT OR Apache-2.0
//! The scan store lifter: the running out-store, its direction and the enclosing loop (split out of `lib.rs`, ROADMAP U39 slice C2).

use super::*;

/// Shared scan tail: find the in-loop `{out_name}[i] = acc` running store, find
/// the reduce update of `acc`, walk its per-element `pre`, and build an inclusive
/// forward [`OpDef::scan`] on axis 0 (`post = reduced(0)`, the plain prefix).
pub(crate) fn lift_scan_store(
    tree: &Tree,
    src: &str,
    name: &str,
    dtypes: &[ElementKind],
    names: &Names,
) -> Result<Lifted, LiftError> {
    let out_name = names.out;
    let (acc, store) =
        find_running_out_store(tree.root_node(), src, out_name).ok_or_else(|| {
            LiftError::Unrecognized(format!("no running `{out_name}[i] = acc` scan store"))
        })?;
    let (op, pre_node) = find_accumulation(tree.root_node(), src, &acc).ok_or_else(|| {
        LiftError::Unrecognized(format!("no recognizable scan update of `{acc}`"))
    })?;
    let (reverse, exclusive) = scan_direction(store, pre_node, src).ok_or_else(|| {
        LiftError::Unrecognized("a descending scan loop that does not end at index 0".into())
    })?;
    let idx_var = first_input_index(pre_node, src, names)
        .ok_or_else(|| LiftError::Unrecognized("scan body reads no inK[idx]".into()))?;
    let mut w = Walk {
        src,
        idx_var,
        names,
        max_input: None,
        locals: local_bindings(tree.root_node(), src),
        resolving: Vec::new(),
        identity_casts: &[],
    };
    let pre = w.expr(pre_node)?;
    let n_inputs = w.max_input.map_or(0, |m| m + 1);
    Ok(Lifted::inferred(
        OpDef::scan(
            name,
            n_inputs,
            dtypes,
            op,
            0, // axis — 1-D reading; caller sets higher rank via the key
            reverse,
            exclusive,
            Expr(pre),
            unpopped::ir::reduced(0),
        ),
        n_inputs,
    ))
}

/// Find an in-loop `{out_name}[<identifier>] = <identifier>` store (the running
/// accumulator written at the scanned axis) and return the accumulator ident.
/// The identifier index (vs. a numeric literal) distinguishes a scan's running
/// store from a reduction's scalar `out[0] = acc`; the bare-identifier RHS
/// distinguishes it from an elementwise `out[i] = <expr>`.
pub(crate) fn find_running_out_store<'t>(
    node: Node<'t>,
    src: &str,
    out_name: &str,
) -> Option<(String, Node<'t>)> {
    if node.kind() == "assignment_expression"
        && let (Some(lhs), Some(rhs)) = (
            node.child_by_field_name("left"),
            node.child_by_field_name("right"),
        )
        && lhs.kind() == "subscript_expression"
        && rhs.kind() == "identifier"
        && lhs
            .child_by_field_name("argument")
            .and_then(|a| a.utf8_text(src.as_bytes()).ok())
            == Some(out_name)
        && subscript_index(lhs, src).is_some()
    {
        return Some((rhs.utf8_text(src.as_bytes()).ok()?.to_string(), node));
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if let Some(hit) = find_running_out_store(child, src, out_name) {
            return Some(hit);
        }
    }
    None
}

/// `(reverse, exclusive)` of a scan whose running store is `store` and whose accumulator update
/// reads `update` (ROADMAP E18). **Exclusive**: the store comes BEFORE the update in the loop
/// body (`out[i] = acc; acc += in[i];`), so `out[i]` excludes element `i`. **Reverse**: the
/// enclosing `for` counts down to zero (`i >= 0` with `--i`, `i--` or `i -= 1`), the only
/// descending shape that visits every element. A descending loop that stops anywhere else
/// skips elements, so it is `None` (declined), never read as the forward scan.
pub(crate) fn scan_direction(store: Node, update: Node, src: &str) -> Option<(bool, bool)> {
    let exclusive = store.start_byte() < update.start_byte();
    let Some(f) = enclosing_for(store) else {
        return Some((false, exclusive));
    };
    let text = |n: Option<Node>| {
        n.and_then(|n| n.utf8_text(src.as_bytes()).ok())
            .unwrap_or("")
            .replace(' ', "")
    };
    let cond = text(f.child_by_field_name("condition"));
    let step = text(f.child_by_field_name("update"));
    if !(step.contains("--") || step.contains("-=")) {
        return Some((false, exclusive));
    }
    (cond.ends_with(">=0") && (step.contains("--") || step.ends_with("-=1")))
        .then_some((true, exclusive))
}

/// The nearest `for_statement` around `node`.
pub(crate) fn enclosing_for(node: Node) -> Option<Node> {
    let mut up = node.parent();
    while let Some(n) = up {
        if n.kind() == "for_statement" {
            return Some(n);
        }
        up = n.parent();
    }
    None
}
