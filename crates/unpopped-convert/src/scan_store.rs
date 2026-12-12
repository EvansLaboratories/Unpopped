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
        LiftError::Unrecognized(
            "the scan loop is not a `for` over consecutive elements from one end".into(),
        )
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
/// enclosing `for` counts down by one to zero (`i >= 0` or `0 <= i`). Any other loop is `None`
/// (declined): see [`consecutive_loop`].
pub(crate) fn scan_direction(store: Node, update: Node, src: &str) -> Option<(bool, bool)> {
    let exclusive = store.start_byte() < update.start_byte();
    let f = enclosing_for(store)?;
    let reverse = consecutive_loop(f, src)?;
    Some((reverse, exclusive))
}

/// Whether `for_node` counts down, for a loop that steps by one from an end of the range: up from
/// `0` while `i < bound` (or `bound > i`), or down from `<name> - 1` to `0`. Anything else is
/// `None`. A bound is one operand with no arithmetic outside parentheses; the name a descending
/// loop starts from is not checked, and neither the bound nor the start is tied to the row's extent.
pub(crate) fn consecutive_loop(for_node: Node, src: &str) -> Option<bool> {
    let (var, down) = unit_step(for_node, src)?;
    let start = loop_start(for_node, &var, src)?;
    let cond = squeezed(for_node.child_by_field_name("condition"), src);
    if !down {
        let below = cond
            .strip_prefix(&format!("{var}<"))
            .or_else(|| cond.strip_suffix(&format!(">{var}")));
        return (start == "0" && below.is_some_and(is_operand)).then_some(false);
    }
    let to_zero = cond == format!("{var}>=0") || cond == format!("0<={var}");
    (to_zero && start.strip_suffix("-1").is_some_and(is_name)).then_some(true)
}

/// Whether `for_node` counts up by one from `from` while `var < bound` (or `bound > var`), as [`consecutive_loop`] reads an
/// ascending loop from `0`.
pub(crate) fn ascends_from(for_node: Node, src: &str, from: &str) -> Option<bool> {
    let (var, down) = unit_step(for_node, src)?;
    let cond = squeezed(for_node.child_by_field_name("condition"), src);
    let below = cond
        .strip_prefix(&format!("{var}<"))
        .or_else(|| cond.strip_suffix(&format!(">{var}")));
    let starts = loop_start(for_node, &var, src)? == from;
    Some(!down && starts && below.is_some_and(is_operand))
}

/// The value the initializer of `for_node` gives `var`, declared or assigned.
fn loop_start(for_node: Node, var: &str, src: &str) -> Option<String> {
    let init = for_node.child_by_field_name("initializer")?;
    let (target, value, node) = if init.kind() == "assignment_expression" {
        ("left", "right", init)
    } else {
        let mut cursor = init.walk();
        let declared = init.named_children(&mut cursor).find(|c| {
            c.kind() == "init_declarator"
                && squeezed(c.child_by_field_name("declarator"), src) == var
        })?;
        ("declarator", "value", declared)
    };
    (squeezed(node.child_by_field_name(target), src) == var)
        .then(|| squeezed(node.child_by_field_name(value), src))
}

/// Whether `text` is one operand: nothing but parentheses can hold an operator.
fn is_operand(text: &str) -> bool {
    let mut depth = 0u32;
    for c in text.chars() {
        match c {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            '+' | '-' | '*' | '/' | '%' | '&' | '|' | '^' | '<' | '>' | '=' | '!' | '?' | ','
                if depth == 0 =>
            {
                return false;
            }
            _ => {}
        }
    }
    !text.is_empty()
}

/// Whether `text` is one identifier or integer literal.
fn is_name(text: &str) -> bool {
    !text.is_empty() && text.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// `node`'s source text without whitespace; empty when there is no node.
pub(crate) fn squeezed(node: Option<Node>, src: &str) -> String {
    node.and_then(|n| n.utf8_text(src.as_bytes()).ok())
        .unwrap_or("")
        .split_whitespace()
        .collect()
}

/// The loop variable of `for_node` and whether it counts down, for an update that moves it by
/// exactly one (`i++`, `i += 1`, `i = i - 1`, `i += -1`, ...). A recogniser reads no loop bound as
/// a value, so a stride or any other update would lift as an op over elements the loop skips.
pub(crate) fn unit_step(for_node: Node, src: &str) -> Option<(String, bool)> {
    let step = squeezed(for_node.child_by_field_name("update"), src);
    let forms: [(&str, &str, bool); 7] = [
        ("++", "", false),
        ("", "++", false),
        ("", "+=1", false),
        ("--", "", true),
        ("", "--", true),
        ("", "-=1", true),
        ("", "+=-1", true),
    ];
    for (before, after, down) in forms {
        if let Some(v) = step
            .strip_prefix(before)
            .and_then(|s| s.strip_suffix(after))
            && is_name(v)
        {
            return Some((v.to_string(), down));
        }
    }
    let (v, rhs) = step.split_once('=')?;
    let down = rhs == format!("{v}-1");
    let up = rhs == format!("{v}+1") || rhs == format!("1+{v}");
    (is_name(v) && (up || down)).then(|| (v.to_string(), down))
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
