// SPDX-License-Identifier: MIT OR Apache-2.0
//! The reduction store lifter: the scalar out-store, the row loop check, accumulation and reduce-op classification (split out of `lib.rs`, ROADMAP U39 slice C2).

use super::*;

/// Shared reduction tail: find `{out_name}[<lit>] = acc`, find the reduce update
/// of `acc`, walk the per-element body, and build a last-axis
/// [`OpDef::reduction`].
pub(crate) fn lift_reduce_store(
    tree: &Tree,
    src: &str,
    name: &str,
    dtypes: &[ElementKind],
    names: &Names,
) -> Result<Lifted, LiftError> {
    let out_name = names.out;
    let (acc, divisor, row) =
        find_scalar_out_store(tree.root_node(), src, out_name).ok_or_else(|| {
            LiftError::Unrecognized(format!("no scalar `{out_name}[..] = acc` store"))
        })?;
    let (op, body_node) = find_accumulation(tree.root_node(), src, &acc).ok_or_else(|| {
        LiftError::Unrecognized(format!("no recognizable reduce update of `{acc}`"))
    })?;
    let op = op_with_divisor(op, divisor, body_node, src, (out_name, &acc))?;
    let idx_var = first_input_index(body_node, src, names)
        .ok_or_else(|| LiftError::Unrecognized("reduction body reads no inK[idx]".into()))?;
    let consecutive = enclosing_for(body_node).is_some_and(|f| {
        consecutive_loop(f, src).is_some()
            || (row.is_none()
                && seeded_by_element_zero(tree.root_node(), src, &acc, f, body_node, names))
    });
    if !consecutive {
        return Err(LiftError::Unrecognized(
            "the reduction loop is not a `for` over consecutive elements from one end".into(),
        ));
    }
    if let Some(r) = row {
        check_row_loop(tree.root_node(), src, &r, &idx_var, body_node)?;
    }
    let mut w = Walk {
        src,
        idx_var,
        names,
        max_input: None,
        locals: local_bindings(tree.root_node(), src),
        resolving: Vec::new(),
        identity_casts: &[],
    };
    let body = w.expr(body_node)?;
    let n_inputs = w.max_input.map_or(0, |m| m + 1);
    Ok(Lifted::inferred(
        OpDef::reduction(name, n_inputs, dtypes, Expr(body), op),
        n_inputs,
    ))
}

/// The reduction `op` once the stored value's divisor is read: none keeps it, and a loop-bound divisor of a Sum is a Mean.
fn op_with_divisor(
    op: ReduceOp,
    divisor: Option<Node<'_>>,
    body_node: Node<'_>,
    src: &str,
    (out_name, acc): (&str, &str),
) -> Result<ReduceOp, LiftError> {
    match divisor {
        None => Ok(op),
        Some(d) if op == ReduceOp::Sum && divides_by_loop_bound(d, body_node, src) => {
            Ok(ReduceOp::Mean)
        }
        Some(_) => Err(LiftError::Unrecognized(format!(
            "`{out_name}[..] = {acc} / d` is a Mean only when `{acc}` is a Sum and `d` is the loop bound"
        ))),
    }
}

/// Whether the loop `for_node` may start at `1` because `acc` was seeded with element 0 of the operand the body reads:
/// `acc = inK[0]; for (i = 1; i < n; ++i) acc = fmaxf(acc, inK[i]);` reduces elements `0..n`. It is that only when the
/// per-element body is exactly `inK[i]` (so element 0 of the body is the seed), the seed is a statement just before the
/// loop in the same block, and nothing else writes `acc` or takes its address.
pub(crate) fn seeded_by_element_zero(
    root: Node,
    src: &str,
    acc: &str,
    for_node: Node,
    body_node: Node,
    names: &Names,
) -> bool {
    if ascends_from(for_node, src, "1") != Some(true) {
        return false;
    }
    let Some((var, _)) = unit_step(for_node, src) else {
        return false;
    };
    let body = squeezed(Some(body_node), src);
    let Some(base) = body.strip_suffix(&format!("[{var}]")) else {
        return false;
    };
    if names.input(base).is_none() {
        return false;
    }
    let mut writes = Vec::new();
    collect_writes(root, src, acc, &mut writes);
    let seed_value = format!("{base}[0]");
    let is_seed = |(node, value): &(Node, Option<Node>)| {
        squeezed(*value, src) == seed_value
            && node.parent().is_some_and(|statement| {
                statement.parent() == for_node.parent()
                    && statement.end_byte() <= for_node.start_byte()
            })
    };
    let in_loop = |(node, _): &(Node, Option<Node>)| {
        node.start_byte() >= for_node.start_byte() && node.end_byte() <= for_node.end_byte()
    };
    writes.len() == 2 && writes.iter().any(is_seed) && writes.iter().any(in_loop)
}

/// Every place `acc` is written or has its address taken, with the value written where there is one.
fn collect_writes<'t>(
    node: Node<'t>,
    src: &str,
    acc: &str,
    out: &mut Vec<(Node<'t>, Option<Node<'t>>)>,
) {
    let is_acc = |field: &str| squeezed(node.child_by_field_name(field), src) == acc;
    match node.kind() {
        "init_declarator" if is_acc("declarator") => {
            out.push((node, node.child_by_field_name("value")));
        }
        "assignment_expression" if is_acc("left") => {
            out.push((node, node.child_by_field_name("right")));
        }
        "update_expression" if is_acc("argument") => out.push((node, None)),
        "pointer_expression" if is_acc("argument") => out.push((node, None)),
        _ => {}
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        collect_writes(child, src, acc, out);
    }
}

/// Find a `{out_name}[<number>] = <ident>` store and return the stored accumulator
/// identifier. The numeric index (vs. an identifier) is what distinguishes a scalar
/// reduction store from an elementwise `out[i] = ...`. The stored value may also be
/// `<ident> / <d>` (a `Mean` post, ROADMAP E18): the divisor node comes back beside the
/// identifier for the caller to check against the loop bound.
pub(crate) fn find_scalar_out_store<'t>(
    node: Node<'t>,
    src: &str,
    out_name: &str,
) -> Option<(String, Option<Node<'t>>, Option<String>)> {
    if node.kind() == "assignment_expression"
        && let Some(hit) = scalar_store_of(node, src, out_name)
    {
        return Some(hit);
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if let Some(hit) = find_scalar_out_store(child, src, out_name) {
            return Some(hit);
        }
    }
    None
}

/// `assign` as a scalar `{out_name}[<number>] = acc` or `= acc / d` store.
pub(crate) fn scalar_store_of<'t>(
    assign: Node<'t>,
    src: &str,
    out_name: &str,
) -> Option<(String, Option<Node<'t>>, Option<String>)> {
    let lhs = assign.child_by_field_name("left")?;
    let rhs = assign.child_by_field_name("right")?;
    let named_out = lhs
        .child_by_field_name("argument")?
        .utf8_text(src.as_bytes())
        .ok()?
        == out_name;
    if lhs.kind() != "subscript_expression" || !named_out {
        return None;
    }
    let indices = lhs.child_by_field_name("indices")?;
    let mut c = indices.walk();
    let kids: Vec<Node> = indices.named_children(&mut c).collect();
    let ident = |n: Node| n.utf8_text(src.as_bytes()).ok().map(str::to_string);
    // A literal index is a scalar store; a lone identifier is a row id (`out[r] = acc` after a row
    // loop, checked by `check_row_loop`).
    let row = match kids.as_slice() {
        [k] if k.kind() == "number_literal" => None,
        [k] if k.kind() == "identifier" => Some(ident(*k)?),
        _ => return None,
    };
    if rhs.kind() == "identifier" {
        return Some((ident(rhs)?, None, row));
    }
    let slash = rhs.kind() == "binary_expression"
        && rhs
            .child_by_field_name("operator")?
            .utf8_text(src.as_bytes())
            .ok()?
            == "/";
    let left = rhs.child_by_field_name("left")?;
    if slash && left.kind() == "identifier" {
        return Some((ident(left)?, rhs.child_by_field_name("right"), row));
    }
    None
}

/// A 2-D row loop (ROADMAP E18): `out[r] = acc` after `for (c = 0; c < n; ++c) acc += in[r * n + c]`
/// with `r = get_global_id(0)` is the last-axis reduction of a rank-2 input, one work-item per row.
/// It is only that when `r` really is the work-item's first id and the read index is exactly
/// `r*n+c` for the loop variable `c` and the loop bound `n`; anything else (a read that ignores the
/// row, a different stride) is a different computation and is declined.
pub(crate) fn check_row_loop(
    root: Node,
    src: &str,
    row: &str,
    read_index: &str,
    update: Node,
) -> Result<(), LiftError> {
    let bad = |why: &str| Err(LiftError::Unrecognized(format!("row loop: {why}")));
    let Some(f) = enclosing_for(update) else {
        return bad("no enclosing loop");
    };
    let text = |n: Option<Node>| {
        n.and_then(|n| n.utf8_text(src.as_bytes()).ok())
            .unwrap_or("")
            .replace(' ', "")
    };
    let cond = f.child_by_field_name("condition");
    let bound = text(cond.and_then(|c| c.child_by_field_name("right")));
    let var = text(cond.and_then(|c| c.child_by_field_name("left")));
    if bound.is_empty() || read_index != format!("{row}*{bound}+{var}") {
        return bad("the read index is not row*bound+column");
    }
    if !declared_as_global_id_zero(root, src, row) {
        return bad("the row is not get_global_id(0)");
    }
    Ok(())
}

/// Whether some declaration initialises `name` with `get_global_id(0)`.
pub(crate) fn declared_as_global_id_zero(node: Node, src: &str, name: &str) -> bool {
    if node.kind() == "init_declarator" {
        let text = |f: &str| {
            node.child_by_field_name(f)
                .and_then(|n| n.utf8_text(src.as_bytes()).ok())
        };
        if text("declarator") == Some(name) {
            return text("value").map(|t| t.replace(' ', "")) == Some("get_global_id(0)".into());
        }
    }
    let mut cursor = node.walk();
    node.named_children(&mut cursor)
        .any(|c| declared_as_global_id_zero(c, src, name))
}

/// Whether `divisor` (peeling parentheses and a cast, `(float)n`) is the very expression the
/// accumulating loop runs to: the `for` around `update` has the condition `v < bound` and the
/// divisor's text is `bound`. A divisor that is any other number is not a Mean.
pub(crate) fn divides_by_loop_bound(divisor: Node, update: Node, src: &str) -> bool {
    let Some(f) = enclosing_for(update) else {
        return false;
    };
    let Some(cond) = f.child_by_field_name("condition") else {
        return false;
    };
    let text = |n: Node| n.utf8_text(src.as_bytes()).unwrap_or("").replace(' ', "");
    let bound = match cond.child_by_field_name("right") {
        Some(r) if text(cond).contains('<') => text(r),
        _ => return false,
    };
    peel_cast(divisor, src) == bound
}

/// `n` from `n`, `(n)`, `(float)n` or `(float)(n)`: the text of what is being divided by.
pub(crate) fn peel_cast(n: Node, src: &str) -> String {
    match n.kind() {
        "parenthesized_expression" => n
            .named_child(0)
            .map_or_else(String::new, |c| peel_cast(c, src)),
        "cast_expression" => n
            .child_by_field_name("value")
            .map_or_else(String::new, |c| peel_cast(c, src)),
        _ => n.utf8_text(src.as_bytes()).unwrap_or("").replace(' ', ""),
    }
}

/// Find the reduce-update assignment of `acc` — `acc += e`, `acc *= e`,
/// `acc = acc <+|*> e`, or `acc = fmaxf/fminf(acc, e)` — returning the reduce op
/// and the per-element body node `e`.
pub(crate) fn find_accumulation<'t>(
    node: Node<'t>,
    src: &str,
    acc: &str,
) -> Option<(ReduceOp, Node<'t>)> {
    if node.kind() == "assignment_expression"
        && let (Some(lhs), Some(op), Some(rhs)) = (
            node.child_by_field_name("left"),
            node.child_by_field_name("operator"),
            node.child_by_field_name("right"),
        )
        && lhs.kind() == "identifier"
        && lhs.utf8_text(src.as_bytes()).ok() == Some(acc)
    {
        match op.utf8_text(src.as_bytes()).unwrap_or("") {
            "+=" => return Some((ReduceOp::Sum, rhs)),
            "*=" => return Some((ReduceOp::Prod, rhs)),
            "=" => {
                if let Some(hit) = classify_reduce_rhs(rhs, src, acc) {
                    return Some(hit);
                }
            }
            _ => {}
        }
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if let Some(hit) = find_accumulation(child, src, acc) {
            return Some(hit);
        }
    }
    None
}

/// `acc + e`, `e + acc`, `acc * e`, `e * acc`: the op and the other operand.
pub(crate) fn reduce_binary<'t>(
    rhs: Node<'t>,
    src: &str,
    is_acc: &dyn Fn(Node) -> bool,
) -> Option<(ReduceOp, Node<'t>)> {
    let l = rhs.child_by_field_name("left")?;
    let r = rhs.child_by_field_name("right")?;
    let other = if is_acc(l) {
        r
    } else if is_acc(r) {
        l
    } else {
        return None;
    };
    match rhs
        .child_by_field_name("operator")?
        .utf8_text(src.as_bytes())
        .unwrap_or("")
    {
        "+" => Some((ReduceOp::Sum, other)),
        "*" => Some((ReduceOp::Prod, other)),
        _ => None,
    }
}

/// `fmaxf/fmax/max/fminf/fmin/min(acc, e)` with `acc` either argument: the op and the other argument.
pub(crate) fn reduce_call<'t>(
    rhs: Node<'t>,
    src: &str,
    is_acc: &dyn Fn(Node) -> bool,
) -> Option<(ReduceOp, Node<'t>)> {
    let fname = rhs
        .child_by_field_name("function")?
        .utf8_text(src.as_bytes())
        .ok()?;
    let args_node = rhs.child_by_field_name("arguments")?;
    let mut c = args_node.walk();
    let args: Vec<Node> = args_node.named_children(&mut c).collect();
    if args.len() != 2 {
        return None;
    }
    let other = if is_acc(args[0]) {
        args[1]
    } else if is_acc(args[1]) {
        args[0]
    } else {
        return None;
    };
    let op = match fname {
        "fmaxf" | "fmax" | "max" => ReduceOp::Max,
        "fminf" | "fmin" | "min" => ReduceOp::Min,
        _ => return None,
    };
    Some((op, other))
}

/// Classify the RHS of `acc = <rhs>` as a reduce update: `acc <+|*> e` (acc on
/// either side) or `fmaxf/fminf(acc, e)`. Returns the op + the body `e`.
pub(crate) fn classify_reduce_rhs<'t>(
    rhs: Node<'t>,
    src: &str,
    acc: &str,
) -> Option<(ReduceOp, Node<'t>)> {
    let is_acc =
        |n: Node| n.kind() == "identifier" && n.utf8_text(src.as_bytes()).ok() == Some(acc);
    match rhs.kind() {
        "parenthesized_expression" => classify_reduce_rhs(rhs.named_child(0)?, src, acc),
        "binary_expression" => reduce_binary(rhs, src, &is_acc),
        "call_expression" => reduce_call(rhs, src, &is_acc),
        _ => None,
    }
}
