// SPDX-License-Identifier: MIT OR Apache-2.0
//! Index and binding readers: the first input index, the out-store, subscript and flat-index text, local bindings (split out of `lib.rs`, ROADMAP U39 slice C2).

use super::*;

/// The index identifier of the first `{in_prefix}{K}[idx]` read in `node` — the
/// reduced-axis loop variable the body iterates over.
pub(crate) fn first_input_index(node: Node, src: &str, names: &Names) -> Option<String> {
    if node.kind() == "subscript_expression"
        && let Some(base) = node
            .child_by_field_name("argument")
            .and_then(|a| a.utf8_text(src.as_bytes()).ok())
        && names.input(base).is_some()
    {
        return subscript_index(node, src);
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if let Some(idx) = first_input_index(child, src, names) {
            return Some(idx);
        }
    }
    None
}

/// Find the `{out_name}[<idx>] = <rhs>` store (an `assignment_expression` whose
/// LHS is a `subscript_expression` on `out_name`) and return `(idx_var, rhs)`.
pub(crate) fn find_out_store<'t>(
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
        && lhs
            .child_by_field_name("argument")
            .and_then(|a| a.utf8_text(src.as_bytes()).ok())
            == Some(out_name)
        && let Some(idx) = subscript_index(lhs, src)
    {
        return Some((idx, rhs));
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if let Some(hit) = find_out_store(child, src, out_name) {
            return Some(hit);
        }
    }
    None
}

/// Spellings of an id that is local to a work-group or thread block: an index bound only from one of these names a position
/// inside the group, not the work-item's position in the whole dispatch.
const LOCAL_ID_SPELLINGS: &[&str] = &[
    "get_local_id",
    "get_local_linear_id",
    "local_id",
    "local_invocation_id",
    "LocalInvocationId",
    "SV_GroupThreadID",
    "SV_GroupIndex",
    "GroupThreadID",
    "groupThreadID",
    "threadIdx",
];

/// Spellings that name the group or the whole dispatch: an initializer that also names one of these combines a local id with
/// its group, which is the work-item's global position.
const GROUP_OR_GLOBAL_SPELLINGS: &[&str] = &[
    "get_global_id",
    "get_global_linear_id",
    "global_id",
    "get_group_id",
    "group_id",
    "blockIdx",
    "SV_DispatchThreadID",
    "DispatchThreadID",
    "dispatchThreadID",
    "gl_GlobalInvocationID",
    "gl_WorkGroupID",
    "workgroup_id",
];

/// Decline an elementwise index (`idx_var`, the text of the subscript) that is bound, in one declaration, only from a local id.
///
/// Each identifier of the index is looked up in `locals` (names bound once), and so is each identifier its initializer names, and
/// so on. Initializers that between them spell a local id and no group or global id name a group-relative position, which an
/// elementwise index is not, so it declines.
pub(crate) fn check_index_binding(
    locals: &[(String, Node<'_>)],
    idx_var: &str,
    src: &str,
) -> Result<(), LiftError> {
    for name in idx_var.split(|c: char| !(c.is_alphanumeric() || c == '_')) {
        let text = binding_text(locals, name, src);
        let local = LOCAL_ID_SPELLINGS.iter().any(|s| text.contains(s));
        let global = GROUP_OR_GLOBAL_SPELLINGS.iter().any(|s| text.contains(s));
        if local && !global {
            return Err(LiftError::Unrecognized(format!(
                "index '{name}' bound from a work-group-local id (an elementwise index is the global id)"
            )));
        }
    }
    Ok(())
}

/// The initializer of `name` and, through every identifier it names, the initializers behind it, as one text.
fn binding_text(locals: &[(String, Node<'_>)], name: &str, src: &str) -> String {
    let mut names = vec![name.to_string()];
    let mut text = String::new();
    let mut at = 0;
    while at < names.len() {
        if let Some((_, init)) = locals.iter().find(|(n, _)| *n == names[at]) {
            text.push_str(init.utf8_text(src.as_bytes()).unwrap_or(""));
            text.push(' ');
            let mut nodes = vec![*init];
            while let Some(n) = nodes.pop() {
                if n.kind() == "identifier"
                    && let Ok(id) = n.utf8_text(src.as_bytes())
                    && !names.iter().any(|seen| seen == id)
                {
                    names.push(id.to_string());
                }
                let mut cursor = n.walk();
                nodes.extend(n.named_children(&mut cursor));
            }
        }
        at += 1;
    }
    text
}

/// The single index identifier inside a `subscript_expression`'s `indices`, or
/// `None` if it isn't a lone identifier.
pub(crate) fn subscript_index(sub: Node, src: &str) -> Option<String> {
    let indices = sub.child_by_field_name("indices")?;
    let mut cursor = indices.walk();
    let kids: Vec<Node> = indices.named_children(&mut cursor).collect();
    if kids.len() != 1 {
        return None;
    }
    flat_index_text(kids[0], src)
}

/// The index expression as text without spaces: a lone identifier (`i`), or a row-major flattening
/// built only from identifiers, `*`, `+` and parentheses (`y * w + x` is `y*w+x`; ROADMAP E18). Two
/// reads agree on the index exactly when their texts do, which is all an elementwise or row-reduction
/// lift needs from it.
pub(crate) fn flat_index_text(n: Node, src: &str) -> Option<String> {
    match n.kind() {
        "identifier" => Some(n.utf8_text(src.as_bytes()).ok()?.to_string()),
        "parenthesized_expression" => {
            Some(format!("({})", flat_index_text(n.named_child(0)?, src)?))
        }
        "binary_expression" => {
            let op = n
                .child_by_field_name("operator")?
                .utf8_text(src.as_bytes())
                .ok()?;
            if op != "*" && op != "+" {
                return None;
            }
            let l = flat_index_text(n.child_by_field_name("left")?, src)?;
            let r = flat_index_text(n.child_by_field_name("right")?, src)?;
            Some(format!("{l}{op}{r}"))
        }
        _ => None,
    }
}

/// Names assigned exactly once in the whole tree, mapped to the single
/// expression node that value came from: either a declaration's initializer
/// (`TYPE x = <expr>;`) or the sole plain reassignment of an
/// already-declared name (`x = <expr>;`, LHS a bare identifier, never a
/// buffer subscript). A name assigned more than once — declared then
/// reassigned, or reassigned more than once — is deliberately absent: this
/// scan does not choose among competing definitions, it only recognizes the
/// case where there is exactly one.
///
/// # Why this is safe where a blind text substitution was not
///
/// This is consulted in exactly one place — [`Walk::expr`]'s `identifier`
/// arm, evaluating a name that appears as a VALUE inside the store's RHS
/// expression. It never touches the store-shape scanners
/// (`find_out_store`/`find_scalar_out_store`/`find_running_out_store`,
/// `find_accumulation`) that run on the raw tree BEFORE a [`Walk`] exists —
/// those look for `{out_name}[i] = <ident>` and `acc <op>= <expr>` by
/// structural shape, never through this map, so a scan/reduction
/// accumulator's own name cannot be silently resolved out from under them
/// the way a global text substitution did (sized in fishstringer's `docs/slang-second-blocker-sizing.md`).
pub(crate) fn local_bindings<'t>(root: Node<'t>, src: &str) -> Vec<(String, Node<'t>)> {
    let mut sites: Vec<(String, Node<'t>)> = Vec::new();
    let mut mutations: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
    collect_binding_sites(root, src, &mut sites, &mut mutations);

    sites
        .into_iter()
        .filter(|(name, _)| mutations.get(name) == Some(&1))
        .collect()
}

/// Every `(name, value-node)` a bare identifier is assigned at via a
/// declaration's initializer or a plain (`=`) reassignment — candidate
/// substitution values. `mutations` separately counts EVERY way a bare
/// identifier's value changes, plain assignment included, but ALSO
/// compound assignment (`+=`/`-=`/…) and increment/decrement (`++`/`--`),
/// none of which contribute a candidate value but all of which must still
/// disqualify a name from the single-assignment fast path.
///
/// Counting compound assignment is not optional: `float acc = 0.0f; ... acc
/// += in0[i]; out[i] = acc;` declares `acc` exactly once by the narrower
/// (declaration-or-`=`) count, so a scanner that only watched `=` would
/// treat `acc` as "safely bound to 0.0" and let a scan's own running
/// accumulator get folded into a bogus constant elementwise store — caught
/// by `scan_reduction_elementwise_are_disjoint` failing exactly that way
/// before this counter existed.
pub(crate) fn collect_binding_sites<'t>(
    n: Node<'t>,
    src: &str,
    sites: &mut Vec<(String, Node<'t>)>,
    mutations: &mut std::collections::HashMap<String, u32>,
) {
    if n.kind() == "init_declarator"
        && let (Some(decl), Some(value)) = (
            n.child_by_field_name("declarator"),
            n.child_by_field_name("value"),
        )
        && decl.kind() == "identifier"
        && let Ok(name) = decl.utf8_text(src.as_bytes())
    {
        sites.push((name.to_string(), value));
        *mutations.entry(name.to_string()).or_insert(0) += 1;
    } else if n.kind() == "assignment_expression"
        && let (Some(left), Some(op), Some(right)) = (
            n.child_by_field_name("left"),
            n.child_by_field_name("operator"),
            n.child_by_field_name("right"),
        )
        && left.kind() == "identifier"
        && let Ok(name) = left.utf8_text(src.as_bytes())
    {
        *mutations.entry(name.to_string()).or_insert(0) += 1;
        if op.utf8_text(src.as_bytes()) == Ok("=") {
            sites.push((name.to_string(), right));
        }
    } else if matches!(n.kind(), "update_expression")
        && let Some(arg) = n.named_child(0)
        && arg.kind() == "identifier"
        && let Ok(name) = arg.utf8_text(src.as_bytes())
    {
        // `x++` / `--x` — no substitutable value, but still a mutation.
        *mutations.entry(name.to_string()).or_insert(0) += 1;
    }
    let mut cursor = n.walk();
    for child in n.named_children(&mut cursor) {
        collect_binding_sites(child, src, sites, mutations);
    }
}
