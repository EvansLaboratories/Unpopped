// SPDX-License-Identifier: MIT OR Apache-2.0
//! The CST helpers of the walker: function and constant collection, the first syntax error, picking the compute type (split out of `kernel_body.rs`, ROADMAP U39 slice C2).

use super::*;

/// Every function defined in the source, by name.
pub(crate) fn all_functions<'t>(root: Node<'t>, src: &str) -> HashMap<String, Node<'t>> {
    let mut out = HashMap::new();
    let mut members = Vec::new();
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        if n.kind() == "function_definition" {
            let id = n
                .child_by_field_name("declarator")
                .and_then(|d| d.child_by_field_name("declarator"));
            if let Some(i) = id.filter(|i| i.kind() == "identifier") {
                if in_struct(n) {
                    members.push((text(i, src).to_string(), n));
                } else {
                    out.insert(text(i, src).to_string(), n);
                }
            }
        }
        let mut c = n.walk();
        stack.extend(n.children(&mut c));
    }
    // a member template (its name parses as a plain one) stands in only where no free function has the name
    for (name, n) in members {
        out.entry(name).or_insert(n);
    }
    out
}

/// Whether `f` is a member function template.
pub(super) fn in_struct(f: Node<'_>) -> bool {
    f.parent()
        .filter(|p| p.kind() == "template_declaration")
        .and_then(|p| p.parent())
        .is_some_and(|p| p.kind() == "field_declaration_list")
}

/// The definitions of every function name defined more than once (plain names only), in source order.
pub(crate) fn overload_sets<'t>(root: Node<'t>, src: &str) -> HashMap<String, Vec<Node<'t>>> {
    let mut all: HashMap<String, Vec<Node<'t>>> = HashMap::new();
    let mut members = Vec::new();
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        if n.kind() == "function_definition" {
            let id = n
                .child_by_field_name("declarator")
                .and_then(|d| d.child_by_field_name("declarator"));
            if let Some(i) = id.filter(|i| i.kind() == "identifier") {
                if in_struct(n) {
                    members.push((text(i, src).to_string(), n));
                } else {
                    all.entry(text(i, src).to_string()).or_default().push(n);
                }
            }
        }
        let mut c = n.walk();
        stack.extend(n.children(&mut c));
    }
    let free: std::collections::HashSet<String> = all.keys().cloned().collect();
    for (name, n) in members {
        if !free.contains(&name) {
            all.entry(name).or_default().push(n);
        }
    }
    all.retain(|_, v| v.len() > 1);
    for v in all.values_mut() {
        v.sort_by_key(|n| n.start_byte());
    }
    all
}

/// Why a `volatile` qualifier declines. Lifting it as a plain access would let a backend remove or merge the access.
pub(crate) const VOLATILE: &str =
    "a `volatile` qualifier (the walker does not lift marked accesses yet)";

/// The first `volatile` type qualifier under `n`, not looking inside a node `skip` accepts. `asm volatile` is not one.
pub(crate) fn find_volatile<'t>(
    n: Node<'t>,
    src: &str,
    skip: fn(Node<'_>) -> bool,
) -> Option<Node<'t>> {
    let mut stack = vec![n];
    while let Some(n) = stack.pop() {
        if n.kind() == "type_qualifier" && matches!(text(n, src), "volatile" | "__volatile__") {
            return Some(n);
        }
        let mut c = n.walk();
        stack.extend(n.children(&mut c).filter(|k| !skip(*k)));
    }
    None
}

/// The file-scope `constexpr` and `const` constants (namespace members included) with an initialiser, by qualified name.
pub(crate) fn collect_consts<'t>(root: Node<'t>, src: &str) -> HashMap<String, (String, Node<'t>)> {
    let mut out = HashMap::new();
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        if n.kind() == "declaration" && at_file_scope(n) {
            let quals: Vec<&str> = {
                let mut c = n.walk();
                n.children(&mut c)
                    .filter(|k| k.kind() == "type_qualifier")
                    .map(|k| text(k, src))
                    .collect()
            };
            let ty = n.child_by_field_name("type").map(|t| {
                text(t, src)
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
            });
            let is_const = quals.iter().any(|q| matches!(*q, "constexpr" | "const"));
            if let (true, Some(ty)) = (is_const, ty) {
                let mut c = n.walk();
                for d in n.children_by_field_name("declarator", &mut c) {
                    let id = d
                        .child_by_field_name("declarator")
                        .filter(|i| i.kind() == "identifier");
                    if let (Some(id), Some(v)) = (id, d.child_by_field_name("value")) {
                        let mut full = super::namespaces::path(n, src);
                        full.push(text(id, src));
                        out.insert(full.join("::"), (ty.clone(), v));
                    }
                }
            }
        }
        if !matches!(n.kind(), "function_definition" | "compound_statement") {
            let mut c = n.walk();
            stack.extend(n.children(&mut c));
        }
    }
    out
}

/// Whether `n` sits directly in the translation unit or a namespace body (not in a function).
pub(crate) fn at_file_scope(n: Node<'_>) -> bool {
    n.parent()
        .is_some_and(|p| matches!(p.kind(), "translation_unit" | "declaration_list"))
}

pub(crate) fn first_error(n: Node<'_>) -> Option<Node<'_>> {
    if n.is_error() || n.is_missing() {
        return Some(n);
    }
    let mut c = n.walk();
    n.children(&mut c).find_map(first_error)
}

pub(crate) fn find_function<'t>(root: Node<'t>, src: &str, name: &str) -> Option<Node<'t>> {
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        if n.kind() == "function_definition" {
            let id = n
                .child_by_field_name("declarator")
                .and_then(|d| d.child_by_field_name("declarator"));
            if id.is_some_and(|i| text(i, src) == name) {
                return Some(n);
            }
        }
        let mut c = n.walk();
        stack.extend(n.children(&mut c));
    }
    None
}

pub(crate) fn pick_compute(raw: &[(String, PShape)]) -> E {
    let types = raw.iter().filter_map(|(_, s)| match s {
        PShape::Buffer(t, _)
        | PShape::VecBuffer(t, _, _)
        | PShape::Scalar(t)
        | PShape::Vector(t, _) => Some(*t),
        PShape::Laid(_, _, t) => *t,
        PShape::Struct(_) => None,
        PShape::Texture(_) => Some(E::F32),
        PShape::Surface(spec) => Some(spec.texel),
    });
    // a compute float is `F32` or `F64`; a narrow float (`half`) is an element type, never the compute type
    let mut types = types.collect::<Vec<_>>();
    if let Some(f) = types.iter().find(|t| matches!(t, E::F32 | E::F64)) {
        return *f;
    }
    // a narrow float anywhere (`__half* dst`) makes the kernel float arithmetic: its literals are `float`, not the type of a
    // leading byte buffer (`const void* vx`)
    if types.iter().any(|t| matches!(t, E::F16 | E::Bf16)) {
        return E::F32;
    }
    let first_buffer = raw.iter().find_map(|(_, s)| match s {
        PShape::Buffer(t, _) | PShape::VecBuffer(t, _, _) => Some(*t),
        PShape::Scalar(_)
        | PShape::Vector(..)
        | PShape::Struct(_)
        | PShape::Laid(..)
        | PShape::Texture(_)
        | PShape::Surface(_) => None,
    });
    types.clear();
    match first_buffer {
        Some(E::F16 | E::Bf16) => E::F32,
        Some(t) => t,
        None => E::I32,
    }
}
