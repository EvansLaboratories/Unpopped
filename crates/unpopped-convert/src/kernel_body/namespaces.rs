// SPDX-License-Identifier: MIT OR Apache-2.0
//! Names declared in more than one namespace (ROADMAP U77). The walker indexes functions, structs, enums and aliases by their
//! short names, so a kernel that reaches such a name declines rather than take one namespace's declaration for another's.
//! Constants are indexed by their qualified names and looked up from the namespace of the use, as C++ looks them up.

use super::text;
use std::collections::{HashMap, HashSet};
use tree_sitter::Node;

/// The namespaces around `n`, outermost first. Anonymous and `inline` namespaces are left out: their members are visible outside.
pub(super) fn path<'a>(n: Node<'_>, src: &'a str) -> Vec<&'a str> {
    let mut out = Vec::new();
    let mut up = n.parent();
    while let Some(p) = up {
        if p.kind() == "namespace_definition"
            && !text(p, src).trim_start().starts_with("inline")
            && let Some(name) = p.child_by_field_name("name")
        {
            out.splice(0..0, text(name, src).split("::").map(str::trim));
        }
        up = p.parent();
    }
    out
}

/// The key among `keys` (qualified names) that `name`, used at `at`, means: its own namespace first, then each enclosing one, then
/// the only declaration of that name anywhere (a `using`). `Err` when several would do.
pub(super) fn resolve<'k, V>(
    keys: &'k HashMap<String, V>,
    name: &str,
    at: Node<'_>,
    src: &str,
) -> Result<Option<&'k str>, ()> {
    if let Some(global) = name.strip_prefix("::") {
        return Ok(keys.get_key_value(global).map(|(k, _)| k.as_str()));
    }
    let chain = path(at, src);
    for depth in (0..=chain.len()).rev() {
        let mut full = chain[..depth].to_vec();
        full.push(name);
        if let Some((k, _)) = keys.get_key_value(&full.join("::")) {
            return Ok(Some(k));
        }
    }
    let suffix = format!("::{name}");
    let mut hits = keys.keys().filter(|k| k.ends_with(&suffix));
    match (hits.next(), hits.next()) {
        (one, None) => Ok(one.map(String::as_str)),
        _ => Err(()),
    }
}

/// One namespace-scope declaration.
struct Decl<'t> {
    node: Node<'t>,
    place: String,
    constant: bool,
}

type Decls<'t> = HashMap<String, Vec<Decl<'t>>>;

/// Whether `name` means different things in different namespaces. Aliases written the same way everywhere do not.
fn collides(decls: &[Decl<'_>], constant: bool, src: &str) -> bool {
    let mut same_kind = decls.iter().filter(|d| d.constant == constant);
    let Some(first) = same_kind.next() else {
        return false;
    };
    let alias = |d: &Decl<'_>| matches!(d.node.kind(), "alias_declaration" | "type_definition");
    same_kind.any(|d| {
        d.place != first.place
            && !(alias(d) && alias(first) && text(d.node, src) == text(first.node, src))
    })
}

/// The first name reached from `kernel` whose meaning depends on the namespace in a way the walker cannot follow.
pub(super) fn ambiguity<'t>(
    root: Node<'t>,
    kernel: Node<'t>,
    src: &str,
) -> Option<(String, usize)> {
    let mut decls = Decls::new();
    collect(root, src, &mut decls);
    let mut clash = None;
    reach(&decls, kernel, src, &mut |name, found, n, template| {
        let used = n.parent().is_some_and(|p| p.kind() == "using_declaration");
        if clash.is_none()
            && (collides(found, false, src) || ((template || used) && collides(found, true, src)))
        {
            clash = Some((name.to_string(), n.start_position().row + 1));
        }
    });
    clash
}

/// The file-scope variable declarations `kernel` reaches whose names are declared once, in the order first reached.
pub(super) fn reached_constants<'t>(root: Node<'t>, kernel: Node<'t>, src: &str) -> Vec<Node<'t>> {
    let mut decls = Decls::new();
    collect(root, src, &mut decls);
    let mut out: Vec<Node<'t>> = Vec::new();
    reach(&decls, kernel, src, &mut |_, found, _, _| {
        if let [one] = found
            && one.constant
            && !out.contains(&one.node)
        {
            out.push(one.node);
        }
    });
    out
}

/// Calls `visit` for every use, in `kernel` or in a declaration it reaches, of a namespace-scope name: the name, what declares
/// it, the use, and whether the use is inside a template.
fn reach<'t>(
    decls: &Decls<'t>,
    kernel: Node<'t>,
    src: &str,
    visit: &mut dyn FnMut(&str, &[Decl<'t>], Node<'t>, bool),
) {
    let mut seen: HashSet<usize> = HashSet::new();
    let mut work = vec![kernel];
    while let Some(start) = work.pop() {
        // a template's instance is rebuilt beside the kernel, away from the namespace its constants resolve in
        let template = start
            .parent()
            .is_some_and(|p| p.kind() == "template_declaration");
        let mut stack = vec![start];
        while let Some(n) = stack.pop() {
            let mut c = n.walk();
            stack.extend(n.children(&mut c));
            if !matches!(n.kind(), "identifier" | "type_identifier") {
                continue;
            }
            let name = text(n, src);
            let Some(found) = decls.get(name) else {
                continue;
            };
            visit(name, found, n, template);
            work.extend(found.iter().map(|d| d.node).filter(|d| seen.insert(d.id())));
        }
    }
}

/// Every namespace-scope declaration under `n`, by short name.
fn collect<'t>(n: Node<'t>, src: &str, out: &mut Decls<'t>) {
    let constant = n.kind() == "declaration";
    let names = declares(n, src);
    if !names.is_empty() {
        let place = path(n, src).join("::");
        for name in names {
            let entry = out.entry(text(name, src).to_string()).or_default();
            entry.push(Decl {
                node: n,
                place: place.clone(),
                constant,
            });
        }
    }
    if !matches!(
        n.kind(),
        "function_definition" | "struct_specifier" | "class_specifier" | "declaration"
    ) {
        let mut c = n.walk();
        for child in n.named_children(&mut c) {
            collect(child, src, out);
        }
    }
}

/// The names `n` itself declares (a definition: a forward declaration of a struct or enum declares nothing here).
fn declares<'t>(n: Node<'t>, src: &str) -> Vec<Node<'t>> {
    match n.kind() {
        "function_definition" | "type_definition" => declared_name(n).into_iter().collect(),
        "struct_specifier" | "class_specifier" | "alias_declaration" | "enum_specifier" => {
            let defined =
                n.kind() == "alias_declaration" || n.child_by_field_name("body").is_some();
            let named = n
                .child_by_field_name("name")
                .filter(|k| defined && k.kind() == "type_identifier");
            named.into_iter().chain(enumerators(n, src)).collect()
        }
        "declaration" => {
            let mut c = n.walk();
            n.children_by_field_name("declarator", &mut c)
                .filter_map(declared_name)
                .collect()
        }
        _ => Vec::new(),
    }
}

/// The name at the bottom of a definition's declarator, unless it is qualified (an out-of-line member).
fn declared_name(n: Node<'_>) -> Option<Node<'_>> {
    let mut d = n.child_by_field_name("declarator")?;
    loop {
        if matches!(d.kind(), "identifier" | "type_identifier") {
            return Some(d);
        }
        d = d.child_by_field_name("declarator")?;
    }
}

/// The names an unscoped `enum` puts in its namespace.
fn enumerators<'t>(n: Node<'t>, src: &str) -> Vec<Node<'t>> {
    let scoped = text(n, src).strip_prefix("enum").is_some_and(|r| {
        r.trim_start().starts_with("class") || r.trim_start().starts_with("struct")
    });
    if n.kind() != "enum_specifier" || scoped {
        return Vec::new();
    }
    let Some(body) = n.child_by_field_name("body") else {
        return Vec::new();
    };
    let mut c = body.walk();
    body.named_children(&mut c)
        .filter_map(|e| e.child_by_field_name("name"))
        .collect()
}
