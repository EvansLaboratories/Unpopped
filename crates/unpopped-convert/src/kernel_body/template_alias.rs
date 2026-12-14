// SPDX-License-Identifier: MIT OR Apache-2.0
//! Aliases and specialisation instances of the template expander: local alias arguments, member aliases, instance naming (split out of `templates.rs`, ROADMAP U39 slice C2).

use super::class_templates::canonical_arg;
use super::class_templates::*;
use super::templates::*;
use super::text;
use std::collections::HashMap;
use tree_sitter::Node;

/// `ident` when it names a `using ident = <type>;` of the function around `call`, declared before it: that type's text. A type written
/// `typename C<args>::member` is read one step through the class template `C` for those arguments (the specialisation that matches,
/// else the primary), taking its own `using member = X;` or `typedef X member;` with the class's parameters substituted.
pub(crate) fn local_alias_arg(
    call: Node<'_>,
    ident: &str,
    src: &str,
    (primary, specs): (
        &HashMap<String, ClassTemplate<'_>>,
        &HashMap<String, Vec<ClassTemplate<'_>>>,
    ),
) -> Option<String> {
    if ident.is_empty() || !ident.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return None;
    }
    let written = alias_written(call, ident, src)?;
    let Some((head, member)) = written
        .trim_start_matches("typename ")
        .trim()
        .rsplit_once("::")
    else {
        return Some(written);
    };
    let (class, inner) = head.trim().split_once('<')?;
    let given: Vec<String> = inner
        .strip_suffix('>')?
        .split(',')
        .map(|g| g.trim().to_string())
        .collect();
    let (ct, subs) = pick_class_template(class.trim(), &given, (primary, specs), src)?;
    member_alias(ct, member.trim(), &subs, src)
}

/// `written` with the `using` or `typedef` names in scope before `at` followed to what they name (function, namespace or file
/// scope, the nearest first). Anything that is not such a name is returned as written.
pub(crate) fn resolve_alias(at: Node<'_>, written: &str, src: &str) -> String {
    let mut name = written.to_string();
    // a chain of aliases, bounded so a self-referring one stops
    for _ in 0..8 {
        match scoped_alias(at, &name, src) {
            Some(next) => name = next,
            None => break,
        }
    }
    name
}

/// The type the nearest `using ident = ...;` or `typedef ... ident;` before `at` gives `ident`.
fn scoped_alias(at: Node<'_>, ident: &str, src: &str) -> Option<String> {
    let scopes = std::iter::successors(at.parent(), Node::parent);
    for scope in scopes {
        let mut c = scope.walk();
        let found = scope
            .named_children(&mut c)
            .take_while(|n| n.start_byte() < at.start_byte())
            .filter_map(|n| {
                let name = match n.kind() {
                    "alias_declaration" => n.child_by_field_name("name"),
                    "type_definition" => n.child_by_field_name("declarator"),
                    _ => None,
                }?;
                (text(name, src) == ident).then(|| n.child_by_field_name("type"))?
            })
            .last();
        if let Some(t) = found {
            return Some(text(t, src).trim().to_string());
        }
    }
    None
}

/// The text of the `using ident = ...;` written before `call` in its enclosing function.
pub(crate) fn alias_written(call: Node<'_>, ident: &str, src: &str) -> Option<String> {
    let mut p = call.parent();
    let func = loop {
        match p {
            Some(n) if n.kind() == "function_definition" => break n,
            Some(n) => p = n.parent(),
            None => return None,
        }
    };
    let mut stack = vec![func.child_by_field_name("body")?];
    let mut written = None;
    while let Some(n) = stack.pop() {
        if n.kind() == "alias_declaration"
            && n.end_byte() <= call.start_byte()
            && n.child_by_field_name("name").map(|x| text(x, src)) == Some(ident)
        {
            written = n
                .child_by_field_name("type")
                .map(|t| text(t, src).trim().to_string());
            break;
        }
        let mut c = n.walk();
        stack.extend(n.children(&mut c));
    }
    written
}

/// The type the class body gives `member` (a `using` or `typedef`), with the parameters substituted.
pub(crate) fn member_alias(
    ct: &ClassTemplate<'_>,
    member: &str,
    subs: &[(String, String)],
    src: &str,
) -> Option<String> {
    let body = ct.spec.child_by_field_name("body")?;
    let mut c = body.walk();
    for k in body.named_children(&mut c) {
        let (name, ty) = match k.kind() {
            "alias_declaration" => (k.child_by_field_name("name"), k.child_by_field_name("type")),
            "type_definition" => (
                k.child_by_field_name("declarator"),
                k.child_by_field_name("type"),
            ),
            _ => continue,
        };
        if let (Some(name), Some(ty)) = (name, ty)
            && text(name, src) == member
        {
            return Some(substitute(text(ty, src).trim(), subs));
        }
    }
    None
}

/// `name<a,b>` of an explicit specialisation's declarator, spelled as a call's key is.
pub(crate) fn specialisation_key(id: Node<'_>, src: &str) -> Option<String> {
    let name = text(id.child_by_field_name("name")?, src);
    let args = id.child_by_field_name("arguments")?;
    let mut c = args.walk();
    let parts: Vec<String> = args
        .named_children(&mut c)
        .map(|a| canonical_arg(text(a, src).trim()))
        .collect();
    Some(format!("{name}<{}>", parts.join(",")))
}

/// An explicit specialisation as a plain function (its declarator `f<double>` renamed to the instance's name).
pub(crate) fn specialisation_instance(
    src: &str,
    def: Node<'_>,
    id: Node<'_>,
    key: &str,
    inst: &mut Instances,
) -> Option<String> {
    if let Some(n) = inst.by_key.get(key) {
        return Some(n.clone());
    }
    let name = format!(
        "{}__t{}",
        text(id.child_by_field_name("name")?, src),
        inst.by_key.len()
    );
    let (a, b) = (
        id.start_byte() - def.start_byte(),
        id.end_byte() - def.start_byte(),
    );
    let body = &src[def.start_byte()..def.end_byte()];
    inst.text.push('\n');
    inst.text.push_str(&body[..a]);
    inst.text.push_str(&name);
    inst.text.push_str(&body[b..]);
    inst.by_key.insert(key.to_string(), name.clone());
    Some(name)
}

/// The name of `helper` instantiated with `given`, creating it on first use; `None` when the arguments do not fit.
pub(crate) fn instance_of(
    src: &str,
    def: Node<'_>,
    helper: &str,
    given: &[String],
    inst: &mut Instances,
) -> Option<String> {
    let key = format!("{helper}<{}>", given.join(","));
    if let Some(n) = inst.by_key.get(&key) {
        return Some(n.clone());
    }
    let (decl, params) = params_of(def, src).ok().flatten()?;
    // trailing `typename`s with no argument and no default are left for the call to deduce: the instance stays a template
    // over them
    let written = params.len()
        - params
            .iter()
            .skip(given.len())
            .rev()
            .take_while(|p| p.is_type && p.default.is_none())
            .count();
    let (bound, deduced) = params.split_at(written);
    if !deduced.is_empty() && names_in_template_arguments(def, src, deduced) {
        return None;
    }
    let subs = bind_explicit(bound, given)?;
    let id = def
        .child_by_field_name("declarator")?
        .child_by_field_name("declarator")?;
    let name = format!("{helper}__t{}", inst.by_key.len());
    let body = &src[def.start_byte()..decl.end_byte()];
    let (a, b) = (
        id.start_byte() - def.start_byte(),
        id.end_byte() - def.start_byte(),
    );
    inst.text.push('\n');
    if !deduced.is_empty() {
        let list: Vec<String> = deduced
            .iter()
            .map(|p| format!("typename {}", p.name))
            .collect();
        inst.text
            .push_str(&format!("template <{}>\n", list.join(", ")));
    }
    inst.text.push_str(&substitute(&body[..a], &subs));
    inst.text.push_str(&name);
    inst.text.push_str(&substitute(&body[b..], &subs));
    inst.by_key.insert(key, name.clone());
    Some(name)
}

/// Whether `def` writes one of `params` inside a `<...>` list (`g<T>(x)`): substituting the other parameters would leave that
/// call to be instantiated with the bare name.
fn names_in_template_arguments(def: Node<'_>, src: &str, params: &[TParam]) -> bool {
    let mut stack = vec![def];
    while let Some(n) = stack.pop() {
        if n.kind() == "template_argument_list"
            && text(n, src)
                .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .any(|w| params.iter().any(|p| p.name == w))
        {
            return true;
        }
        let mut c = n.walk();
        stack.extend(n.children(&mut c));
    }
    false
}
