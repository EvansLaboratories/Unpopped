// SPDX-License-Identifier: MIT OR Apache-2.0
//! Aliases and specialisation instances of the template expander: local alias arguments, member aliases, instance naming (split out of `templates.rs`, ROADMAP U39 slice C2).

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
        .map(|a| text(a, src).trim().to_string())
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
    let subs = bind_explicit(&params, given)?;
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
    inst.text.push_str(&substitute(&body[..a], &subs));
    inst.text.push_str(&name);
    inst.text.push_str(&substitute(&body[b..], &subs));
    inst.by_key.insert(key, name.clone());
    Some(name)
}
