// SPDX-License-Identifier: MIT OR Apache-2.0
//! Class templates (ROADMAP U38b-1): a use with explicit arguments becomes a plain instantiated struct; explicit and partial
//! specialisations, member specialisations and pattern matching (split out of `templates.rs`, ROADMAP U39 slice C2).

use super::template_alias::resolve_alias;
use super::templates::*;
use super::{KernelLiftError, text};
use std::collections::HashMap;
use tree_sitter::{Node, Tree};

/// A class template of the file: its primary definition, or a partial or explicit specialisation with its pattern arguments.
pub(super) struct ClassTemplate<'t> {
    pub(super) spec: Node<'t>,
    pub(super) decl: Node<'t>,
    pub(super) name: Node<'t>,
    pub(super) pattern: Option<Vec<String>>,
}

/// Replace every use of a class template with explicit arguments (`vec_t<float, 128>`) by a **plain struct** that is the template
/// instantiated with them (`vec_t__t0`), appended to the source: the explicit specialisation or partial specialisation whose
/// pattern matches (`template <size_t n> struct vec_t<float, n>` matches `vec_t<float, 128>` with `n` = 128), else the primary
/// template. The instance is then walked like any struct, its member functions included. Repeats until no use is left (an
/// instance can itself name another instance). A use inside another template's body is left for that template's own
/// instantiation; a use that matches nothing is left and declines at its use.
///
/// # Errors
/// A chain of instantiations deeper than [`MAX_ROUNDS`], or a source that stops parsing.
pub(super) fn expand_types(
    parse: fn(&str) -> Option<Tree>,
    mut src: String,
    anchor: &mut usize,
) -> Res<String> {
    let mut inst = Instances::default();
    for _ in 0..MAX_TYPE_ROUNDS {
        let tree = parse(&src).ok_or(KernelLiftError::SyntaxError { line: 0 })?;
        let edits = type_edits(&tree, &src, &mut inst);
        if edits.is_empty() {
            return Ok(src);
        }
        super::templates::apply_edits(&mut src, edits, &std::mem::take(&mut inst.text), anchor);
    }
    decline(format!(
        "class templates nested deeper than {MAX_TYPE_ROUNDS} levels"
    ))
}

pub(super) fn type_edits(
    tree: &Tree,
    src: &str,
    inst: &mut Instances,
) -> Vec<(usize, usize, String)> {
    let mut primary: HashMap<String, ClassTemplate<'_>> = HashMap::new();
    let mut specs: HashMap<String, Vec<ClassTemplate<'_>>> = HashMap::new();
    let mut uses: Vec<Node<'_>> = Vec::new();
    let mut members: HashMap<String, Vec<MemberDef>> = HashMap::new();
    let mut stack = vec![tree.root_node()];
    while let Some(n) = stack.pop() {
        match n.kind() {
            // generic code (a function or class template) is instantiated as a whole, not rewritten in place
            "template_declaration" => {
                register_class(n, src, &mut primary, &mut specs);
                register_member_specialization(n, src, &mut members);
                continue;
            }
            "template_type" => {
                uses.push(n);
                continue;
            }
            _ => {}
        }
        let mut c = n.walk();
        stack.extend(n.children(&mut c));
    }
    let defs = ClassDefs {
        primary: &primary,
        specs: &specs,
        members: &members,
    };
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    for u in uses {
        let (Some(name), Some(args)) = (
            u.child_by_field_name("name"),
            u.child_by_field_name("arguments"),
        ) else {
            continue;
        };
        let class = text(name, src);
        let mut given = template_args(args, src);
        given = given.iter().map(|g| resolve_alias(u, g, src)).collect();
        if let Some(instance) = class_instance(src, class, &given, &defs, inst) {
            edits.push((u.start_byte(), u.end_byte(), instance));
        }
    }
    edits.sort_by_key(|e| e.0);
    edits
}

/// The children and grandchildren of a template declaration, where its class or struct specifier sits.
pub(super) fn class_candidates<'t>(decl: Node<'t>) -> Vec<Node<'t>> {
    let mut c = decl.walk();
    let mut cands: Vec<Node<'t>> = decl.named_children(&mut c).collect();
    let mut deeper: Vec<Node<'t>> = Vec::new();
    for k in &cands {
        let mut c2 = k.walk();
        deeper.extend(k.named_children(&mut c2));
    }
    cands.extend(deeper);
    cands
}

/// Registers the class (or struct) a template declaration defines, if it defines one: a primary template, or a specialisation
/// keyed by its class name with its pattern arguments.
pub(super) fn register_class<'t>(
    decl: Node<'t>,
    src: &str,
    primary: &mut HashMap<String, ClassTemplate<'t>>,
    specs: &mut HashMap<String, Vec<ClassTemplate<'t>>>,
) {
    let cands = class_candidates(decl);
    for n in cands {
        if !matches!(n.kind(), "struct_specifier" | "class_specifier") {
            continue;
        }
        let (Some(name), Some(_)) = (n.child_by_field_name("name"), n.child_by_field_name("body"))
        else {
            continue;
        };
        if name.kind() == "template_type" {
            let key = name
                .child_by_field_name("name")
                .map(|k| text(k, src).to_string());
            let pattern = name
                .child_by_field_name("arguments")
                .map(|a| template_args(a, src));
            if let (Some(key), Some(pattern)) = (key, pattern) {
                specs.entry(key).or_default().push(ClassTemplate {
                    spec: n,
                    decl,
                    name,
                    pattern: Some(pattern),
                });
            }
        } else {
            primary.insert(
                text(name, src).to_string(),
                ClassTemplate {
                    spec: n,
                    decl,
                    name,
                    pattern: None,
                },
            );
        }
        return;
    }
}

/// An out-of-class definition of a member of an explicit specialisation of a class template, as an in-class one.
pub(super) struct MemberDef {
    pub(super) name: String,
    pub(super) text: String,
}

/// The definition, its qualified declarator, the member's name and the class-use key (`AccMin<float>`) of an explicit member
/// specialisation; `None` for any other shape.
pub(super) fn member_specialization_site<'t>(
    decl: Node<'t>,
    src: &str,
) -> Option<(Node<'t>, Node<'t>, Node<'t>, String)> {
    let mut c = decl.walk();
    let def = decl
        .named_children(&mut c)
        .find(|k| k.kind() == "function_definition")?;
    let q = def
        .child_by_field_name("declarator")
        .filter(|d| d.kind() == "function_declarator")
        .and_then(|fd| fd.child_by_field_name("declarator"))
        .filter(|d| d.kind() == "qualified_identifier")?;
    let (Some(scope), Some(name)) = (
        q.child_by_field_name("scope"),
        q.child_by_field_name("name"),
    ) else {
        return None;
    };
    let (Some(cname), Some(args)) = (
        scope
            .child_by_field_name("name")
            .filter(|_| scope.kind() == "template_type"),
        scope.child_by_field_name("arguments"),
    ) else {
        return None;
    };
    let key = format!(
        "{}<{}>",
        text(cname, src),
        template_args(args, src)
            .iter()
            .map(|g| canonical_arg(g))
            .collect::<Vec<_>>()
            .join(",")
    );
    Some((def, q, name, key))
}

/// `template <> float AccMin<float>::identity() { ... }`: keyed by the class use it names (`AccMin<float>`), with the qualifier removed.
pub(super) fn register_member_specialization(
    decl: Node<'_>,
    src: &str,
    out: &mut HashMap<String, Vec<MemberDef>>,
) {
    // only `template <>`: a partial member specialisation is not modelled
    let Ok(Some((_, params))) = params_of_decl(decl, src) else {
        return;
    };
    if !params.is_empty() {
        return;
    }
    let Some((def, q, name, key)) = member_specialization_site(decl, src) else {
        return;
    };
    let body = format!(
        "{}{}{}",
        &src[def.start_byte()..q.start_byte()],
        text(name, src),
        &src[q.end_byte()..def.end_byte()]
    );
    out.entry(key).or_default().push(MemberDef {
        name: text(name, src).to_string(),
        text: body,
    });
}

/// Whether `body` (a class body) declares `name` as a `static` member: the statement holding `name(` mentions `static`.
pub(super) fn declared_static(body: &str, name: &str) -> bool {
    let needle = format!("{name}(");
    body.match_indices(&needle).any(|(i, _)| {
        let before = &body[..i];
        if before
            .chars()
            .next_back()
            .is_some_and(|c| c.is_alphanumeric() || c == '_')
        {
            return false;
        }
        let start = before.rfind([';', '{', '}']).map_or(0, |p| p + 1);
        before[start..].contains("static")
    })
}

/// The texts of a template argument list, trimmed.
pub(super) fn template_args(list: Node<'_>, src: &str) -> Vec<String> {
    let mut c = list.walk();
    list.named_children(&mut c)
        .map(|a| text(a, src).trim().to_string())
        .collect()
}

/// `x` without whitespace and without any outer parentheses that enclose the whole text (an argument substituted as `(128)` or
/// `((128))` equals `128`; `(a)+(b)` keeps its parentheses).
pub(super) fn bare(x: &str) -> String {
    let mut s: String = x.split_whitespace().collect();
    loop {
        let Some(inner) = s.strip_prefix('(').and_then(|r| r.strip_suffix(')')) else {
            return s;
        };
        // the opening parenthesis must close at the very end, not earlier
        let mut depth = 0i32;
        let encloses = inner.chars().all(|c| {
            depth += i32::from(c == '(') - i32::from(c == ')');
            depth >= 0
        }) && depth == 0;
        if !encloses {
            return s;
        }
        s = inner.to_string();
    }
}

/// The value of a template argument written as a literal (`7`, `(-1)`, `true`).
fn value_of(x: &str) -> Option<i128> {
    let x = bare(x);
    // a typed parameter's value is substituted as `((unsigned)(7))`
    if let Some((cast, value)) = x.strip_prefix('(').and_then(|r| r.split_once(")("))
        && cast
            .chars()
            .all(|c| c.is_alphanumeric() || c == '_' || c == ':')
        && cast != "bool"
    {
        return value_of(value.strip_suffix(')')?);
    }
    match x.as_str() {
        "true" => Some(1),
        "false" => Some(0),
        s => s.parse().ok().or_else(|| fold_int(s)),
    }
}

/// The value of an `int` constant expression of decimal literals, `+ - * / %`, unary signs and parentheses (`2 + 2`, `(8 / 2) - 1`),
/// as C evaluates it: every operand and result must fit `int` and `/`, `%` by zero have no value, so anything else is `None` (the
/// caller then leaves the use undecided, as for a name).
fn fold_int(s: &str) -> Option<i128> {
    fn expr(t: &[u8], i: &mut usize) -> Option<i128> {
        let mut v = term(t, i)?;
        while let Some(&op) = t.get(*i).filter(|c| matches!(c, b'+' | b'-')) {
            *i += 1;
            let r = term(t, i)?;
            v = fit(if op == b'+' { v + r } else { v - r })?;
        }
        Some(v)
    }
    fn term(t: &[u8], i: &mut usize) -> Option<i128> {
        let mut v = atom(t, i)?;
        while let Some(&op) = t.get(*i).filter(|c| matches!(c, b'*' | b'/' | b'%')) {
            *i += 1;
            let r = atom(t, i)?;
            v = fit(match op {
                b'*' => v * r,
                _ if r == 0 => return None,
                b'/' => v / r,
                _ => v % r,
            })?;
        }
        Some(v)
    }
    fn atom(t: &[u8], i: &mut usize) -> Option<i128> {
        match *t.get(*i)? {
            b'(' => {
                *i += 1;
                let v = expr(t, i)?;
                (*t.get(*i)? == b')').then(|| *i += 1)?;
                Some(v)
            }
            b'-' => {
                *i += 1;
                fit(-atom(t, i)?)
            }
            b'+' => {
                *i += 1;
                atom(t, i)
            }
            b'0'..=b'9' => {
                let start = *i;
                while t.get(*i).is_some_and(u8::is_ascii_digit) {
                    *i += 1;
                }
                fit(std::str::from_utf8(&t[start..*i]).ok()?.parse().ok()?)
            }
            _ => None,
        }
    }
    fn fit(v: i128) -> Option<i128> {
        i32::try_from(v).ok().map(i128::from)
    }
    let t = s.as_bytes();
    let mut i = 0;
    let v = expr(t, &mut i)?;
    (i == t.len()).then_some(v)
}

/// A template argument as specialisations are matched: a literal by its value, an integer type by one of its spellings
/// (`uint32_t` is `unsigned`), anything else by its text.
pub(super) fn canonical_arg(x: &str) -> String {
    value_of(x).map_or_else(|| one_spelling(bare(x)), |v| v.to_string())
}

/// The one spelling of an integer type, `x` having no whitespace. `long` and `size_t` differ between targets and stay.
fn one_spelling(x: String) -> String {
    let name = x.strip_prefix("std::").unwrap_or(&x);
    let one = match name {
        "int32_t" | "signed" | "signedint" => "int",
        "unsignedint" | "uint32_t" | "uint" => "unsigned",
        "shortint" | "int16_t" => "short",
        "uint16_t" => "unsignedshort",
        "int8_t" => "signedchar",
        "uint8_t" => "unsignedchar",
        "int64_t" | "longlongint" => "longlong",
        "uint64_t" => "unsignedlonglong",
        _ => return x,
    };
    one.to_string()
}

/// Whether a specialisation that names a value cannot be told from `given` by the text (`g<K>`, `g<1 - 1>` against `g<0>`).
/// Picking the primary template then could run the wrong body, so the caller leaves the use unexpanded and it declines.
pub(super) fn undecidable<'a>(
    pattern: impl IntoIterator<Item = &'a str>,
    given: &[String],
) -> bool {
    pattern.into_iter().zip(given).any(|(p, g)| {
        (value_of(p).is_some() && value_of(g).is_none()) || g.starts_with("typename ")
    })
}

/// The bindings a specialisation's pattern gives for `given`, and how many pattern arguments were fixed (not parameters); `None`
/// when it does not match.
pub(super) fn match_pattern(
    params: &[TParam],
    pattern: &[String],
    given: &[String],
) -> Option<(Vec<(String, String)>, usize)> {
    if pattern.len() != given.len() {
        return None;
    }
    let mut subs: Vec<(String, String)> = Vec::new();
    let mut fixed = 0;
    for (pat, giv) in pattern.iter().zip(given) {
        match params.iter().find(|p| p.name == *pat) {
            Some(p) => {
                let v = if p.is_type {
                    giv.clone()
                } else {
                    p.value_text(format!("({})", bare(giv)), &subs)
                };
                match subs.iter().find(|(n, _)| n == pat) {
                    Some((_, old)) if bare(old) != bare(&v) => return None,
                    Some(_) => {}
                    None => subs.push((pat.clone(), v)),
                }
            }
            None if canonical_arg(pat) == canonical_arg(giv) => fixed += 1,
            None => return None,
        }
    }
    Some((subs, fixed))
}

/// The class-template tables one expansion round reads: the primary templates, the specialisations and the member definitions.
#[derive(Clone, Copy)]
pub(super) struct ClassDefs<'a, 't> {
    pub(super) primary: &'a HashMap<String, ClassTemplate<'t>>,
    pub(super) specs: &'a HashMap<String, Vec<ClassTemplate<'t>>>,
    pub(super) members: &'a HashMap<String, Vec<MemberDef>>,
}

/// The name of the class template `class` instantiated with `given`, creating the plain struct on first use.
pub(super) fn class_instance(
    src: &str,
    class: &str,
    given: &[String],
    defs: &ClassDefs<'_, '_>,
    inst: &mut Instances,
) -> Option<String> {
    let ClassDefs {
        primary,
        specs,
        members,
    } = *defs;
    let key = format!(
        "{class}<{}>",
        given
            .iter()
            .map(|g| canonical_arg(g))
            .collect::<Vec<_>>()
            .join(",")
    );
    if let Some(n) = inst.by_key.get(&key) {
        return Some(n.clone());
    }
    let (ct, subs) = pick_class_template(class, given, (primary, specs), src)?;
    let name = format!("{class}__t{}", inst.by_key.len());
    let (spec, id) = (ct.spec, ct.name);
    inst.text.push('\n');
    inst.text
        .push_str(&substitute(&src[spec.start_byte()..id.start_byte()], &subs));
    inst.text.push_str(&name);
    let mut body = substitute(&src[id.end_byte()..spec.end_byte()], &subs);
    // out-of-class definitions of this instance's members (`template <> float AccMin<float>::identity() { .. }`) go inside it
    if let (Some(defs), Some(close)) = (members.get(&key), body.rfind('}')) {
        let mut extra = String::new();
        for d in defs {
            if declared_static(&body, &d.name) && !d.text.trim_start().starts_with("static") {
                extra.push_str("static ");
            }
            extra.push_str(&d.text);
            extra.push('\n');
        }
        body.insert_str(close, &extra);
    }
    inst.text.push_str(&body);
    inst.text.push(';');
    inst.by_key.insert(key, name.clone());
    Some(name)
}

/// Positional arguments to parameters (a non-type value parenthesised), the rest from defaults; `None` when there are too many
/// arguments or a parameter has neither.
pub(super) fn bind_explicit(params: &[TParam], given: &[String]) -> Option<Vec<(String, String)>> {
    if given.len() > params.len() {
        return None;
    }
    let mut subs = Vec::with_capacity(params.len());
    for (i, p) in params.iter().enumerate() {
        let v = match given.get(i) {
            Some(a) if p.is_type => a.clone(),
            Some(a) => format!("({})", bare(a)),
            // a default may name an earlier parameter (`template <int N, bool B = N>`)
            None => substitute(p.default.as_deref()?, &subs),
        };
        let v = p.value_text(v, &subs);
        subs.push((p.name.clone(), v));
    }
    Some(subs)
}
