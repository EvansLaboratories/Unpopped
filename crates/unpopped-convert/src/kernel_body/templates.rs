// SPDX-License-Identifier: MIT OR Apache-2.0
//! Template instantiation from the caller (ROADMAP U19 census slice 1, `docs/options-u19-census.md`: 391 kernels stopped on
//! "template"). A `template <typename T, int N> __global__ void k(...)` is not a kernel until its parameters have values, and a
//! CUDA source does not carry them (the host launch's instantiation does), so the caller gives them
//! (`LiftContext::with_type`, `with_const`). The substitution is **textual, inside the kernel's own `template` declaration only**
//! (a helper template elsewhere in the file keeps its own `T`), whole identifiers only, line numbers unchanged; the result is
//! re-parsed. A parameter with no argument takes its default, and one with neither declines by name. An argument naming no
//! parameter declines too: a stale instantiation is a bug the caller should hear about, not a value to ignore.

use super::class_templates::*;
use super::context::LiftContext;
use super::template_alias::{
    instance_of, local_alias_arg, resolve_alias, specialisation_instance, specialisation_key,
};
use super::{KernelLiftError, text};
use std::collections::HashMap;
use tree_sitter::{Node, Tree};

pub(super) type Res<T> = Result<T, KernelLiftError>;

pub(super) fn decline<T>(what: String) -> Res<T> {
    Err(KernelLiftError::NotYetLifted {
        construct: what,
        line: 0,
    })
}

/// One template parameter of the kernel: its name and, when it has one, its default text.
pub(super) struct TParam {
    pub(super) name: String,
    pub(super) is_type: bool,
    /// A non-type parameter's declared type, with `using` and `typedef` names followed; empty for a type parameter.
    pub(super) ty: String,
    pub(super) default: Option<String>,
}

impl TParam {
    /// The text substituted for this parameter given `written`, keeping the parameter's type (textual substitution would
    /// give a number the type of its own spelling). For `bool`, an integer literal is `true` or `false` and any other
    /// expression is cast; for an unsigned or 64-bit type the value is cast, so `N - 1` wraps and `N * N` widens as in C.
    /// `earlier` are the substitutions of the parameters before this one, which its type may name (`template <class T, T N>`).
    pub(super) fn value_text(&self, written: String, earlier: &[(String, String)]) -> String {
        if self.is_type {
            return written;
        }
        let ty = substitute(&self.ty, earlier);
        if not_an_int(&ty) {
            return format!("(({ty})({written}))");
        }
        let bare = written.trim_matches(|c: char| c == '(' || c == ')' || c == ' ');
        match bare.parse::<i128>() {
            _ if ty != "bool" || matches!(bare, "true" | "false") => written,
            Ok(v) => (v != 0).to_string(),
            // an expression (`128 + 128`, `K`) converts when it is evaluated
            Err(_) => format!("((bool)({written}))"),
        }
    }
}

/// Whether arithmetic on a value of the type written `t` is not `int` arithmetic: the types `char` and `short` promote to
/// `int`, the unsigned 32-bit and the 64-bit ones do not.
fn not_an_int(t: &str) -> bool {
    let t = t.strip_prefix("std::").unwrap_or(t);
    let narrow = t.contains("char") || t.contains("short");
    !narrow
        && (t.contains("unsigned")
            || t.contains("long")
            || matches!(
                t,
                "uint"
                    | "ulong"
                    | "uint32_t"
                    | "uint64_t"
                    | "int64_t"
                    | "size_t"
                    | "uintptr_t"
                    | "intptr_t"
                    | "ptrdiff_t"
                    | "ssize_t"
            ))
}

/// The kernel's `template<...>` parameters, or `None` for a function that is not directly under a template declaration.
pub(super) fn params_of<'t>(func: Node<'t>, src: &str) -> Res<Option<(Node<'t>, Vec<TParam>)>> {
    let Some(decl) = func.parent().filter(|p| p.kind() == "template_declaration") else {
        return Ok(None);
    };
    params_of_decl(decl, src)
}

/// The entries of a template parameter or argument list: a comment inside it is a named node, and is not an entry.
pub(super) fn list_entries(list: Node<'_>) -> Vec<Node<'_>> {
    let mut c = list.walk();
    list.named_children(&mut c)
        .filter(|n| n.kind() != "comment")
        .collect()
}

/// The `template<...>` parameters of the template declaration `decl`.
pub(super) fn params_of_decl<'t>(
    decl: Node<'t>,
    src: &str,
) -> Res<Option<(Node<'t>, Vec<TParam>)>> {
    let Some(list) = decl.child_by_field_name("parameters") else {
        return Ok(None);
    };
    let mut out = Vec::new();
    for p in list_entries(list) {
        match template_param(decl, p, src)? {
            Some(t) => out.push(t),
            None => return decline("an unnamed template parameter".to_string()),
        }
    }
    Ok(Some((decl, out)))
}

/// One template parameter of `decl`'s parameter list; `None` when it has no name.
fn template_param(decl: Node<'_>, p: Node<'_>, src: &str) -> Res<Option<TParam>> {
    let field = |f: &str| p.child_by_field_name(f).map(|n| text(n, src).to_string());
    let value_type = || resolve_alias(decl, &field("type").unwrap_or_default(), src);
    Ok(match p.kind() {
        "type_parameter_declaration" => {
            let mut k = p.walk();
            let name = p
                .named_children(&mut k)
                .find(|n| n.kind() == "type_identifier")
                .map(|n| text(n, src).to_string());
            name.map(|name| TParam {
                name,
                is_type: true,
                ty: String::new(),
                default: None,
            })
        }
        "optional_type_parameter_declaration" => field("name").map(|name| TParam {
            name,
            is_type: true,
            ty: String::new(),
            default: field("default_type"),
        }),
        "parameter_declaration" => field("declarator").map(|name| TParam {
            name,
            is_type: false,
            ty: value_type(),
            default: None,
        }),
        "optional_parameter_declaration" => field("declarator").map(|name| TParam {
            name,
            is_type: false,
            ty: value_type(),
            default: field("default_value"),
        }),
        other => return decline(format!("the template parameter form `{other}`")),
    })
}

/// The text for each parameter, from the caller's arguments, then the defaults.
fn resolve(params: &[TParam], ctx: &LiftContext, kernel: &str) -> Res<Vec<(String, String)>> {
    for (n, _) in &ctx.type_args {
        if !params.iter().any(|p| p.is_type && &p.name == n) {
            return decline(format!(
                "the template type argument `{n}`: `{kernel}` has no type parameter of that name"
            ));
        }
    }
    for (n, _) in &ctx.const_args {
        if !params.iter().any(|p| !p.is_type && &p.name == n) {
            return decline(format!(
                "the template value argument `{n}`: `{kernel}` has no non-type parameter of that name"
            ));
        }
    }
    let mut out = Vec::new();
    for p in params {
        let given = if p.is_type {
            ctx.type_args
                .iter()
                .rev()
                .find(|(n, _)| *n == p.name)
                .map(|(_, t)| t.clone())
        } else {
            ctx.const_args
                .iter()
                .rev()
                .find(|(n, _)| *n == p.name)
                .map(|(_, v)| format!("({v})"))
        };
        // a default may name an earlier parameter (`template <int N, bool B = N>`): its value is substituted
        let default = p.default.as_deref().map(|d| substitute(d, &out));
        match given.or(default) {
            Some(v) => {
                let v = p.value_text(v, &out);
                out.push((p.name.clone(), v));
            }
            None => {
                let how = if p.is_type { "with_type" } else { "with_const" };
                return decline(format!(
                    "the template parameter `{}` of `{kernel}` has no value (give one with `LiftContext::{how}`)",
                    p.name
                ));
            }
        }
    }
    Ok(out)
}

/// `region` with every whole-identifier occurrence of a name replaced by its value (no newline is added or removed).
pub(super) fn substitute(region: &str, subs: &[(String, String)]) -> String {
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut out = String::with_capacity(region.len());
    let mut rest = region;
    while let Some(c) = rest.chars().next() {
        if word(c) {
            let end = rest.find(|c: char| !word(c)).unwrap_or(rest.len());
            let (id, tail) = rest.split_at(end);
            match subs.iter().find(|(n, _)| n == id) {
                Some((_, v)) => out.push_str(v),
                None => out.push_str(id),
            }
            rest = tail;
        } else {
            out.push(c);
            rest = &rest[c.len_utf8()..];
        }
    }
    out
}

/// The source with the kernel's template instantiated, `None` when the kernel is not a template and the caller gave no arguments.
pub(super) fn instantiate(
    src: &str,
    func: Node<'_>,
    kernel: &str,
    ctx: &LiftContext,
) -> Res<Option<String>> {
    let Some((decl, params)) = params_of(func, src)? else {
        if ctx.type_args.is_empty() && ctx.const_args.is_empty() {
            return Ok(None);
        }
        return decline(format!(
            "template arguments were given but `{kernel}` is not a template"
        ));
    };
    let subs = resolve(&params, ctx, kernel)?;
    // the header's own text (`template <typename T, int N = 4>`) is replaced by blanks: it has no meaning once instantiated
    let (start, end) = (decl.start_byte(), decl.end_byte());
    let body_start = func.start_byte();
    let header: String = src[start..body_start]
        .chars()
        .map(|c| if c == '\n' || c == '\r' { c } else { ' ' })
        .collect();
    let mut out = String::with_capacity(src.len());
    out.push_str(&src[..start]);
    out.push_str(&header);
    out.push_str(&substitute(&src[body_start..end], &subs));
    out.push_str(&src[end..]);
    Ok(Some(out))
}

// ---- calls with explicit template arguments (census slice 2) ----

/// Rounds of rewriting before a chain of template helpers is declined (each round resolves one nesting level).
const MAX_ROUNDS: usize = 16;

/// Rounds of class template rewriting: an argument's own parentheses are normalised so an instance key never grows.
pub(super) const MAX_TYPE_ROUNDS: usize = 16;

/// The instance each distinct `(helper, arguments)` became: a plain function appended to the source, so it is walked and inlined
/// like any other helper.
#[derive(Default)]
pub(super) struct Instances {
    pub(super) by_key: HashMap<String, String>,
    pub(super) text: String,
    pub(super) classes: super::class_templates::ClassUses,
}

/// Rewrite every call with explicit template arguments (`helper<float, 4>(x)`) to a **plain function** that is the helper
/// instantiated with those arguments (`helper__t0`), appended to the source; repeat until no such call is left (an instance can
/// itself call a template helper). A call whose helper is not a template defined in the file, or whose arguments do not fit its
/// parameters, is left as it is and declines at its use. Calls without explicit arguments (`helper(x)`, deduced) are not modelled.
///
/// # Errors
/// A chain of instantiations deeper than [`MAX_ROUNDS`], or a source that stops parsing.
pub(super) fn expand_calls(
    parse: fn(&str) -> Option<Tree>,
    mut src: String,
    anchor: &mut usize,
) -> Res<String> {
    let mut inst = Instances::default();
    for _ in 0..MAX_ROUNDS {
        let tree = parse(&src).ok_or(KernelLiftError::SyntaxError { line: 0 })?;
        let edits = call_edits(&tree, &src, &mut inst);
        if edits.is_empty() {
            return Ok(src);
        }
        apply_edits(&mut src, edits, &std::mem::take(&mut inst.text), anchor);
    }
    decline(format!(
        "template helper calls nested deeper than {MAX_ROUNDS} levels"
    ))
}

/// Apply `edits` (in source order, non-overlapping) to `src`, then add the instance `text` the edits named at `anchor`, the start of
/// the kernel, which moves with the edits before it. An instance added at the END of the text could land inside a region a syntax
/// error elsewhere in the file (a host-side kernel launch, an unexpanded macro call) had swallowed, and was then not read as
/// a struct or function at all; just before the kernel, everything above it still parses as it did.
pub(super) fn apply_edits(
    src: &mut String,
    edits: Vec<(usize, usize, String)>,
    text: &str,
    anchor: &mut usize,
) {
    for (start, end, name) in edits.into_iter().rev() {
        src.replace_range(start..end, &name);
        if end <= *anchor {
            *anchor = *anchor + name.len() - (end - start);
        }
    }
    let at = (*anchor).min(src.len());
    let mut block = text.to_string();
    if !block.is_empty() && !block.ends_with('\n') {
        block.push('\n');
    }
    src.insert_str(at, &block);
    *anchor = at + block.len();
}

/// The `f<T>` of a callee spelled `f<T>` or `ns::inner::f<T>` (a template helper is found by its last segment, since helpers
/// are collected by short name across namespaces).
fn template_callee(f: Node<'_>) -> Option<Node<'_>> {
    match f.kind() {
        "template_function" => Some(f),
        "qualified_identifier" => f.child_by_field_name("name").and_then(template_callee),
        _ => None,
    }
}

/// Function templates by name, explicit specialisations by key, and the calls with explicit template arguments.
fn collect_template_defs<'t>(
    tree: &'t Tree,
    src: &str,
) -> (
    HashMap<String, Node<'t>>,
    HashMap<String, (Node<'t>, Node<'t>)>,
    Vec<Node<'t>>,
    MemberTemplates<'t>,
) {
    let mut templates: HashMap<String, Node<'t>> = HashMap::new();
    let mut specs: HashMap<String, (Node<'t>, Node<'t>)> = HashMap::new();
    let mut calls: Vec<Node<'t>> = Vec::new();
    let mut members = HashMap::new();
    // names with more than one primary template: which one a call means depends on its arguments, so none is instantiated here
    let mut overloaded = Vec::new();
    let mut stack = vec![tree.root_node()];
    while let Some(n) = stack.pop() {
        match n.kind() {
            "function_definition" => {
                let id = n
                    .child_by_field_name("declarator")
                    .and_then(|d| d.child_by_field_name("declarator"));
                let is_template = n
                    .parent()
                    .is_some_and(|p| p.kind() == "template_declaration");
                if let (true, Some(id)) = (is_template, id) {
                    if id.kind() == "template_function" {
                        // an explicit specialisation (`template <> float f<double>(double)`): kept apart, keyed by its arguments
                        if let Some(key) = specialisation_key(id, src) {
                            specs.insert(key, (n, id));
                        }
                    } else if let Some(owner) = owning_struct(n, src) {
                        members.insert((owner.to_string(), text(id, src).to_string()), n);
                    } else if templates.insert(text(id, src).to_string(), n).is_some() {
                        overloaded.push(text(id, src).to_string());
                    }
                    continue;
                }
            }
            "call_expression"
                if n.child_by_field_name("function")
                    .and_then(template_callee)
                    .is_some() =>
            {
                calls.push(n);
            }
            _ => {}
        }
        let mut c = n.walk();
        stack.extend(n.children(&mut c));
    }
    for name in overloaded {
        templates.remove(&name);
    }
    (templates, specs, calls, members)
}

/// Member templates by struct and name: they are not found under their names alone.
type MemberTemplates<'t> = HashMap<(String, String), Node<'t>>;

/// The struct whose body `n` is in.
fn owning_struct<'s>(n: Node<'_>, src: &'s str) -> Option<&'s str> {
    let mut up = n.parent();
    while let Some(p) = up {
        if p.kind() == "struct_specifier" {
            return p.child_by_field_name("name").map(|i| text(i, src));
        }
        up = p.parent();
    }
    None
}

/// The member template a call of `helper` reaches, under the name its instances are keyed by: the one of the struct a qualified
/// callee names, or of the struct whose body an unqualified call is in (a member hides a free template of its name).
fn member_template<'t>(
    (call, callee): (Node<'_>, Node<'_>),
    helper: &str,
    members: &MemberTemplates<'t>,
    src: &str,
) -> Option<(String, Node<'t>)> {
    let owner = if callee.kind() == "qualified_identifier" {
        let scope = text(callee.child_by_field_name("scope")?, src);
        scope.rsplit("::").next()?
    } else {
        owning_struct(call, src)?
    };
    let def = *members.get(&(owner.to_string(), helper.to_string()))?;
    Some((format!("{owner}__{helper}"), def))
}

/// Whether a call writing `given` arguments of `def` leaves types to be deduced while `helper` has an explicit
/// specialisation: the specialisation for the deduced types could be what C++ calls, so the call is not instantiated.
fn may_specialise<V>(
    src: &str,
    def: Node<'_>,
    helper: &str,
    given: usize,
    specs: &HashMap<String, V>,
) -> bool {
    let partial = params_of(def, src)
        .ok()
        .flatten()
        .is_some_and(|(_, params)| {
            params
                .iter()
                .skip(given)
                .any(|p| p.is_type && p.default.is_none())
        });
    partial
        && specs
            .keys()
            .any(|k| k.strip_prefix(helper).is_some_and(|r| r.starts_with('<')))
}

/// The class templates of the file (primaries and partial specialisations), to read a member alias of one.
fn collect_class_templates<'t>(
    tree: &'t Tree,
    src: &str,
) -> (
    HashMap<String, ClassTemplate<'t>>,
    HashMap<String, Vec<ClassTemplate<'t>>>,
) {
    // the class templates of the file, to read a member alias (`typename WelfordAcc<float>::type`) of one
    let mut class_primary: HashMap<String, ClassTemplate<'t>> = HashMap::new();
    let mut class_specs: HashMap<String, Vec<ClassTemplate<'t>>> = HashMap::new();
    let mut walk = vec![tree.root_node()];
    while let Some(n) = walk.pop() {
        if n.kind() == "template_declaration" {
            register_class(n, src, &mut class_primary, &mut class_specs);
            continue;
        }
        let mut c = n.walk();
        walk.extend(n.children(&mut c));
    }
    (class_primary, class_specs)
}

/// The type arguments written at a template call, each resolved through the aliases visible there.
fn written_arguments(
    call: Node<'_>,
    args: Node<'_>,
    src: &str,
    class: (
        &HashMap<String, ClassTemplate<'_>>,
        &HashMap<String, Vec<ClassTemplate<'_>>>,
    ),
) -> Vec<String> {
    // an argument that names a `using Acc = ...;` of the enclosing function is that type (`welford_sqrt<Acc>`)
    let given: Vec<String> = list_entries(args)
        .into_iter()
        .map(|a| {
            let written = text(a, src).trim().to_string();
            local_alias_arg(call, &written, src, class).unwrap_or(written)
        })
        .collect();
    // an argument written through an alias is the type it names, to a specialisation and to a dependent parameter type
    given.iter().map(|g| resolve_alias(call, g, src)).collect()
}

/// The call sites to rewrite this round, as `(start, end, instance name)`, in source order.
fn call_edits(tree: &Tree, src: &str, inst: &mut Instances) -> Vec<(usize, usize, String)> {
    let (templates, specs, calls, members) = collect_template_defs(tree, src);
    let (class_primary, class_specs) = collect_class_templates(tree, src);
    let mut edits = Vec::new();
    for call in calls {
        let Some(f) = call.child_by_field_name("function") else {
            continue;
        };
        // the call's callee, whole (`ns::f<T>` is replaced with its qualifier), and the `f<T>` inside it
        let Some(tf) = template_callee(f) else {
            continue;
        };
        let (Some(name), Some(args)) = (
            tf.child_by_field_name("name"),
            tf.child_by_field_name("arguments"),
        ) else {
            continue;
        };
        let helper = text(name, src);
        let given = written_arguments(call, args, src, (&class_primary, &class_specs));
        // an explicit specialisation with exactly these arguments wins over the primary template
        let values: Vec<String> = given.iter().map(|g| canonical_arg(g)).collect();
        let key = format!("{helper}<{}>", values.join(","));
        let undecided = specs.keys().any(|k| {
            k.strip_prefix(helper)
                .and_then(|r| r.strip_prefix('<'))
                .and_then(|r| r.strip_suffix('>'))
                .is_some_and(|args| undecidable(args.split(','), &given))
        });
        let member = member_template((call, f), helper, &members, src);
        let found = match &member {
            Some((keyed, def)) => Some((keyed.as_str(), *def)),
            None => templates.get(helper).map(|def| (helper, *def)),
        };
        let instance = match (specs.get(&key), found) {
            (Some(&(def, id)), _) => specialisation_instance(src, def, id, &key, inst),
            (None, Some((keyed, def)))
                if !undecided && !may_specialise(src, def, helper, given.len(), &specs) =>
            {
                instance_of(src, def, keyed, &given, inst)
            }
            _ => None,
        };
        if let Some(instance) = instance {
            edits.push((f.start_byte(), f.end_byte(), instance));
        }
    }
    edits.extend(misread_member_calls(tree, src));
    edits.sort_by_key(|e| e.0);
    edits
}

/// `obj.f<3>(x)` of a member template parses as the comparisons `(obj.f < 3) > (x)`: the edits writing it `obj.template f<3>(x)`.
fn misread_member_calls(tree: &Tree, src: &str) -> Vec<(usize, usize, String)> {
    let mut members = Vec::new();
    let mut greater = Vec::new();
    let mut stack = vec![tree.root_node()];
    let operator = |n: Node<'_>, op: &str| {
        n.kind() == "binary_expression"
            && n.child_by_field_name("operator")
                .is_some_and(|o| text(o, src) == op)
    };
    while let Some(n) = stack.pop() {
        if n.kind() == "field_declaration_list" {
            let mut c = n.walk();
            for t in n
                .named_children(&mut c)
                .filter(|t| t.kind() == "template_declaration")
            {
                let mut c = t.walk();
                let name = t
                    .named_children(&mut c)
                    .find(|f| f.kind() == "function_definition")
                    .and_then(|f| f.child_by_field_name("declarator"))
                    .and_then(|d| d.child_by_field_name("declarator"));
                members.extend(name.map(|i| text(i, src)));
            }
        }
        if operator(n, ">")
            && n.child_by_field_name("right")
                .is_some_and(|r| r.kind() == "parenthesized_expression")
        {
            greater.push(n);
        }
        let mut c = n.walk();
        stack.extend(n.children(&mut c));
    }
    greater
        .into_iter()
        .filter_map(|n| n.child_by_field_name("left").filter(|l| operator(*l, "<")))
        .filter_map(|l| l.child_by_field_name("left"))
        .filter(|f| f.kind() == "field_expression")
        .filter_map(|f| f.child_by_field_name("field"))
        .filter(|f| members.contains(&text(*f, src)))
        .map(|f| (f.start_byte(), f.start_byte(), "template ".to_string()))
        .collect()
}

/// The class template (a partial specialisation by best fixed-argument match, else the primary) for `class<given...>` and its
/// parameter substitutions.
pub(super) fn pick_class_template<'a>(
    class: &str,
    given: &[String],
    (primary, specs): (
        &'a HashMap<String, ClassTemplate<'a>>,
        &'a HashMap<String, Vec<ClassTemplate<'a>>>,
    ),
    src: &str,
) -> Option<(&'a ClassTemplate<'a>, Vec<(String, String)>)> {
    let mut best: Option<(&ClassTemplate<'_>, Vec<(String, String)>, usize)> = None;
    for sp in specs.get(class).into_iter().flatten() {
        let (_, params) = params_of_decl(sp.decl, src).ok().flatten()?;
        let pattern = sp.pattern.as_deref()?;
        if undecidable(pattern.iter().map(String::as_str), given) {
            return None;
        }
        if let Some((subs, fixed)) = match_pattern(&params, pattern, given)
            && best.as_ref().is_none_or(|b| fixed > b.2)
        {
            best = Some((sp, subs, fixed));
        }
    }
    let (ct, subs) = match best {
        Some((ct, subs, _)) => (ct, subs),
        None => {
            let ct = primary.get(class)?;
            let (_, params) = params_of_decl(ct.decl, src).ok().flatten()?;
            (ct, bind_explicit(&params, given)?)
        }
    };
    Some((ct, subs))
}
