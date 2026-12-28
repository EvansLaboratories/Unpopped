// SPDX-License-Identifier: MIT OR Apache-2.0
//! Type aliases, `static_assert` and the C library's limit constants (ROADMAP U19 census slices 5/6: `using T = ...;` stopped 27 of
//! Baracuda's kernels, `static_assert` 21, `INFINITY` and kin 14). An alias (`using AccT = float;`, `typedef float floatX;`, at file
//! scope or in the function) is resolved where a type name is read; `static_assert` is a compile-time check the real compiler already
//! passed, so it lifts to nothing unless it evaluates to **false** under the caller's arguments (a bad instantiation, reported);
//! `INFINITY`, `FLT_MAX`, `INT_MAX` and kin are constants.

use super::{R, Walker, text};
use std::collections::HashMap;
use tree_sitter::Node;
use unpopped::ir::ScalarExpr;
use unpopped_vocab::ElementKind as E;

/// The deepest alias chain followed (`using A = B; using B = C; ...`).
const MAX_ALIAS_DEPTH: usize = 8;

/// The file-scope aliases of the source (`using X = T;` and `typedef T X;`, outside every function), name to type text.
pub(super) fn collect_aliases(root: Node<'_>, src: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        if let Some((name, ty)) = alias_of(n, src) {
            out.insert(name, ty);
        }
        if let Some(e) = enum_of(n, src).filter(|e| !e.name.is_empty()) {
            out.insert(e.name, e.underlying);
        }
        if !matches!(n.kind(), "function_definition" | "compound_statement") {
            let mut c = n.walk();
            stack.extend(n.children(&mut c));
        }
    }
    out
}

/// An `enum` declaration with the values of its enumerators.
struct EnumDecl {
    /// The enum's name (`adamMode_t`); for `typedef enum { .. } Name;` the typedef name; empty for an unnamed enum.
    name: String,
    /// The underlying type text (`: uint8_t`), `int` when none is written.
    underlying: String,
    /// Whether the enumerators are also visible unqualified (a plain `enum`, not `enum class`/`enum struct`).
    unscoped: bool,
    /// Enumerator name and value, up to the first one whose value is not a constant this reader can compute.
    values: Vec<(String, i128)>,
}

/// The value of an enumerator initialiser: integer literals, unary `-`/`+`/`~`, parentheses, `<<`, `|`, `+`, `-`, and the earlier
/// enumerators of the same enum; `None` for anything else.
fn enum_value(n: Node<'_>, src: &str, seen: &[(String, i128)]) -> Option<i128> {
    typed_enum_value(n, src, seen).map(|(v, _)| v)
}

/// [`enum_value`] with the C type of the value, at whose width each operator wraps.
fn typed_enum_value(n: Node<'_>, src: &str, seen: &[(String, i128)]) -> Option<(i128, E)> {
    let of = |n: Node<'_>| typed_enum_value(n, src, seen);
    let at = |v: i128, t: E| (super::scalars::wrapped(v, t), t);
    match n.kind() {
        "number_literal" => match super::parse_literal(text(n, src)) {
            Some(super::Lit::Int(v, t)) => Some((v, t)),
            _ => None,
        },
        "identifier" => {
            let (_, v) = seen.iter().find(|(k, _)| k == text(n, src))?;
            let t = [E::I32, E::U32, E::I64, E::U64]
                .into_iter()
                .find(|t| super::scalars::wrapped(*v, *t) == *v)?;
            Some((*v, t))
        }
        "parenthesized_expression" => of(n.named_child(0)?),
        "unary_expression" => {
            let (v, t) = of(n.child_by_field_name("argument")?)?;
            match text(n.child_by_field_name("operator")?, src) {
                "-" => Some(at(-v, t)),
                "+" => Some((v, t)),
                "~" => Some(at(!v, t)),
                _ => None,
            }
        }
        "binary_expression" => {
            let l = of(n.child_by_field_name("left")?)?;
            let r = of(n.child_by_field_name("right")?)?;
            typed_enum_binary(text(n.child_by_field_name("operator")?, src), l, r)
        }
        _ => None,
    }
}

/// A binary operator of [`typed_enum_value`] over two typed values: `<<` keeps the left type, the others use the common type.
fn typed_enum_binary(op: &str, (l, lt): (i128, E), (r, rt): (i128, E)) -> Option<(i128, E)> {
    let at = |v: i128, t: E| (super::scalars::wrapped(v, t), t);
    if op == "<<" {
        let shift = u32::try_from(r).ok().filter(|s| *s < 64)?;
        return Some(at(l << shift, lt));
    }
    let common = [E::U64, E::I64, E::U32]
        .into_iter()
        .find(|t| lt == *t || rt == *t)
        .unwrap_or(E::I32);
    let (l, r) = (
        super::scalars::wrapped(l, common),
        super::scalars::wrapped(r, common),
    );
    match op {
        "|" => Some(at(l | r, common)),
        "+" => Some(at(l + r, common)),
        "-" => Some(at(l - r, common)),
        _ => None,
    }
}

/// The enumerators of an enum body in order, as (name, value); it stops at the first one whose value does not fold.
fn enum_values(body: Node<'_>, src: &str) -> Vec<(String, i128)> {
    let mut values: Vec<(String, i128)> = Vec::new();
    let mut cursor = body.walk();
    for m in body.named_children(&mut cursor) {
        if m.kind() != "enumerator" {
            continue;
        }
        let Some(ename) = m.child_by_field_name("name") else {
            break;
        };
        let v = match m.child_by_field_name("value") {
            Some(init) => enum_value(init, src, &values),
            None => Some(values.last().map_or(0, |(_, p)| p + 1)),
        };
        match v {
            Some(v) => values.push((text(ename, src).to_string(), v)),
            None => break,
        }
    }
    values
}

/// Whether `n` is declared inside a struct or class.
fn in_class(n: Node<'_>) -> bool {
    std::iter::successors(n.parent(), Node::parent)
        .any(|p| matches!(p.kind(), "struct_specifier" | "class_specifier"))
}

/// `enum [class|struct] Name [: T] { A [= v], ... }`, or `typedef enum [Tag] { ... } Name;`.
fn enum_of(n: Node<'_>, src: &str) -> Option<EnumDecl> {
    let (spec, typedef_name) = match n.kind() {
        "enum_specifier" => (n, None),
        "type_definition" => {
            let t = n
                .child_by_field_name("type")
                .filter(|t| t.kind() == "enum_specifier")?;
            let d = n
                .child_by_field_name("declarator")
                .filter(|d| d.kind() == "type_identifier")?;
            (t, Some(text(d, src).to_string()))
        }
        _ => return None,
    };
    let body = spec.child_by_field_name("body")?;
    let name = typedef_name
        .or_else(|| {
            spec.child_by_field_name("name")
                .map(|x| text(x, src).to_string())
        })
        // an unnamed enum only puts its enumerators in scope; inside a struct they are the struct's, so it is not read there
        .or_else(|| (!in_class(spec)).then(String::new))?;
    let underlying = spec.child_by_field_name("base").map_or_else(
        || "int".to_string(),
        |b| {
            text(b, src)
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
        },
    );
    let mut c = spec.walk();
    let scoped = spec
        .children(&mut c)
        .any(|k| matches!(k.kind(), "class" | "struct"));
    let values = enum_values(body, src);
    Some(EnumDecl {
        name,
        underlying,
        unscoped: !scoped,
        values,
    })
}

/// Key of the pseudo-trait holding the enumerators of every plain `enum`, which are visible without a qualifier.
pub(super) const UNSCOPED_ENUMS: &str = "#unscoped-enums";

/// The enumerators of the source's enums as trait members (`Name` then `#ENUMERATOR` to `type|value`), so `Name::A` and
/// `ns::Name::A` read through [`Walker::qualified_value`]; a plain `enum` also lists them under [`UNSCOPED_ENUMS`].
pub(super) fn collect_enums(root: Node<'_>, src: &str, out: &mut Traits) {
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        if let Some(e) = enum_of(n, src) {
            for (k, v) in &e.values {
                let entry = format!("{}|{v}", e.underlying);
                if !e.name.is_empty() {
                    out.entry(e.name.clone())
                        .or_default()
                        .insert(format!("#{k}"), entry.clone());
                }
                if e.unscoped {
                    out.entry(UNSCOPED_ENUMS.to_string())
                        .or_default()
                        .insert(format!("#{k}"), entry);
                }
            }
        }
        if !matches!(n.kind(), "function_definition" | "compound_statement") {
            let mut c = n.walk();
            stack.extend(n.children(&mut c));
        }
    }
}

/// The member types of the struct templates of the source, for `typename Trait<Args>::member`: by the struct's name, or by
/// `Name<args>` (spaces removed) for an explicit specialisation (`template <> struct Name<double> { using type = double; };`),
/// then member name to type text.
pub(super) type Traits = HashMap<String, HashMap<String, String>>;

pub(super) fn collect_traits(root: Node<'_>, src: &str) -> Traits {
    let mut out: Traits = HashMap::new();
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        if matches!(n.kind(), "struct_specifier" | "class_specifier")
            && let (Some(name), Some(body)) =
                (n.child_by_field_name("name"), n.child_by_field_name("body"))
        {
            let key: String = text(name, src).split_whitespace().collect();
            let mut c = body.walk();
            for m in body.named_children(&mut c) {
                if let Some((member, ty)) = alias_of(m, src) {
                    out.entry(key.clone()).or_default().insert(member, ty);
                } else if let Some((member, entry)) = static_member(m, src) {
                    out.entry(key.clone()).or_default().insert(member, entry);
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

/// A `static constexpr T name = init;` member: `("#name", "T|init")`, the `#` keeping it apart from the type members.
fn static_member(m: Node<'_>, src: &str) -> Option<(String, String)> {
    if m.kind() != "field_declaration" {
        return None;
    }
    let ty = text(m.child_by_field_name("type")?, src).trim().to_string();
    let d = m.child_by_field_name("declarator")?;
    let (name, init) = match d.kind() {
        "init_declarator" => (
            d.child_by_field_name("declarator")?,
            d.child_by_field_name("value")?,
        ),
        _ => (d, m.child_by_field_name("default_value")?),
    };
    Some((
        format!("#{}", text(name, src).trim()),
        format!("{ty}|{}", text(init, src).trim()),
    ))
}

/// `(name, type text)` of an alias declaration node, if it is one.
fn alias_of(n: Node<'_>, src: &str) -> Option<(String, String)> {
    let (name, ty) = match n.kind() {
        "alias_declaration" => (
            n.child_by_field_name("name")?,
            n.child_by_field_name("type")?,
        ),
        "type_definition" => (
            n.child_by_field_name("declarator")?,
            n.child_by_field_name("type")?,
        ),
        _ => return None,
    };
    if name.kind() != "type_identifier" {
        return None;
    }
    let ty = text(ty, src)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    Some((text(name, src).to_string(), ty))
}

/// What one `using X = T;` replaced: the alias `X` had before, and the `X::member` functions it removed.
pub(super) struct AliasUndo<'t> {
    name: String,
    previous: Option<String>,
    members: Vec<(String, Node<'t>)>,
}

impl<'s, 't> Walker<'s, 't> {
    /// Give back every alias declared since the log had `mark` entries, innermost first (a type alias is in scope to the end of its
    /// block, as in C++; an alias of the same name outside the block is what is seen after it).
    pub(super) fn undo_aliases(&mut self, mark: usize) {
        while self.alias_log.len() > mark {
            let Some(u) = self.alias_log.pop() else {
                return;
            };
            let prefix = format!("{}::", u.name);
            self.functions.retain(|k, _| !k.starts_with(&prefix));
            self.functions.extend(u.members);
            match u.previous {
                Some(t) => self.type_aliases.insert(u.name, t),
                None => self.type_aliases.remove(&u.name),
            };
        }
    }

    /// The element type a C type name denotes, through the aliases in scope.
    pub(super) fn ctype(&self, t: &str) -> Result<E, String> {
        let mut t = t.to_string();
        for _ in 0..MAX_ALIAS_DEPTH {
            match self.type_aliases.get(&t) {
                Some(next) => t = next.clone(),
                None => match self.trait_member(&t).or_else(|| self.returned_type(&t)) {
                    Some(next) => t = next,
                    // namespaces are not scopes here: `ba::adamMode_t` is the enum `adamMode_t` (only an enum, whose name is a key of
                    // `traits`: any other `X::type` would name a member of something else)
                    None => match t
                        .rsplit_once("::")
                        .filter(|(head, tail)| {
                            !head.contains('<') && self.traits.contains_key(tail.trim())
                        })
                        .and_then(|(_, tail)| self.type_aliases.get(tail.trim()))
                    {
                        Some(next) => t = next.clone(),
                        None => break,
                    },
                },
            }
        }
        super::c_type(&t)
    }

    /// The type text `t` followed through the type aliases and the member types of the structs in scope (`typename Tile::value_type`
    /// of an instance whose `using value_type = float;` is `float`), whitespace normalised.
    pub(super) fn resolve_type_text(&self, t: &str) -> String {
        let mut t = t.to_string();
        for _ in 0..MAX_ALIAS_DEPTH {
            match self.type_aliases.get(&t) {
                Some(next) => t = next.clone(),
                None => match self.trait_member(&t) {
                    Some(next) => t = next,
                    None => break,
                },
            }
        }
        t.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    /// The type text `t` followed through the type aliases in scope (`dfloat2` is `float2`).
    pub(super) fn resolve_alias_text(&self, t: &str) -> String {
        let mut t = t.to_string();
        for _ in 0..MAX_ALIAS_DEPTH {
            match self.type_aliases.get(&t) {
                Some(next) => t = next.clone(),
                None => break,
            }
        }
        t
    }

    /// `decltype(S::f())` of a static member function that returns a value: its declared return type. `None` for any other
    /// `decltype`, or a function that returns a pointer or a reference.
    fn returned_type(&self, t: &str) -> Option<String> {
        let call = t.strip_prefix("decltype(")?.strip_suffix("())")?.trim();
        let mut segments = call.rsplit("::");
        let (name, owner) = (segments.next()?, segments.next()?);
        let f = *self.functions.get(&format!("{owner}::{name}"))?;
        if f.child_by_field_name("declarator")?.kind() != "function_declarator" {
            return None;
        }
        Some(text(f.child_by_field_name("type")?, self.src).to_string())
    }

    /// `typename Name<args>::member` (or without `typename`): the member type of the explicit specialisation with exactly those
    /// arguments, else of the primary template. `None` for any other text, or a member the struct does not have.
    fn trait_member(&self, t: &str) -> Option<String> {
        let t = t.strip_prefix("typename ").unwrap_or(t);
        let (head, member) = t.rsplit_once("::")?;
        // `using DT = Lse<T>; typename DT::Compute`: the head may itself be an alias of the trait
        let head = self.resolve_alias_text(head.trim());
        self.trait_entry(&head, member.trim())
    }

    /// Each argument with whitespace normalised and its type aliases followed (bounded by `MAX_ALIAS_DEPTH`), spaces removed.
    fn resolve_alias_args(&self, args: &[String]) -> Vec<String> {
        args.iter()
            .map(|a| {
                let mut a = a.split_whitespace().collect::<Vec<_>>().join(" ");
                for _ in 0..MAX_ALIAS_DEPTH {
                    match self.type_aliases.get(&a) {
                        Some(next) => a = next.clone(),
                        None => break,
                    }
                }
                a.split_whitespace().collect::<String>()
            })
            .collect()
    }

    /// The entry `member` of the trait `head` (`Name<args>`, the arguments read through the type aliases in scope, so a template
    /// parameter bound to `float` is `float`): the specialisation with exactly those arguments, else the primary template.
    fn trait_entry(&self, head: &str, member: &str) -> Option<String> {
        // a class template already instantiated as a plain struct (`AccOf__t1`, from `AccOf<float>`) is looked up by its own name
        if !head.contains('<') {
            // `ns::Acc__t0`: namespaces are not scopes here, so try each trailing part of the qualified name
            let mut rest = head.trim();
            loop {
                if let Some(v) = self.traits.get(rest).and_then(|m| m.get(member)) {
                    return Some(v.clone());
                }
                match rest.split_once("::") {
                    Some((_, tail)) => rest = tail,
                    None => return None,
                }
            }
        }
        let lt = head.find('<')?;
        if !head.ends_with('>') {
            return None;
        }
        let name = head[..lt].trim();
        let inner = &head[lt + 1..head.len() - 1];
        let args = self.resolve_alias_args(&split_template_args(inner));
        let key = format!("{name}<{}>", args.join(","));
        self.traits
            .get(&key)
            .and_then(|m| m.get(member))
            .or_else(|| self.traits.get(name).and_then(|m| m.get(member)))
            .cloned()
    }

    /// `Trait<Args>::member` as a value: the trait's `static constexpr` integer member.
    pub(super) fn qualified_value(&self, n: Node<'_>) -> R<(ScalarExpr, E)> {
        let t = text(n, self.src).to_string();
        if let Some(r) = self.is_same_value(n, &t) {
            return r;
        }
        let found = t
            .rsplit_once("::")
            .and_then(|(head, member)| self.trait_entry(head, &format!("#{}", member.trim())));
        let Some((ty, init)) = found.as_deref().and_then(|e| e.split_once('|')) else {
            return self.not_yet(
                n,
                format!("a `qualified_identifier` expression `{}`", t.trim()),
            );
        };
        let value = match super::parse_literal(init) {
            Some(super::Lit::Int(v, _)) => v,
            _ => {
                return self.not_yet(
                    n,
                    format!(
                        "the member `{}` with the non-literal initialiser `{init}`",
                        t.trim()
                    ),
                );
            }
        };
        match self.ctype(ty).map(super::scalars::promote) {
            Ok(e) if super::int_range(e).is_some() => Ok((
                ScalarExpr::ConstInt(super::scalars::wrapped(value, e), e),
                e,
            )),
            _ => self.not_yet(n, format!("the member `{}` of type `{ty}`", t.trim())),
        }
    }

    /// `using X = T;` or `typedef T X;` inside a function: the alias is in scope for the rest of the function.
    pub(super) fn alias_statement(&mut self, n: Node<'_>) -> R<()> {
        match alias_of(n, self.src) {
            Some((name, ty)) => {
                // an alias of a struct is also a way to call its static members (`using DT = Lse__t0; DT::load(x)`)
                let target = self.resolve_alias_text(&ty);
                let prefix = format!("{name}::");
                // remember what this alias replaces: its block gives it back at the closing brace
                let members = self
                    .functions
                    .iter()
                    .filter(|(k, _)| k.starts_with(&prefix))
                    .map(|(k, f)| (k.clone(), *f))
                    .collect();
                self.alias_log.push(AliasUndo {
                    name: name.clone(),
                    previous: self.type_aliases.get(&name).cloned(),
                    members,
                });
                self.functions.retain(|k, _| !k.starts_with(&prefix));
                // a struct named through namespaces (`a::b::Acc__t0`) is registered by its own name
                let own = format!("{}::", target.rsplit("::").next().unwrap_or(&target));
                for (key, f) in super::methods::static_members(&self.methods, self.src) {
                    if let Some(member) = key.strip_prefix(&own) {
                        self.functions.insert(format!("{prefix}{member}"), f);
                    }
                }
                self.type_aliases.insert(name, ty);
                Ok(())
            }
            None => self.not_yet(n, "a type alias of an unexpected shape"),
        }
    }

    /// `static_assert(cond, "msg")`: nothing, unless its condition is a constant the walker can evaluate and it is **false**.
    pub(super) fn static_assert(&mut self, n: Node<'_>) -> R<()> {
        let Some(cond) = n.child_by_field_name("condition") else {
            return Ok(());
        };
        if self.const_value(cond).ok().flatten() == Some(0) {
            return self.not_yet(
                n,
                format!(
                    "a `static_assert` that does not hold for these arguments: `{}`",
                    text(cond, self.src).trim()
                ),
            );
        }
        Ok(())
    }

    /// The value of an enumerator of a plain `enum`, written without a qualifier (`enum { A, B }; ... A`).
    pub(super) fn unscoped_enumerator(&self, name: &str) -> Option<(ScalarExpr, E)> {
        let entry = self.trait_entry(UNSCOPED_ENUMS, &format!("#{name}"))?;
        let (ty, v) = entry.split_once('|')?;
        // a constant of an enum with a narrow underlying type is used at `int`, as C promotes it
        let e = self
            .ctype(ty)
            .ok()
            .filter(|e| super::int_range(*e).is_some())
            .map(super::scalars::promote)?;
        Some((ScalarExpr::ConstInt(v.parse().ok()?, e), e))
    }

    /// `INFINITY`, `FLT_MAX`, `INT_MAX` and kin: a C library limit as a constant, or `None` for any other name.
    pub(super) fn limit_constant(&self, name: &str) -> Option<(ScalarExpr, E)> {
        let float = |v: f32| Some((ScalarExpr::Const(f64::from(v)), self.compute));
        match name {
            "INFINITY" if matches!(self.compute, E::F32 | E::F64) => {
                Some((ScalarExpr::Const(f64::INFINITY), self.compute))
            }
            // C's `NAN` is a float: exact at either compute type
            "NAN" if matches!(self.compute, E::F32 | E::F64) => {
                Some((ScalarExpr::Const(f64::NAN), self.compute))
            }
            // the double limits exist only where a double is the compute type (a double constant in a float kernel declines)
            "DBL_MAX" if self.compute == E::F64 => Some((ScalarExpr::Const(f64::MAX), E::F64)),
            "DBL_MIN" if self.compute == E::F64 => {
                Some((ScalarExpr::Const(f64::MIN_POSITIVE), E::F64))
            }
            "DBL_EPSILON" if self.compute == E::F64 => {
                Some((ScalarExpr::Const(f64::EPSILON), E::F64))
            }
            "FLT_MAX" => float(f32::MAX),
            "FLT_MIN" => float(f32::MIN_POSITIVE),
            "FLT_EPSILON" => float(f32::EPSILON),
            // CUDA's `math_constants.h` single-precision names
            "CUDART_INF_F" => float(f32::INFINITY),
            "CUDART_NAN_F" => float(f32::NAN),
            "CUDART_PI_F" => float(std::f32::consts::PI),
            // the double-precision names: infinity and NaN are exact at either compute type, pi only at F64
            "CUDART_INF" if matches!(self.compute, E::F32 | E::F64) => {
                Some((ScalarExpr::Const(f64::INFINITY), self.compute))
            }
            "CUDART_NAN" if matches!(self.compute, E::F32 | E::F64) => {
                Some((ScalarExpr::Const(f64::NAN), self.compute))
            }
            "CUDART_PI" if self.compute == E::F64 => {
                Some((ScalarExpr::Const(std::f64::consts::PI), E::F64))
            }
            "CUDART_ZERO_F" => float(0.0),
            "CUDART_ONE_F" => float(1.0),
            _ => stdint_limit(name),
        }
    }
}

/// The top-level comma-separated arguments of a template argument list (commas inside `<>` or `()` do not split).
fn split_template_args(inner: &str) -> Vec<String> {
    let mut args = Vec::new();
    let (mut depth, mut cur) = (0usize, String::new());
    for c in inner.chars() {
        match c {
            '<' | '(' => depth += 1,
            '>' | ')' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                args.push(std::mem::take(&mut cur));
                continue;
            }
            _ => {}
        }
        cur.push(c);
    }
    args.push(cur);
    args
}

/// `<stdint.h>` and `<limits.h>`: each is an `int` (or `unsigned int`, `long long`) constant, as the C macros expand.
fn stdint_limit(name: &str) -> Option<(ScalarExpr, E)> {
    let int = |v: i64, t: E| Some((ScalarExpr::ConstInt(i128::from(v), t), t));
    match name {
        "INT8_MAX" => int(i64::from(i8::MAX), E::I32),
        "INT8_MIN" => int(i64::from(i8::MIN), E::I32),
        "UINT8_MAX" => int(i64::from(u8::MAX), E::I32),
        "INT16_MAX" => int(i64::from(i16::MAX), E::I32),
        "INT16_MIN" => int(i64::from(i16::MIN), E::I32),
        "UINT16_MAX" => int(i64::from(u16::MAX), E::I32),
        "INT32_MAX" => int(i64::from(i32::MAX), E::I32),
        "INT32_MIN" => int(i64::from(i32::MIN), E::I32),
        "UINT32_MAX" => int(i64::from(u32::MAX), E::U32),
        "INT64_MAX" => int(i64::MAX, E::I64),
        "INT64_MIN" => int(i64::MIN, E::I64),
        "INT_MAX" => int(i64::from(i32::MAX), E::I32),
        "INT_MIN" => int(i64::from(i32::MIN), E::I32),
        "UINT_MAX" => int(i64::from(u32::MAX), E::U32),
        "LLONG_MAX" => int(i64::MAX, E::I64),
        "LLONG_MIN" => int(i64::MIN, E::I64),
        _ => None,
    }
}
