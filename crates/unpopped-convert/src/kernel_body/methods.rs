// SPDX-License-Identifier: MIT OR Apache-2.0
//! Member functions of structs (ROADMAP U19 slice 4e): `obj.f(args)` inlines the method with `this` bound to the instance, so the
//! method's own fields (`d_`, `m_`) name the instance's scalar locals and an assignment through them writes the instance. A
//! struct's one conversion operator (`operator unsigned int() const`) is inlined where an instance is used as a number.
//! Constructors, destructors, operators other than the conversion, virtual and static members, and calls through a pointer
//! decline by name.

use super::structs::StructInst;
use super::{R, Sym, Walker, text};
use std::collections::HashMap;
use std::rc::Rc;
use tree_sitter::Node;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::Stmt;
use unpopped_vocab::ElementKind as E;

/// The name a method body finds its own instance under (`this`, a keyword, so no source name can collide).
pub(super) const THIS: &str = "this";

/// The key a struct's conversion operator is stored under.
pub(super) const CONVERSION: &str = "operator";

/// Every method of every struct, by struct name then method name (`CONVERSION` for the conversion operator).
pub(super) fn collect_methods<'t>(
    root: Node<'t>,
    src: &str,
) -> HashMap<String, HashMap<String, Node<'t>>> {
    let mut out: HashMap<String, HashMap<String, Node<'t>>> = HashMap::new();
    for (sname, key, f) in definitions(root, src) {
        out.entry(sname).or_default().insert(key, f);
    }
    out
}

/// The methods a struct defines more than once, each set under `Struct::name`. Definitions with the same parameters and body (a
/// `const` and a plain one returning the same element) are one; where the bodies differ, both stay and the call declines.
pub(super) fn method_overloads<'t>(root: Node<'t>, src: &str) -> HashMap<String, Vec<Node<'t>>> {
    let mut sets: HashMap<String, Vec<(String, Node<'t>)>> = HashMap::new();
    for (sname, key, f) in definitions(root, src) {
        let set = sets.entry(format!("{sname}::{key}")).or_default();
        let signature = signature(f, src);
        if set.iter().all(|(s, _)| *s != signature) {
            set.push((signature, f));
        }
    }
    sets.into_iter()
        .filter(|(_, set)| set.len() > 1)
        .map(|(k, set)| (k, set.into_iter().map(|(_, f)| f).collect()))
        .collect()
}

/// The body of `f` and its template and function parameters as written, parameter names left out.
fn signature(f: Node<'_>, src: &str) -> String {
    let template = f
        .parent()
        .filter(|p| p.kind() == "template_declaration")
        .and_then(|p| p.child_by_field_name("parameters"))
        .map_or("", |p| text(p, src));
    let mut out = template.to_string();
    out.extend(f.child_by_field_name("body").map(|b| text(b, src)));
    if let Some(list) = super::inline::callee_params(f) {
        let mut c = list.walk();
        for p in list
            .named_children(&mut c)
            .filter(|p| p.kind() != "comment")
        {
            let mut c = p.walk();
            for part in p.children(&mut c) {
                if Some(part) == p.child_by_field_name("declarator") {
                    // `*`, `&`, `[..]` are part of the type; the name is not
                    out.extend(text(part, src).chars().filter(|c| "*&[]".contains(*c)));
                } else {
                    out.push_str(text(part, src));
                }
            }
            out.push(',');
        }
    }
    out
}

/// `(struct, method key, definition)` for every method, member templates included.
fn definitions<'t>(root: Node<'t>, src: &str) -> Vec<(String, String, Node<'t>)> {
    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        if n.kind() == "struct_specifier"
            && let (Some(name), Some(body)) =
                (n.child_by_field_name("name"), n.child_by_field_name("body"))
        {
            let mut c = body.walk();
            for member in body.named_children(&mut c) {
                let f = if member.kind() == "template_declaration" {
                    let mut c = member.walk();
                    member
                        .named_children(&mut c)
                        .find(|f| f.kind() == "function_definition")
                } else {
                    Some(member).filter(|f| f.kind() == "function_definition")
                };
                if let Some(f) = f
                    && let Some(key) = method_key(f, src)
                {
                    out.push((text(name, src).to_string(), key, f));
                }
            }
        }
        let mut c = n.walk();
        stack.extend(n.children(&mut c));
    }
    out
}

/// Whether the source has an explicit specialisation (`template <> ... f<..>(..)`, in a struct or out of it) of a member `name`.
pub(super) fn has_member_specialisation(root: Node<'_>, src: &str, name: &str) -> bool {
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        let mut c = n.walk();
        stack.extend(n.children(&mut c));
        let explicit = n.kind() == "template_declaration"
            && n.child_by_field_name("parameters")
                .is_some_and(|p| p.named_child_count() == 0);
        if !explicit {
            continue;
        }
        let mut c = n.walk();
        let mut d = n
            .named_children(&mut c)
            .find(|f| f.kind() == "function_definition")
            .and_then(|f| f.child_by_field_name("declarator"));
        while let Some(x) = d {
            if matches!(x.kind(), "template_function" | "template_method")
                && x.child_by_field_name("name")
                    .is_some_and(|i| text(i, src) == name)
            {
                return true;
            }
            d = x
                .child_by_field_name("declarator")
                .or_else(|| x.child_by_field_name("name"))
                .or_else(|| {
                    (x.kind() == "reference_declarator")
                        .then(|| x.named_child(0))
                        .flatten()
                });
        }
    }
    false
}

/// The `static` members among `methods`, each as `Struct::name` and its definition (called without an instance).
pub(super) fn static_members<'t>(
    methods: &HashMap<String, HashMap<String, Node<'t>>>,
    src: &str,
) -> Vec<(String, Node<'t>)> {
    let mut out = Vec::new();
    for (sname, ms) in methods {
        for (mname, f) in ms {
            let mut c = f.walk();
            let is_static = f
                .children(&mut c)
                .any(|k| k.kind() == "storage_class_specifier" && text(k, src) == "static");
            if is_static {
                out.push((format!("{sname}::{mname}"), *f));
            }
        }
    }
    out
}

fn method_key(f: Node<'_>, src: &str) -> Option<String> {
    let d = f.child_by_field_name("declarator")?;
    // `T& operator()(...)`: the reference wraps the function declarator
    let d = if d.kind() == "reference_declarator" {
        d.named_child(0)?
    } else {
        d
    };
    match d.kind() {
        "operator_cast" => Some(CONVERSION.to_string()),
        "function_declarator" => d
            .child_by_field_name("declarator")
            // a member template's name parses as a plain `identifier`
            .filter(|i| {
                matches!(
                    i.kind(),
                    "field_identifier" | "identifier" | "operator_name"
                )
            })
            .map(|i| text(i, src).split_whitespace().collect::<String>()),
        _ => None,
    }
}

impl<'s, 't> Walker<'s, 't> {
    /// The struct instance a call's object expression names (`a`, `a.b`).
    fn object_of(&mut self, n: Node<'_>) -> R<Option<Rc<StructInst>>> {
        let sym = match n.kind() {
            "identifier" => self.lookup(text(n, self.src)),
            "field_expression" => self.resolve_member(n)?,
            _ => None,
        };
        Ok(match sym {
            Some(Sym::Struct(i)) => Some(i),
            _ => None,
        })
    }

    /// `op(args)` where `op` is a struct instance (a functor parameter or local) with an `operator()`: the method, inlined. `None`
    /// when `callee` is not such a name.
    pub(super) fn functor_call(
        &mut self,
        call: Node<'_>,
        callee: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> Option<R<Option<(ScalarExpr, E)>>> {
        if callee.kind() != "identifier" {
            return None;
        }
        if let Some(r) = self.implicit_this_call(call, callee, out) {
            return Some(r);
        }
        let Some(Sym::Struct(inst)) = self.lookup(text(callee, self.src)) else {
            return None;
        };
        self.methods
            .get(&inst.sname)
            .is_some_and(|m| m.contains_key("operator()"))
            .then(|| {
                self.flush(out);
                self.inline_method(call, &inst, "operator()", out)
            })
    }

    /// `f(args)` inside a method of `S`, where `f` is another method of `S` (and no function of this source): `this.f(args)`.
    fn implicit_this_call(
        &mut self,
        call: Node<'_>,
        callee: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> Option<R<Option<(ScalarExpr, E)>>> {
        let name = text(callee, self.src);
        let Some(Sym::Struct(this)) = self.lookup(THIS) else {
            return self.static_sibling_call(call, name, out);
        };
        let method = *self.methods.get(&this.sname)?.get(name)?;
        // a member hides a free function of its name (where the member cannot take the arguments C++ rejects the call, and the
        // free function stays the reading)
        let takes = super::inline::callee_params(method).map_or(0, |list| {
            let mut c = list.walk();
            list.named_children(&mut c)
                .filter(|p| p.kind() != "comment")
                .count()
        });
        if self.functions.contains_key(name) && takes != self.call_args(call).len() {
            return None;
        }
        self.flush(out);
        Some(self.inline_method(call, &this, name, out))
    }

    /// `f(args)` inside a `static` member of `S`, where `S` has a static `f`: it hides a free function of the name.
    fn static_sibling_call(
        &mut self,
        call: Node<'_>,
        name: &str,
        out: &mut Vec<Stmt>,
    ) -> Option<R<Option<(ScalarExpr, E)>>> {
        let (owner, _) = self.inline_stack.last()?.rsplit_once("::")?;
        let sibling = format!("{owner}::{name}");
        let first = *self.functions.get(&sibling)?;
        self.flush(out);
        Some(self.pick_overload(call, &sibling, first).and_then(|func| {
            self.inline_function(call, func, &sibling, None, out)
                .map(super::inline::scalar_result)
        }))
    }

    /// `obj.f(args);` as a statement.
    pub(super) fn method_statement(
        &mut self,
        call: Node<'_>,
        callee: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        self.method_call(call, callee, out).map(|_| ())
    }

    /// `obj.f(args)` as a value: the method's `return`, hoisted.
    pub(super) fn method_value(&mut self, call: Node<'_>, callee: Node<'_>) -> R<(ScalarExpr, E)> {
        let mut body = Vec::new();
        let r = self.method_call(call, callee, &mut body)?;
        self.hoisted.append(&mut body);
        match r {
            Some(v) => Ok(v),
            None => self.not_yet(
                call,
                format!(
                    "the result of `{}`, which returns void",
                    text(callee, self.src)
                ),
            ),
        }
    }

    fn method_call(
        &mut self,
        call: Node<'_>,
        callee: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<Option<(ScalarExpr, E)>> {
        let (Some(obj), Some(m)) = (
            callee.child_by_field_name("argument"),
            callee.child_by_field_name("field"),
        ) else {
            return self.not_yet(call, "a member call of an unexpected shape");
        };
        let Some(inst) = self.object_of(obj)? else {
            return self.not_yet(
                call,
                format!(
                    "a call to `{}`, whose object is not a struct local, parameter or member",
                    text(callee, self.src)
                ),
            );
        };
        self.flush(out);
        // `obj.f<T>(..)` and `obj.template f<T>(..)`
        let m = match m.kind() {
            "dependent_name" => m.named_child(0).unwrap_or(m),
            _ => m,
        };
        let mut name = m;
        if m.kind() == "template_method"
            && let (Some(n), Some(args)) = (
                m.child_by_field_name("name"),
                m.child_by_field_name("arguments"),
            )
        {
            let mut c = args.walk();
            self.explicit_args = args
                .named_children(&mut c)
                .map(|a| text(a, self.src).trim().to_string())
                .collect();
            name = n;
        }
        self.inline_method(call, &inst, text(name, self.src), out)
    }

    /// A struct instance used as a number: its conversion operator, inlined.
    pub(super) fn struct_as_value(
        &mut self,
        inst: &Rc<StructInst>,
        at: Node<'_>,
    ) -> R<(ScalarExpr, E)> {
        let has_conversion = self
            .methods
            .get(&inst.sname)
            .is_some_and(|m| m.contains_key(CONVERSION));
        if !has_conversion {
            return self.not_yet(
                at,
                format!(
                    "the struct `{}` used as a value (it has no conversion operator)",
                    inst.sname
                ),
            );
        }
        let mut body = Vec::new();
        let r = self.inline_method(at, inst, CONVERSION, &mut body)?;
        self.hoisted.append(&mut body);
        match r {
            Some(v) => Ok(v),
            None => self.not_yet(
                at,
                format!(
                    "the struct `{}` used as a value (it has no conversion operator)",
                    inst.sname
                ),
            ),
        }
    }
}
