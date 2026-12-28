// SPDX-License-Identifier: MIT OR Apache-2.0
//! Struct values through calls and operators: a function that returns a struct by value (its `return`s copy into one result
//! instance), `auto x = f(s);` of such a call, and a comparison of two struct instances (`a < b`, `a > b`, `a == b`, `a != b`)
//! as the struct's own `operator` inlined with `this` the left operand and the one parameter the right. `!=` is `!(a == b)` when
//! the struct defines no `operator!=` (as C++20 reads it). Another operator, or an operand that is not a struct instance, takes
//! the same path as before (and declines by name where it did).

use super::inline::{MAX_DEPTH, callee_params};
use super::structs::StructInst;
use super::{R, Sym, Walker, text};
use std::collections::HashMap;
use std::rc::Rc;
use tree_sitter::Node;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::Stmt;
use unpopped_vocab::ElementKind as E;

impl<'s, 't> Walker<'s, 't> {
    /// The struct an argument names when it is a struct local, parameter or member, by name.
    pub(super) fn struct_spelling(&self, a: Node<'_>) -> Option<String> {
        if a.kind() != "identifier" {
            return None;
        }
        match self.lookup(text(a, self.src)) {
            Some(Sym::Struct(inst)) => Some(inst.sname.clone()),
            _ => None,
        }
    }

    /// `f(args)` whose function returns struct `sname`: the call inlined, its result instance.
    pub(super) fn struct_call_value(
        &mut self,
        call: Node<'_>,
        sname: &str,
        out: &mut Vec<Stmt>,
    ) -> R<Rc<StructInst>> {
        let Some((name, func)) = self.called_function(call)? else {
            return self.not_yet(
                call,
                format!("a value of struct `{sname}` from a call that is not a plain function"),
            );
        };
        self.flush(out);
        match self.inline_function(call, func, &name, None, out)? {
            Some(super::returns::Returned::Struct(i)) if i.sname == sname => Ok(i),
            _ => self.not_yet(
                call,
                format!("`{name}`, which does not return a value of struct `{sname}`"),
            ),
        }
    }

    /// The function `call` calls by name, the overload C++ picks.
    fn called_function(&mut self, call: Node<'_>) -> R<Option<(String, Node<'t>)>> {
        let Some(callee) = call
            .child_by_field_name("function")
            .filter(|c| c.kind() == "identifier")
        else {
            return Ok(None);
        };
        let name = text(callee, self.src).to_string();
        let Some(&func) = self.functions.get(name.as_str()) else {
            return Ok(None);
        };
        let func = self.pick_overload(call, &name, func)?;
        Ok(Some((name, func)))
    }

    /// `auto x = f(args);` (`const auto` too) where `f` returns a struct: that struct's name.
    pub(super) fn auto_struct_call(&mut self, n: Node<'_>) -> R<Option<String>> {
        let is_auto = n
            .child_by_field_name("type")
            .is_some_and(|t| text(t, self.src) == "auto");
        let mut c = n.walk();
        let mut decls = n.children_by_field_name("declarator", &mut c);
        let value = match (decls.next(), decls.next()) {
            (Some(d), None) if d.kind() == "init_declarator" => d.child_by_field_name("value"),
            _ => None,
        };
        let Some(call) = value.filter(|v| is_auto && v.kind() == "call_expression") else {
            return Ok(None);
        };
        let Some((name, func)) = self.called_function(call)? else {
            return Ok(None);
        };
        let Some(t) = func.child_by_field_name("type") else {
            return Ok(None);
        };
        let t = self.resolve_alias_text(text(t, self.src));
        if self.is_struct(&t) {
            return Ok(Some(t));
        }
        let deduced = self.deduce_template(call, func, &name)?;
        Ok(deduced
            .bindings
            .into_iter()
            .find(|(p, s)| *p == t && self.is_struct(s))
            .map(|(_, s)| s))
    }

    /// `l op r` where both are struct instances and the struct defines the operator; `None` for anything else.
    pub(super) fn struct_operator(
        &mut self,
        n: Node<'_>,
        (l, op, r): (Node<'_>, &str, Node<'_>),
    ) -> Option<R<(ScalarExpr, E)>> {
        if !matches!(op, "<" | ">" | "==" | "!=") {
            return None;
        }
        let operand = |w: &mut Self, x: Node<'_>| match x.kind() {
            "identifier" | "field_expression" => w.struct_instance(x),
            _ => Ok(None),
        };
        let (left, right) = match (operand(self, l), operand(self, r)) {
            (Ok(Some(a)), Ok(Some(b))) if a.sname == b.sname => (a, b),
            _ => return None,
        };
        let methods = self.methods.get(&left.sname)?;
        let (key, negate) = match op {
            "!=" if !methods.contains_key("operator!=") => ("operator==".to_string(), true),
            _ => (format!("operator{op}"), false),
        };
        let first = *methods.get(&key)?;
        let name = format!("{}::{key}", left.sname);
        Some(
            self.pick_method(n, &name, first, (&[r], false))
                .and_then(|func| self.run_operator(n, func, (&left, &right), negate)),
        )
    }

    fn struct_instance(&mut self, n: Node<'_>) -> R<Option<Rc<StructInst>>> {
        let sym = match n.kind() {
            "identifier" => self.lookup(text(n, self.src)),
            _ => self.resolve_member(n)?,
        };
        Ok(match sym {
            Some(Sym::Struct(i)) => Some(i),
            _ => None,
        })
    }

    /// The operator `func` inlined with `this` and `other` bound; its `bool` result, negated for `!=`.
    fn run_operator(
        &mut self,
        at: Node<'_>,
        func: Node<'t>,
        (this, other): (&Rc<StructInst>, &Rc<StructInst>),
        negate: bool,
    ) -> R<(ScalarExpr, E)> {
        let name = format!("{}::operator", this.sname);
        if self.inline_stack.len() >= MAX_DEPTH || self.inline_stack.contains(&name) {
            return self.not_yet(at, format!("a recursive call to `{name}`"));
        }
        let Some(plist) = callee_params(func) else {
            return self.not_yet(at, format!("`{name}` without a parameter list or body"));
        };
        let Some(pname) = self.operator_parameter(plist) else {
            return self.not_yet(
                at,
                format!("`{name}` whose parameter is not one named struct"),
            );
        };
        let mut bound: HashMap<String, Sym> = this.fields.iter().cloned().collect();
        bound.insert(
            super::methods::THIS.to_string(),
            Sym::Struct(Rc::clone(this)),
        );
        bound.insert(pname, Sym::Struct(other.clone()));
        let mut body_out = Vec::new();
        let ret_ty = self.return_type(func)?;
        let r = self.inline_bound(at, func, &name, (ret_ty, bound), &mut body_out)?;
        self.hoisted.append(&mut body_out);
        let Some(super::returns::Returned::Scalar(v, t)) = r else {
            return self.not_yet(at, format!("`{name}`, which does not return a value"));
        };
        if negate {
            return self.binary("==", (v, t), (ScalarExpr::ConstInt(0, E::I32), E::I32), at);
        }
        Ok((v, t))
    }

    /// The name of the one parameter of an operator (`const S& other`, or `S other`), if it has exactly one named.
    fn operator_parameter(&self, plist: Node<'_>) -> Option<String> {
        let mut c = plist.walk();
        let params: Vec<_> = plist
            .named_children(&mut c)
            .filter(|p| p.kind() != "comment")
            .collect();
        let [p] = params.as_slice() else {
            return None;
        };
        let d = p.child_by_field_name("declarator")?;
        let id = match d.kind() {
            "reference_declarator" => d.named_child(0)?,
            _ => d,
        };
        (id.kind() == "identifier").then(|| text(id, self.src).to_string())
    }
}
