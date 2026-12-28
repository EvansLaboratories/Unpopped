// SPDX-License-Identifier: MIT OR Apache-2.0
//! An assignment through a call that returns a reference (ROADMAP U19): `tile(r, c) = x` where `operator()` of the struct `tile`
//! (or a helper function) is one `return <element>;` of a `T&`. The callee's parameters are bound to the arguments, the returned
//! element is resolved to its place there, and the right side (evaluated first, in the caller) is stored to that place.
//! A callee with any other body declines by name.

use super::inline::MAX_DEPTH;
use super::structs::StructInst;
use super::*;
use std::rc::Rc;

impl<'s, 't> Walker<'s, 't> {
    /// `call = rhs` (or a compound assignment): `Ok(())` once stored, a decline by name otherwise.
    pub(super) fn assign_through_call(
        &mut self,
        call: Node<'_>,
        (op, rhs): (&str, Node<'_>),
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let Some(callee) = call.child_by_field_name("function") else {
            return self.not_yet(call, "an assignment to a call of an unexpected shape");
        };
        let (func, this, name) = self.reference_callee(call, callee)?;
        let Some(returned) = self.single_returned_place(func) else {
            return self.not_yet(
                call,
                format!(
                    "an assignment through `{name}`, whose body is not one `return <element>;`"
                ),
            );
        };
        if self.inline_stack.len() >= MAX_DEPTH || self.inline_stack.contains(&name) {
            return self.not_yet(call, format!("a recursive call to `{name}`"));
        }
        // the right side first, in the caller's scope
        let (value, ty) = self.expr(rhs)?;
        let local = self.new_local(ty);
        self.hoisted.push(Stmt::Let { local, init: value });
        let mut copies = Vec::new();
        let bound = self.bind_call_params(call, func, &name, this.as_ref(), &mut copies)?;
        self.hoisted.append(&mut copies);
        self.inline_stack.push(name);
        let caller = std::mem::replace(&mut self.scopes, vec![bound]);
        let target = self.element_place(returned);
        self.scopes = caller;
        self.inline_stack.pop();
        self.store_value(target?, call, op, (ScalarExpr::Local(local), ty), out)
    }

    /// `obj[i]` where `obj` is a struct with an `operator[]` of one `return <element>;`: the place of that element, for a read,
    /// a write or a compound assignment alike.
    pub(super) fn struct_subscript_place(
        &mut self,
        n: Node<'_>,
        inst: &Rc<StructInst>,
        indices: Node<'_>,
    ) -> R<(Place, E)> {
        let name = format!("{}::operator[]", inst.sname);
        let Some(&first) = self
            .methods
            .get(&inst.sname)
            .and_then(|m| m.get("operator[]"))
        else {
            return self.not_yet(
                n,
                format!("an index of `{}`, which has no `operator[]`", inst.sname),
            );
        };
        let mut c = indices.walk();
        let args: Vec<_> = indices.named_children(&mut c).collect();
        let func = self.pick_method(n, &name, first, (&args, false))?;
        let Some(returned) = self.single_returned_place(func) else {
            return self.not_yet(
                n,
                format!("an index through `{name}`, whose body is not one `return <element>;`"),
            );
        };
        if self.inline_stack.len() >= MAX_DEPTH || self.inline_stack.contains(&name) {
            return self.not_yet(n, format!("a recursive call to `{name}`"));
        }
        let mut copies = Vec::new();
        let bound = self.bind_params((n, args), func, &name, Some(inst), &mut copies)?;
        self.hoisted.append(&mut copies);
        self.inline_stack.push(name);
        let caller = std::mem::replace(&mut self.scopes, vec![bound]);
        let target = self.element_place(returned);
        self.scopes = caller;
        self.inline_stack.pop();
        target
    }

    /// The function a call to `callee` runs: the `operator()` of a struct instance, or a function this source defines.
    fn reference_callee(
        &mut self,
        call: Node<'_>,
        callee: Node<'_>,
    ) -> R<(Node<'t>, Option<Rc<StructInst>>, String)> {
        let written = text(callee, self.src);
        if callee.kind() == "identifier"
            && let Some(Sym::Struct(inst)) = self.lookup(written)
            && let Some(&func) = self
                .methods
                .get(&inst.sname)
                .and_then(|m| m.get("operator()"))
        {
            let name = format!("{}::operator()", inst.sname);
            let args = self.call_args(call);
            let func = self.pick_method(call, &name, func, (&args, false))?;
            return Ok((func, Some(inst), name));
        }
        let name = self.short_callee(written);
        match self.functions.get(name) {
            Some(&first) => Ok((
                self.pick_overload(call, name, first)?,
                None,
                name.to_string(),
            )),
            None => self.not_yet(call, format!("an assignment to a call of `{written}`")),
        }
    }

    /// The expression of `func`'s only statement, `return e;`.
    fn single_returned_place(&self, func: Node<'t>) -> Option<Node<'t>> {
        let body = func.child_by_field_name("body")?;
        let mut c = body.walk();
        let statements: Vec<_> = body
            .named_children(&mut c)
            .filter(|s| s.kind() != "comment")
            .collect();
        match statements.as_slice() {
            [one] if one.kind() == "return_statement" => one.named_child(0),
            _ => None,
        }
    }
}
