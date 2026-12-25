// SPDX-License-Identifier: MIT OR Apache-2.0
//! Vector values that are built from other vector values (ROADMAP U19): `(x)`, a cast to the type the value already has,
//! `c ? a : b`, `a + b` or `-a` through the source's own
//! operator (`vector_operators.rs`), and a call to a helper that returns a vector (one `return` is read in place; any other body is inlined).

use super::inline::MAX_DEPTH;
use super::returns::Returned;
use super::tree::{VOLATILE, find_volatile};
use super::*;

impl<'s, 't> Walker<'s, 't> {
    /// The lanes of one of the forms of this module; `None` when `n` is none of them.
    pub(super) fn composed_vector(
        &mut self,
        n: Node<'_>,
        shape: (E, u8),
    ) -> R<Option<Vec<ScalarExpr>>> {
        match n.kind() {
            "parenthesized_expression" => match n.named_child(0) {
                Some(inner) => self.vector_value(inner, shape).map(Some),
                None => Ok(None),
            },
            "cast_expression" => self.same_vector_cast(n, shape),
            "conditional_expression" => self.vector_conditional(n, shape),
            "call_expression" => self.vector_helper_call(n, shape),
            "binary_expression" | "unary_expression" => self.vector_operator(n, shape),
            _ => Ok(None),
        }
    }

    /// The vector shape the type written `written` names, through the aliases in scope.
    fn written_vector(&self, written: &str) -> Option<(E, u8)> {
        let written = written.split_whitespace().collect::<Vec<_>>().join(" ");
        vector_type(&self.resolve_alias_text(&written))
    }

    /// `(cuFloatComplex)x` of a `cuFloatComplex`: the value itself.
    fn same_vector_cast(&mut self, n: Node<'_>, shape: (E, u8)) -> R<Option<Vec<ScalarExpr>>> {
        let (Some(ty), Some(v)) = (
            n.child_by_field_name("type"),
            n.child_by_field_name("value"),
        ) else {
            return Ok(None);
        };
        if self.written_vector(text(ty, self.src)) != Some(shape) {
            return Ok(None);
        }
        self.vector_value(v, shape).map(Some)
    }

    /// `c ? a : b` of two vectors. Whatever an arm reads or calls runs only when that arm is taken.
    fn vector_conditional(&mut self, n: Node<'_>, shape: (E, u8)) -> R<Option<Vec<ScalarExpr>>> {
        let (Some(c), Some(a), Some(b)) = (
            n.child_by_field_name("condition"),
            n.child_by_field_name("consequence"),
            n.child_by_field_name("alternative"),
        ) else {
            return Ok(None);
        };
        let cond = self.truth_expr(c)?.0;
        // each arm's statements are taken apart as they arrive, as for a scalar conditional
        let outer = std::mem::take(&mut self.hoisted);
        let av = self.vector_value(a, shape)?;
        let mut then = std::mem::take(&mut self.hoisted);
        let bv = self.vector_value(b, shape)?;
        let mut els = std::mem::replace(&mut self.hoisted, outer);
        let mut lanes = Vec::with_capacity(av.len());
        for (a, b) in av.into_iter().zip(bv) {
            let local = self.new_local(shape.0);
            let init = self.zero_of(shape.0, n)?;
            self.hoisted.push(Stmt::Let { local, init });
            then.push(Stmt::Assign { local, value: a });
            els.push(Stmt::Assign { local, value: b });
            lanes.push(ScalarExpr::Local(local));
        }
        self.hoisted.push(Stmt::If {
            cond,
            then: Block(then),
            els: Block(els),
        });
        Ok(Some(lanes))
    }

    /// A call to a function of this source that returns this vector type. When its body is one `return`, the arguments are
    /// bound to the parameters and the returned expression is the value; any other body is inlined as a statement list.
    fn vector_helper_call(&mut self, call: Node<'_>, shape: (E, u8)) -> R<Option<Vec<ScalarExpr>>> {
        // a qualified call (`hm::hadd2(a, b)`) is the function by its short name, as the walker is namespace-blind
        let Some(name) = call
            .child_by_field_name("function")
            .map(|f| self.short_callee(text(f, self.src)))
            .filter(|n| self.defines(n))
        else {
            return Ok(None);
        };
        let Some(&first) = self.functions.get(name) else {
            return Ok(None);
        };
        let func = self.pick_overload(call, name, first)?;
        let Some(value) = self.only_returned(func, shape) else {
            return self.inlined_vector(call, func, name, shape);
        };
        if self.inline_stack.len() >= MAX_DEPTH || self.inline_stack.iter().any(|n| n == name) {
            return self.not_yet(call, format!("a recursive call to `{name}`"));
        }
        if find_volatile(func, self.src, |_| false).is_some() {
            return self.not_yet(call, VOLATILE.to_string());
        }
        let mut copies = Vec::new();
        let bound = self.bind_call_params(call, func, name, None, &mut copies)?;
        self.hoisted.append(&mut copies);
        self.inline_stack.push(name.to_string());
        let caller = std::mem::replace(&mut self.scopes, vec![bound]);
        let lanes = self.vector_value(value, shape);
        self.scopes = caller;
        self.inline_stack.pop();
        lanes.map(Some)
    }

    /// The lanes of a helper that is inlined: its statements are hoisted, its result locals are the value.
    fn inlined_vector(
        &mut self,
        call: Node<'_>,
        func: Node<'t>,
        name: &str,
        shape: (E, u8),
    ) -> R<Option<Vec<ScalarExpr>>> {
        // a function template returns `T`, which is the vector only once the call deduces it: the inlined body says
        let template = func
            .parent()
            .is_some_and(|p| p.kind() == "template_declaration");
        if !template && self.returned_vector(func) != Some(shape) {
            return Ok(None);
        }
        let mut body = Vec::new();
        let r = self.inline_function(call, func, name, None, &mut body)?;
        self.hoisted.append(&mut body);
        Ok(match r {
            Some(Returned::Vector(lanes)) if lanes.len() == usize::from(shape.1) => Some(lanes),
            _ => None,
        })
    }

    /// The expression of `func`'s only statement, `return e;`, when it is a plain function returning `shape` by value.
    fn only_returned(&self, func: Node<'t>, shape: (E, u8)) -> Option<Node<'t>> {
        let by_value = func
            .child_by_field_name("declarator")
            .is_some_and(|d| d.kind() == "function_declarator");
        let returns = func.child_by_field_name("type")?;
        let template = func
            .parent()
            .is_some_and(|p| p.kind() == "template_declaration");
        if !by_value || template || self.written_vector(text(returns, self.src)) != Some(shape) {
            return None;
        }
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
