// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Assignment and the comma operator inside an expression** (`while ((x = a[i++]) != 0)`, `i++, j++`; ROADMAP U19). The
//! side effect is hoisted before the statement like an increment's, so a guarded operand runs it only when reached.

use super::*;

impl<'s, 't> Walker<'s, 't> {
    /// `x = e` (and `x += e`) as a value: the stored value of a named scalar. Any other target declines, because reading it
    /// back would run its index a second time.
    pub(super) fn assignment_value(&mut self, n: Node<'_>) -> R<(ScalarExpr, E)> {
        let target = n
            .child_by_field_name("left")
            .filter(|l| l.kind() == "identifier");
        let named = target.and_then(|t| match self.lookup(text(t, self.src)) {
            Some(Sym::Scalar(local, ..)) => Some((t, self.bools.locals.contains(&local))),
            Some(Sym::VecAlloc(alloc, _, 1)) => Some((t, self.bools.allocs.contains(&alloc))),
            Some(Sym::Element(place, _)) => Some((t, self.is_bool_place(&place))),
            _ => None,
        });
        let Some((target, boolean)) = named else {
            return self.not_yet(
                n,
                "an assignment as a value to something that is not a named scalar",
            );
        };
        let mut stmts = Vec::new();
        self.assignment(n, &mut stmts)?;
        self.hoisted.append(&mut stmts);
        let (value, ty) = self.expr(target)?;
        let copy = self.new_local(ty);
        if boolean {
            self.bools.locals.insert(copy);
        }
        self.hoisted.push(Stmt::Let {
            local: copy,
            init: value,
        });
        Ok((ScalarExpr::Local(copy), ty))
    }

    /// Whether evaluating `n` may write something: an assignment, an increment, or a call that can (a function or lambda of
    /// the source, a method, an atomic).
    pub(super) fn may_write(&self, n: Node<'_>) -> bool {
        let own = match n.kind() {
            "assignment_expression" | "update_expression" => true,
            "call_expression" => n.child_by_field_name("function").is_none_or(|f| {
                let name = text(f, self.src);
                // a named cast is not a call: only its operand, walked below, can write
                let cast = ["static_cast<", "reinterpret_cast<", "const_cast<"]
                    .iter()
                    .any(|c| name.starts_with(c));
                if cast {
                    return false;
                }
                matches!(f.kind(), "field_expression" | "template_function")
                    || name.starts_with("atomic")
                    || self.functions.contains_key(name)
            }),
            _ => false,
        };
        let mut c = n.walk();
        own || n.children(&mut c).any(|k| self.may_write(k))
    }

    /// `a, b` as a value: `a` for its effect, then `b`.
    pub(super) fn comma_value(&mut self, n: Node<'_>) -> R<(ScalarExpr, E)> {
        let (Some(left), Some(right)) = (
            n.child_by_field_name("left"),
            n.child_by_field_name("right"),
        ) else {
            return self.not_yet(n, "a comma expression of an unexpected shape");
        };
        let mut stmts = Vec::new();
        self.effect(left, &mut stmts)?;
        self.hoisted.append(&mut stmts);
        self.expr_raw(right)
    }

    /// An expression run for its side effect alone. One with none declines: C allows it, but it is usually a mistake.
    pub(super) fn effect(&mut self, n: Node<'_>, out: &mut Vec<Stmt>) -> R<()> {
        match n.kind() {
            "assignment_expression" => self.assignment(n, out),
            "update_expression" => self.update(n, out),
            "call_expression" => self.call_statement(n, out),
            "parenthesized_expression" => match n.named_child(0) {
                Some(inner) => self.effect(inner, out),
                None => self.not_yet(n, "an empty parenthesis"),
            },
            "comma_expression" => {
                let (Some(left), Some(right)) = (
                    n.child_by_field_name("left"),
                    n.child_by_field_name("right"),
                ) else {
                    return self.not_yet(n, "a comma expression of an unexpected shape");
                };
                self.effect(left, out)?;
                self.effect(right, out)
            }
            other => self.not_yet(n, format!("a `{other}` evaluated for its effect")),
        }
    }
}
