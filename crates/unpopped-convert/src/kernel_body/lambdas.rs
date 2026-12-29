// SPDX-License-Identifier: MIT OR Apache-2.0
//! Lambdas of the walker: the refusal rules, the scalar environment, declaration and environment check (split out of `inline.rs`, ROADMAP U39 slice C2).

use super::inline::returns_value;
use super::*;

impl<'s, 't> Walker<'s, 't> {
    /// The decline of a lambda whose name is also a function of the source, or whose return type is deduced from a returned
    /// value and is not certain; `None` when it can be inlined. A certain deduced type is recorded for the calls.
    pub(super) fn lambda_refusal(
        &mut self,
        value: Node<'_>,
        body: Node<'_>,
        lname: &str,
    ) -> Option<R<()>> {
        let trailing = value.child_by_field_name("declarator").is_some_and(|d| {
            d.named_children(&mut d.walk())
                .any(|k| k.kind() == "trailing_return_type")
        });
        if !trailing && returns_value(body) {
            match self.lambda_return(value, &self.scalar_env()) {
                Ok(e) => self
                    .lambda_returns
                    .insert((value.start_byte(), value.end_byte()), e),
                Err(_) => {
                    return Some(self.not_yet(
                        value,
                        "a lambda whose return type is deduced and not certain (write `-> T`)",
                    ));
                }
            };
        }
        if self.functions.contains_key(lname) && !self.lambda_env.contains_key(lname) {
            return Some(self.not_yet(
                value,
                format!("a lambda named `{lname}`, which is also a function of the source"),
            ));
        }
        None
    }

    /// The locals in scope by name (`Some` for a scalar, `None` for anything else): what a lambda sees by reference.
    pub(super) fn scalar_env(&self) -> Vec<(String, Option<u32>)> {
        self.scopes
            .iter()
            .flat_map(|s| s.iter())
            .map(|(k, v)| {
                let l = if let Sym::Scalar(l, ..) = v {
                    Some(*l)
                } else {
                    None
                };
                (k.clone(), l)
            })
            .collect()
    }

    /// `auto name = [&](params) -> T { body };` (also `[]`): the lambda becomes an inlinable function under its name. It sees the
    /// caller's locals by reference; an explicit capture list, a capture by value and a deduced non-`void` return type decline.
    /// `None` when the declaration is not of that shape.
    pub(super) fn lambda_declaration(&mut self, n: Node<'_>) -> Option<R<()>> {
        let mut c = n.walk();
        let decls: Vec<_> = n.children_by_field_name("declarator", &mut c).collect();
        let [d] = decls.as_slice() else {
            return None;
        };
        let value = d
            .child_by_field_name("value")
            .filter(|v| d.kind() == "init_declarator" && v.kind() == "lambda_expression")?;
        let id = d.child_by_field_name("declarator")?;
        let lname = text(id, self.src).to_string();
        let caps = value
            .child_by_field_name("captures")
            .map_or("[]", |c| text(c, self.src));
        let caps: String = caps.split_whitespace().collect();
        if caps != "[&]" && caps != "[]" {
            return Some(self.not_yet(
                value,
                "a lambda with an explicit capture list or a capture by value",
            ));
        }
        let body = value.child_by_field_name("body")?;
        if let Some(r) = self.lambda_refusal(value, body, &lname) {
            return Some(r);
        }
        // the same node of the tree, with its lifetime: found again by byte range
        let root = self.root?;
        let node = root
            .descendant_for_byte_range(value.start_byte(), value.end_byte())
            .filter(|f| f.kind() == "lambda_expression" && f.start_byte() == value.start_byte())?;
        let env = self.scalar_env();
        self.functions.insert(lname.clone(), node);
        self.lambda_env.insert(lname, env);
        Some(Ok(()))
    }

    /// A call of a lambda declines when a scalar it captured is shadowed at the call (the body would read the wrong one).
    pub(super) fn check_lambda_env(&self, call: Node<'_>, name: &str) -> R<()> {
        let Some(env) = self.lambda_env.get(name) else {
            return Ok(());
        };
        for (k, id) in env {
            let Some(id) = id else { continue };
            if !matches!(self.lookup(k), Some(Sym::Scalar(l, ..)) if l == *id) {
                return self.not_yet(
                    call,
                    format!(
                        "a call of lambda `{name}` where its captured `{k}` is shadowed or gone"
                    ),
                );
            }
        }
        Ok(())
    }
}
