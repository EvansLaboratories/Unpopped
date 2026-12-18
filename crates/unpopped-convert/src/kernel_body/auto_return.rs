// SPDX-License-Identifier: MIT OR Apache-2.0
//! **U77**: a function declared `auto` (no trailing return type). C++ deduces the return type from its `return` statements;
//! here every `return` must carry a value whose type is certain from the parameters' declared types alone (a literal, a
//! parameter, a parenthesised expression, `+ - * /` on those), and all of them must agree. Anything else declines by name.

use super::deduce::{arithmetic_type, c_spelling, literal_spelling};
use super::{R, Walker, text};
use std::collections::HashMap;
use tree_sitter::Node;
use unpopped_vocab::ElementKind as E;

/// Every value-carrying `return` expression under `n`, leaving nested lambdas to their own return type. `false` when a
/// `return;` with no value is met.
fn return_values<'t>(n: Node<'t>, out: &mut Vec<Node<'t>>) -> bool {
    if n.kind() == "return_statement" {
        return match n.named_child(0).filter(|c| c.kind() != "comment") {
            Some(v) => {
                out.push(v);
                true
            }
            None => false,
        };
    }
    let mut cursor = n.walk();
    n.named_children(&mut cursor)
        .filter(|c| c.kind() != "lambda_expression")
        .all(|c| return_values(c, out))
}

/// The element type whose C spelling is `s`.
fn element_of(s: &str) -> Option<E> {
    [E::F32, E::F64, E::I32, E::U32, E::I64, E::U64]
        .into_iter()
        .find(|e| c_spelling(*e) == Some(s))
}

type Params = HashMap<String, &'static str>;

impl Walker<'_, '_> {
    /// The scalar type an `auto` function returns, or a decline naming why it is not certain.
    pub(super) fn auto_return(&self, func: Node<'_>) -> R<E> {
        let Some(body) = func.child_by_field_name("body") else {
            return self.not_yet(func, "an `auto` function without a body");
        };
        let mut values = Vec::new();
        if !return_values(body, &mut values) || values.is_empty() {
            return self.not_yet(
                func,
                "an `auto` function with a `return` that carries no value",
            );
        }
        let params = self.param_spellings(func);
        let mut found: Option<&'static str> = None;
        for v in values {
            let Some(s) = self.static_spelling(v, &params) else {
                return self.not_yet(
                    v,
                    "an `auto` return whose type is not certain from the parameters",
                );
            };
            if found.is_some_and(|f| f != s) {
                return self.not_yet(v, "an `auto` function whose returns differ in type");
            }
            found = Some(s);
        }
        match found.and_then(element_of) {
            Some(e) => Ok(e),
            None => self.not_yet(func, "an `auto` return of a type that is not lifted"),
        }
    }

    /// The C spelling of each by-value scalar parameter, by name.
    fn param_spellings(&self, func: Node<'_>) -> Params {
        let mut map = Params::new();
        let Some(list) = super::inline::callee_params(func) else {
            return map;
        };
        let mut cursor = list.walk();
        for p in list.named_children(&mut cursor) {
            let (Some(d), Some(t)) = (
                p.child_by_field_name("declarator"),
                p.child_by_field_name("type"),
            ) else {
                continue;
            };
            if d.kind() != "identifier" {
                continue;
            }
            if let Ok(e) = self.type_of(Some(t), p)
                && let Some(s) = c_spelling(e)
            {
                map.insert(text(d, self.src).to_string(), s);
            }
        }
        map
    }

    /// The type of `n` from literals and the parameters' declared types, `None` when it is not certain.
    fn static_spelling(&self, n: Node<'_>, params: &Params) -> Option<&'static str> {
        match n.kind() {
            "number_literal" => literal_spelling(text(n, self.src)),
            "identifier" => params.get(text(n, self.src)).copied(),
            "parenthesized_expression" => self.static_spelling(n.named_child(0)?, params),
            "binary_expression" => {
                let op = text(n.child_by_field_name("operator")?, self.src);
                let l = self.static_spelling(n.child_by_field_name("left")?, params)?;
                let r = self.static_spelling(n.child_by_field_name("right")?, params)?;
                arithmetic_type(op, l, r)
            }
            _ => None,
        }
    }
}
