// SPDX-License-Identifier: MIT OR Apache-2.0
//! `std::is_same<A, B>::value` and `std::is_same_v<A, B>` (ROADMAP U19): a constant, true when the two types are the same type.
//! Both types are read through the aliases in scope (a deduced or stated template parameter is one). A type that is not known
//! here (a template parameter with no value), or two spellings of one element type that the walker cannot tell apart (`char`
//! and `signed char`), decline by name rather than guess.

use super::scalars::vector_type;
use super::*;

/// The two arguments of `<A, B>` in `text`, split at the comma that is not inside a nested `<...>` or `(...)`.
fn two_arguments(inner: &str) -> Option<(&str, &str)> {
    let mut depth = 0i32;
    for (i, c) in inner.char_indices() {
        match c {
            '<' | '(' => depth += 1,
            '>' | ')' => depth -= 1,
            ',' if depth == 0 => return Some((inner[..i].trim(), inner[i + 1..].trim())),
            _ => {}
        }
    }
    None
}

/// `A, B` of `std::is_same<A, B>::value` or `std::is_same_v<A, B>`; `None` for any other text.
fn is_same_arguments(t: &str) -> Option<(String, String)> {
    let t = t.trim().trim_start_matches("::");
    let rest = t
        .strip_prefix("std::is_same_v<")
        .map(|r| (r, ""))
        .or_else(|| t.strip_prefix("std::is_same<").map(|r| (r, "::value")))?;
    let (body, tail) = rest;
    let close = body.rfind('>')?;
    if body[close + 1..].trim() != tail {
        return None;
    }
    let (a, b) = two_arguments(&body[..close])?;
    let norm = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
    Some((norm(a), norm(b)))
}

impl Walker<'_, '_> {
    /// The constant `std::is_same` is for the expression text `t` at `n`; `None` when `t` is not one.
    pub(super) fn is_same_value(&self, n: Node<'_>, t: &str) -> Option<R<(ScalarExpr, E)>> {
        let (a, b) = is_same_arguments(t)?;
        Some(
            self.same_type(n, &a, &b)
                .map(|same| (ScalarExpr::ConstInt(i128::from(same), E::I32), E::I32)),
        )
    }

    /// Whether the types written `a` and `b` are one type, through the aliases in scope.
    fn same_type(&self, n: Node<'_>, a: &str, b: &str) -> R<bool> {
        let (a, b) = (self.resolve_type_text(a), self.resolve_type_text(b));
        for t in [&a, &b] {
            if !self.known_type(t) {
                return self.not_yet(
                    n,
                    format!("`std::is_same` of the type `{t}`, which has no value here"),
                );
            }
        }
        if a == b {
            return Ok(true);
        }
        match (self.ctype(&a), self.ctype(&b)) {
            (Ok(x), Ok(y)) if x == y => self.not_yet(
                n,
                format!("`std::is_same` of `{a}` and `{b}`, two spellings the walker reads as one element type"),
            ),
            _ => Ok(false),
        }
    }

    /// A type the walker can name: a scalar, a CUDA vector or a struct of this source.
    fn known_type(&self, t: &str) -> bool {
        self.ctype(t).is_ok() || vector_type(t).is_some() || self.is_struct(t)
    }
}
