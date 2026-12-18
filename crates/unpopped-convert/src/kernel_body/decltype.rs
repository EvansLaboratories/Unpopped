// SPDX-License-Identifier: MIT OR Apache-2.0
//! **U77**: `decltype(x) y = e;` of a scalar local `x`, and `decltype(auto) y = e;` of an initialiser that is not a
//! parenthesised name. The first declares `y` with the type `x` has; the second deduces like `auto` (a parenthesised name
//! would make it a reference, which declines). Every other `decltype` declines as before.

use super::{R, Sym, Walker, text};
use tree_sitter::Node;
use unpopped::kernel::Stmt;

impl Walker<'_, '_> {
    /// A declaration whose type is a `decltype`: `None` when it is not one of the forms above.
    pub(super) fn decltype_declaration(
        &mut self,
        n: Node<'_>,
        written: &str,
        out: &mut Vec<Stmt>,
    ) -> Option<R<()>> {
        let inner = written.strip_prefix("decltype(")?.strip_suffix(')')?.trim();
        if inner == "auto" {
            return Some(self.decltype_auto(n, out));
        }
        if inner.starts_with('(') {
            return Some(self.not_yet(n, "a `decltype((..))`, which is a reference type"));
        }
        let Some(Sym::Scalar(local, e, _)) = self.lookup(inner) else {
            return None;
        };
        if self.bools.locals.contains(&local) {
            return Some(self.not_yet(n, "a `decltype` of a `bool` local"));
        }
        Some(self.scalar_declaration(n, e, out))
    }

    /// `decltype(auto) y = e;`: `auto`'s deduction, unless `e` is a parenthesised expression.
    fn decltype_auto(&mut self, n: Node<'_>, out: &mut Vec<Stmt>) -> R<()> {
        let mut cursor = n.walk();
        let parenthesised = n
            .children_by_field_name("declarator", &mut cursor)
            .filter_map(|d| d.child_by_field_name("value"))
            .any(|v| v.kind() == "parenthesized_expression");
        if parenthesised {
            return self.not_yet(
                n,
                "a `decltype(auto)` of a parenthesised expression, which is a reference type",
            );
        }
        if text(n, self.src).contains("__shared__") {
            return self.not_yet(n, "a `__shared__ decltype(auto)`");
        }
        self.scalar_declaration_in(n, None, out)
    }
}
