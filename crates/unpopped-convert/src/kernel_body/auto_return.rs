// SPDX-License-Identifier: MIT OR Apache-2.0
//! **U77**: a function declared `auto` (no trailing return type). C++ deduces the return type from its `return` statements;
//! here every `return` must carry a value whose type is certain from the parameters' declared types alone (a literal, a
//! parameter, a parenthesised expression, `+ - * / %`, `& | ^` and shifts on those), and all of them must agree. Anything
//! else declines by name. A lambda without `-> T` is deduced the same way, its own locals and captured scalars included.

use super::deduce::{arithmetic_type, c_spelling, literal_spelling};
use super::{R, Walker, text};
use std::collections::HashMap;
use tree_sitter::Node;
use unpopped_vocab::ElementKind as E;

/// The element type whose C spelling is `s`.
fn element_of(s: &str) -> Option<E> {
    [E::F32, E::F64, E::I32, E::U32, E::I64, E::U64]
        .into_iter()
        .find(|e| c_spelling(*e) == Some(s))
}

type Params = HashMap<String, &'static str>;

/// The identifier a declarator declares, through any pointer, reference, array or initialiser around it.
fn declared_name(d: Node<'_>) -> Option<Node<'_>> {
    if d.kind() == "identifier" {
        return Some(d);
    }
    d.child_by_field_name("declarator")
        .or_else(|| d.named_child(0))
        .and_then(declared_name)
}

impl Walker<'_, '_> {
    /// The scalar type an `auto` function returns, or a decline naming why it is not certain.
    pub(super) fn auto_return(&self, func: Node<'_>) -> R<E> {
        self.deduced_return(func, &self.param_spellings(func))
    }

    /// The scalar type a lambda without `-> T` returns. A name is, innermost first, a local of the body, a parameter, or a
    /// captured scalar of `env`; a local or parameter whose type is not certain hides the outer name.
    pub(super) fn lambda_return(&self, func: Node<'_>, env: &[(String, Option<u32>)]) -> R<E> {
        let mut names = Params::new();
        for (name, local) in env {
            let spelling = local
                .filter(|l| !self.bools.locals.contains(l))
                .and_then(|l| self.locals.get(l as usize))
                .and_then(|d| c_spelling(d.elem));
            match spelling {
                Some(s) => names.insert(name.clone(), s),
                None => names.remove(name),
            };
        }
        if let Some(list) = super::inline::callee_params(func) {
            let params = self.param_spellings(func);
            let mut cursor = list.walk();
            for p in list.named_children(&mut cursor) {
                if let Some(name) = p.child_by_field_name("declarator").and_then(declared_name) {
                    let name = text(name, self.src);
                    match params.get(name) {
                        Some(s) => names.insert(name.to_string(), s),
                        None => names.remove(name),
                    };
                }
            }
        }
        self.deduced_return(func, &names)
    }

    /// Each `return` under `n` with the type of its value as the names stand there: a block, loop or branch has its own
    /// scope, and a local of no certain type hides the outer name. Nested lambdas keep their own returns. `false` when
    /// the type cannot be read at all: a `return;` with no value, or a type alias of the body.
    fn scoped_returns<'t>(
        &self,
        n: Node<'t>,
        names: &mut Params,
        out: &mut Vec<(Node<'t>, Option<&'static str>)>,
    ) -> bool {
        match n.kind() {
            "lambda_expression" => return true,
            "alias_declaration" | "type_definition" => return false,
            "return_statement" => {
                let Some(v) = n.named_child(0).filter(|c| c.kind() != "comment") else {
                    return false;
                };
                out.push((v, self.static_spelling(v, names)));
                return true;
            }
            "declaration" => self.declare_spellings(n, names),
            _ => {}
        }
        let scoped = matches!(
            n.kind(),
            "compound_statement"
                | "for_statement"
                | "for_range_loop"
                | "if_statement"
                | "while_statement"
                | "switch_statement"
        );
        let mut inner = scoped.then(|| names.clone());
        let names = inner.as_mut().unwrap_or(names);
        // a range loop's variable is in the loop's own scope
        if n.kind() == "for_range_loop" {
            self.declare_spellings(n, names);
        }
        let mut cursor = n.walk();
        n.named_children(&mut cursor)
            .all(|c| self.scoped_returns(c, names, out))
    }

    /// Puts the scalars `n` declares in `names`, and takes out every other name it declares.
    fn declare_spellings(&self, n: Node<'_>, names: &mut Params) {
        let spelled = n
            .child_by_field_name("type")
            .and_then(|t| self.type_of(Some(t), n).ok())
            .and_then(c_spelling);
        let mut cursor = n.walk();
        for d in n.children_by_field_name("declarator", &mut cursor) {
            let Some(name) = declared_name(d) else {
                continue;
            };
            let inner = if d.kind() == "init_declarator" {
                d.child_by_field_name("declarator")
            } else {
                Some(d)
            };
            let name = text(name, self.src).to_string();
            match spelled.filter(|_| inner.is_some_and(|i| i.kind() == "identifier")) {
                Some(s) => names.insert(name, s),
                None => names.remove(&name),
            };
        }
    }

    fn deduced_return(&self, func: Node<'_>, names: &Params) -> R<E> {
        let Some(body) = func.child_by_field_name("body") else {
            return self.not_yet(func, "an `auto` function without a body");
        };
        let mut values = Vec::new();
        if !self.scoped_returns(body, &mut names.clone(), &mut values) || values.is_empty() {
            return self.not_yet(
                func,
                "an `auto` function with a `return` that carries no value",
            );
        }
        let mut found: Option<&'static str> = None;
        for (v, spelled) in values {
            let Some(s) = spelled else {
                return self.not_yet(
                    v,
                    "an `auto` return whose type is not certain from the declared types",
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
                const INTEGERS: [&str; 4] =
                    ["int", "unsigned int", "long long", "unsigned long long"];
                match op {
                    "&" | "|" | "^" if l == r && INTEGERS.contains(&l) => Some(l),
                    "<<" | ">>" if INTEGERS.contains(&l) && INTEGERS.contains(&r) => Some(l),
                    _ => arithmetic_type(op, l, r),
                }
            }
            _ => None,
        }
    }
}
