// SPDX-License-Identifier: MIT OR Apache-2.0
//! `a + b` of CUDA vector types (ROADMAP U19). C has no such operator, so it means what the source's own free
//! `operator+` (`-`, `*`, `/`) says: the one definition whose result and parameters fit is inlined like a helper.
//! Member operators, operator templates, compound assignments and unary operators are not read here.

use super::inline::{MAX_DEPTH, callee_params};
use super::returns::Returned;
use super::tree::{VOLATILE, find_volatile};
use super::*;

/// What an operand is, as far as choosing an overload needs to know without evaluating it.
#[derive(Clone, Copy, PartialEq)]
enum Operand {
    Vector(E, u8),
    Scalar,
    Unknown,
}

/// The free (not member, not template) definitions named `name` under `n`.
fn free_operators<'t>(n: Node<'t>, src: &str, name: &str, out: &mut Vec<Node<'t>>) {
    match n.kind() {
        "field_declaration_list" | "compound_statement" | "template_declaration" => {}
        "function_definition" => {
            let named = n
                .child_by_field_name("declarator")
                .filter(|d| d.kind() == "function_declarator")
                .and_then(|d| d.child_by_field_name("declarator"))
                .is_some_and(|d| {
                    d.kind() == "operator_name"
                        && text(d, src).split_whitespace().collect::<String>() == name
                });
            if named {
                out.push(n);
            }
        }
        _ => {
            let mut c = n.walk();
            for child in n.named_children(&mut c) {
                free_operators(child, src, name, out);
            }
        }
    }
}

fn parameters(func: Node<'_>) -> Vec<Node<'_>> {
    callee_params(func).map_or_else(Vec::new, |list| {
        let mut c = list.walk();
        list.named_children(&mut c)
            .filter(|p| p.kind() != "comment")
            .collect()
    })
}

impl<'s, 't> Walker<'s, 't> {
    /// The lanes of `l op r` through the source's own operator; `None` when `n` is not such an expression.
    pub(super) fn vector_operator(
        &mut self,
        n: Node<'_>,
        shape: (E, u8),
    ) -> R<Option<Vec<ScalarExpr>>> {
        let Some((l, op, r)) = self.operator_parts(n) else {
            return Ok(None);
        };
        let name = format!("operator{op}");
        let operands = [self.operand(l, 0), self.operand(r, 0)];
        let fits: Vec<_> = self
            .operators_fitting(&name, operands)
            .into_iter()
            .filter(|f| self.returned_vector(*f) == Some(shape))
            .collect();
        let func = match fits.as_slice() {
            [] => return Ok(None),
            [one] => *one,
            _ => return self.not_yet(n, format!("`{name}`: more than one overload fits")),
        };
        if self.inline_stack.len() >= MAX_DEPTH || self.inline_stack.contains(&name) {
            return self.not_yet(n, format!("a recursive call to `{name}`"));
        }
        if find_volatile(func, self.src, |_| false).is_some() {
            return self.not_yet(n, VOLATILE.to_string());
        }
        let mut body = Vec::new();
        let mut bound = HashMap::new();
        for (p, a) in parameters(func).into_iter().zip([l, r]) {
            let (pname, sym) = self.bind_argument(p, a, &mut body)?;
            bound.insert(pname, sym);
        }
        let ret_ty = self.return_type(func)?;
        let result = self.inline_bound(n, func, &name, (ret_ty, bound), &mut body)?;
        self.hoisted.append(&mut body);
        match result {
            Some(Returned::Vector(lanes)) if lanes.len() == usize::from(shape.1) => Ok(Some(lanes)),
            _ => self.not_yet(n, format!("`{name}`, which does not return a vector value")),
        }
    }

    fn operator_parts<'n>(&self, n: Node<'n>) -> Option<(Node<'n>, &'s str, Node<'n>)> {
        if n.kind() != "binary_expression" {
            return None;
        }
        let op = text(n.child_by_field_name("operator")?, self.src);
        matches!(op, "+" | "-" | "*" | "/").then_some((
            n.child_by_field_name("left")?,
            op,
            n.child_by_field_name("right")?,
        ))
    }

    /// The free definitions of `name` whose two parameters fit `operands`.
    fn operators_fitting(&self, name: &str, operands: [Operand; 2]) -> Vec<Node<'t>> {
        let mut all = Vec::new();
        if let Some(root) = self.root {
            free_operators(root, self.src, name, &mut all);
        }
        all.retain(|f| {
            let params = parameters(*f);
            params.len() == 2
                && params.iter().zip(operands).all(|(p, a)| match a {
                    Operand::Vector(e, k) => self.vector_parameter(*p) == Some((e, k)),
                    Operand::Scalar => self.vector_parameter(*p).is_none(),
                    Operand::Unknown => true,
                })
        });
        all
    }

    fn operand(&mut self, n: Node<'_>, depth: usize) -> Operand {
        if depth >= MAX_DEPTH {
            return Operand::Unknown;
        }
        match n.kind() {
            "number_literal" => Operand::Scalar,
            "identifier" => {
                match self.lookup(text(n, self.src)) {
                    Some(
                        Sym::Vector(_, e, k) | Sym::VecAlloc(_, e, k) | Sym::VecElement(_, e, k),
                    ) if k > 1 => Operand::Vector(e, k),
                    Some(Sym::Scalar(..)) => Operand::Scalar,
                    _ => Operand::Unknown,
                }
            }
            "parenthesized_expression" => n
                .named_child(0)
                .map_or(Operand::Unknown, |x| self.operand(x, depth + 1)),
            "subscript_expression" | "pointer_expression" => self.memory_operand(n),
            // a lane of a vector (`v.x`)
            "field_expression" => match n.child_by_field_name("argument") {
                Some(a) if matches!(self.operand(a, depth + 1), Operand::Vector(..)) => {
                    Operand::Scalar
                }
                _ => Operand::Unknown,
            },
            "call_expression" => self.call_operand(n),
            "binary_expression" => self.binary_operand(n, depth),
            _ => Operand::Unknown,
        }
    }

    /// A read of a vector in memory: only its type is wanted, so what the probe emitted is dropped.
    fn memory_operand(&mut self, n: Node<'_>) -> Operand {
        if self.has_effects(n) {
            return Operand::Unknown;
        }
        let (locals, hoisted) = (self.locals.len(), self.hoisted.len());
        let target = self.vector_target(n).ok().flatten();
        self.locals.truncate(locals);
        self.hoisted.truncate(hoisted);
        target.map_or(Operand::Unknown, |(p, _)| {
            Operand::Vector(p.pointee, p.lanes)
        })
    }

    /// `make_<type>(...)`, or a call to a function of this source that returns a vector.
    fn call_operand(&self, n: Node<'_>) -> Operand {
        let Some(f) = n.child_by_field_name("function") else {
            return Operand::Unknown;
        };
        let callee = text(f, self.src);
        callee
            .strip_prefix("make_")
            .and_then(vector_type)
            .or_else(|| {
                let func = self.functions.get(self.short_callee(callee))?;
                self.returned_vector(*func)
            })
            .map_or(Operand::Unknown, |(e, k)| Operand::Vector(e, k))
    }

    /// The result of a nested `l op r`, known when every operator fitting its operands returns the same vector type.
    fn binary_operand(&mut self, n: Node<'_>, depth: usize) -> Operand {
        let Some((l, op, r)) = self.operator_parts(n) else {
            return Operand::Unknown;
        };
        let operands = [self.operand(l, depth + 1), self.operand(r, depth + 1)];
        if operands == [Operand::Scalar; 2] {
            return Operand::Scalar;
        }
        let mut results = self
            .operators_fitting(&format!("operator{op}"), operands)
            .into_iter()
            .map(|f| self.returned_vector(f));
        match results.next() {
            Some(Some((e, k))) if results.all(|x| x == Some((e, k))) => Operand::Vector(e, k),
            _ => Operand::Unknown,
        }
    }
}
