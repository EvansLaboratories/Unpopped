// SPDX-License-Identifier: MIT OR Apache-2.0
//! `a + b`, `-a` and `v += w` of CUDA vector types (ROADMAP U19). C has no such operator, so it means what the source's own free
//! `operator+` (`-`, `*`, `/`, `+=` and so on) says: the one definition whose result and parameters fit is inlined like a helper.
//! Member operators, operator templates and the other unary operators are not read here.

use super::inline::{MAX_DEPTH, callee_params};
use super::returns::{RetTy, Returned};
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
                // `float2& operator+=(...)`: the reference wraps the function declarator
                .and_then(|d| match d.kind() {
                    "reference_declarator" => d.named_child(0),
                    _ => Some(d),
                })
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
    /// The lanes of `l op r` or `-x` through the source's own operator; `None` when `n` is neither.
    pub(super) fn vector_operator(
        &mut self,
        n: Node<'_>,
        shape: (E, u8),
    ) -> R<Option<Vec<ScalarExpr>>> {
        let (name, args) = if let Some((l, op, r)) = self.operator_parts(n) {
            (format!("operator{op}"), vec![l, r])
        } else if let Some(x) = self.minus_argument(n) {
            ("operator-".to_string(), vec![x])
        } else {
            return Ok(None);
        };
        let operands: Vec<_> = args.iter().map(|a| self.operand(*a, 0)).collect();
        let fits: Vec<_> = self
            .operators_fitting(&name, &operands)
            .into_iter()
            .filter(|f| self.returned_vector(*f) == Some(shape))
            .collect();
        let Some(func) = self.only_operator(n, &name, &fits)? else {
            return Ok(None);
        };
        let mut body = Vec::new();
        let mut bound = HashMap::new();
        for (p, a) in parameters(func).into_iter().zip(args) {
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

    /// `v op= rhs` of a vector local through the source's own `operator op=`, whose first parameter (a `T&`) is `v` itself.
    /// `false` when the source has none that fits. The value the operator returns is not used.
    pub(super) fn vector_compound(
        &mut self,
        target: Sym,
        op: &str,
        rhs: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<bool> {
        let Sym::Vector(_, elem, lanes) = target else {
            return Ok(false);
        };
        let name = format!("operator{}=", op.trim_end_matches('='));
        let operands = [Operand::Vector(elem, lanes), self.operand(rhs, 0)];
        let fits: Vec<_> = self
            .operators_fitting(&name, &operands)
            .into_iter()
            .filter(|f| self.target_name(*f).is_some())
            .collect();
        let Some(func) = self.only_operator(rhs, &name, &fits)? else {
            return Ok(false);
        };
        let params = parameters(func);
        let Some(written) = self.target_name(func) else {
            return Ok(false);
        };
        let (pname, sym) = self.bind_argument(params[1], rhs, out)?;
        let bound = HashMap::from([(written, target), (pname, sym)]);
        let returns_nothing = func
            .child_by_field_name("type")
            .is_some_and(|t| text(t, self.src) == "void");
        let ret_ty = (!returns_nothing).then_some(RetTy::Vector(elem, lanes));
        self.flush(out);
        self.inline_bound(rhs, func, &name, (ret_ty, bound), out)?;
        Ok(true)
    }

    /// The name of a first parameter written `T& a` (not `const`): the one a compound assignment writes.
    fn target_name(&self, func: Node<'_>) -> Option<String> {
        let p = *parameters(func).first()?;
        let d = p.child_by_field_name("declarator")?;
        if d.kind() != "reference_declarator" || super::has_const(p, self.src) {
            return None;
        }
        let id = d.named_child(0).filter(|i| i.kind() == "identifier")?;
        Some(text(id, self.src).to_string())
    }

    /// The one operator of `fits`, checked for what inlining cannot take; `None` when nothing fits.
    fn only_operator(&self, at: Node<'_>, name: &str, fits: &[Node<'t>]) -> R<Option<Node<'t>>> {
        let func = match fits {
            [] => return Ok(None),
            [one] => *one,
            _ => return self.not_yet(at, format!("`{name}`: more than one overload fits")),
        };
        if self.inline_stack.len() >= MAX_DEPTH || self.inline_stack.iter().any(|n| n == name) {
            return self.not_yet(at, format!("a recursive call to `{name}`"));
        }
        if find_volatile(func, self.src, |_| false).is_some() {
            return self.not_yet(at, VOLATILE.to_string());
        }
        Ok(Some(func))
    }

    /// The operand of a unary `-`.
    fn minus_argument<'n>(&self, n: Node<'n>) -> Option<Node<'n>> {
        let minus = n.kind() == "unary_expression"
            && text(n.child_by_field_name("operator")?, self.src) == "-";
        minus.then(|| n.child_by_field_name("argument")).flatten()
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

    /// The free definitions of `name` whose parameters fit `operands`.
    fn operators_fitting(&self, name: &str, operands: &[Operand]) -> Vec<Node<'t>> {
        let mut all = Vec::new();
        if let Some(root) = self.root {
            free_operators(root, self.src, name, &mut all);
        }
        all.retain(|f| {
            let params = parameters(*f);
            params.len() == operands.len()
                && params.iter().zip(operands).all(|(p, a)| match *a {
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
            "unary_expression" => self.negated_operand(n, depth),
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
            .operators_fitting(&format!("operator{op}"), &operands)
            .into_iter()
            .map(|f| self.returned_vector(f));
        match results.next() {
            Some(Some((e, k))) if results.all(|x| x == Some((e, k))) => Operand::Vector(e, k),
            _ => Operand::Unknown,
        }
    }

    /// `-x`: a scalar stays one, and a vector negates to its own type.
    fn negated_operand(&mut self, n: Node<'_>, depth: usize) -> Operand {
        self.minus_argument(n)
            .map_or(Operand::Unknown, |x| self.operand(x, depth + 1))
    }
}
