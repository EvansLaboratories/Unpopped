// SPDX-License-Identifier: MIT OR Apache-2.0
//! Loop analysis for the walker: the for init and step readers, assigned-name and invariance checks (split out of `statements.rs`, ROADMAP U39 slice C2).

use super::*;

impl<'s, 't> Walker<'s, 't> {
    pub(super) fn for_init(&mut self, init: Node<'_>) -> R<Option<(String, E, ScalarExpr)>> {
        let mut cursor = init.walk();
        // a second declarator is for the general path, which declares them all
        if init.kind() != "declaration"
            || init
                .children_by_field_name("declarator", &mut cursor)
                .count()
                != 1
        {
            return Ok(None);
        }
        let ty = self.type_of(init.child_by_field_name("type"), init)?;
        let d = init.child_by_field_name("declarator");
        let (Some(d), true) = (d, int_range(ty).is_some()) else {
            return Ok(None);
        };
        let (Some(id), Some(v)) = (
            d.child_by_field_name("declarator"),
            d.child_by_field_name("value"),
        ) else {
            return Ok(None);
        };
        let (a, at) = self.expr(v)?;
        let a = self.convert(a, at, ty, v)?;
        Ok(Some((text(id, self.src).to_string(), ty, a)))
    }

    pub(super) fn for_step(
        &mut self,
        upd: Node<'_>,
        counter: &str,
        ty: E,
        down: bool,
        assigned: &HashSet<String>,
    ) -> R<Option<ScalarExpr>> {
        // an update that moves the counter the way the condition tests: `++` / `+=` up, `--` / `-=` down
        let (inc, assign) = if down { ("--", "-=") } else { ("++", "+=") };
        let sign = if down { -1 } else { 1 };
        match upd.kind() {
            "update_expression" => {
                let ok = upd
                    .child_by_field_name("argument")
                    .is_some_and(|a| text(a, self.src) == counter)
                    && upd
                        .child_by_field_name("operator")
                        .is_some_and(|o| text(o, self.src) == inc);
                Ok(ok.then_some(ScalarExpr::ConstInt(sign, ty)))
            }
            "assignment_expression" => {
                let l = upd.child_by_field_name("left");
                let op = upd.child_by_field_name("operator");
                let r = upd.child_by_field_name("right");
                let (Some(l), Some(op), Some(r)) = (l, op, r) else {
                    return Ok(None);
                };
                if text(l, self.src) != counter || text(op, self.src) != assign {
                    return Ok(None);
                }
                self.require_invariant(r, assigned)?;
                let (s, st) = self.expr(r)?;
                let s = self.convert(s, st, ty, r)?;
                Ok(Some(if down {
                    ScalarExpr::Sub(Box::new(ScalarExpr::ConstInt(0, ty)), Box::new(s))
                } else {
                    s
                }))
            }
            _ => Ok(None),
        }
    }

    /// The names that can change while the loop `n` runs: those assigned inside it (its body and update), plus every name passed
    /// to a reference or pointer parameter of a source-defined function it calls (the callee can assign through it). A call
    /// that cannot be matched to its definition counts every name the function assigns anywhere. A bound naming a variable
    /// assigned only *outside* the loop (an enclosing loop's counter, a value set before it) is the same on every iteration.
    pub(super) fn loop_assigned(&mut self, n: Node<'_>) -> HashSet<String> {
        let mut out = HashSet::new();
        collect_assigned(n, self.src, &mut out);
        if !self.add_escaping_args(n, &mut out) {
            out.clone_from(&self.assigned);
        }
        let mut members = Vec::new();
        member_targets(n, &mut members);
        out.extend(members.iter().map(|&m| unspaced(m, self.src)));
        self.add_aliases(&members, &mut out);
        out
    }

    /// Adds the other names of what `out` and `members` assign: two reference parameters can name one object.
    fn add_aliases(&mut self, members: &[Node<'_>], out: &mut HashSet<String>) {
        let mut targets: Vec<Sym> = out.iter().filter_map(|name| self.lookup(name)).collect();
        for &m in members {
            targets.extend(self.named_symbol(m));
        }
        let names: HashSet<String> = self.scopes.iter().flat_map(|s| s.keys().cloned()).collect();
        for name in &names {
            if let Some(sym) = self.lookup(name)
                && targets.iter().any(|t| same_object(t, &sym))
            {
                out.insert(name.clone());
            }
        }
        // a member is the same scalar local however it is reached (`b.p.n`, or `a.n` where `a` is `b.p`)
        for t in &targets {
            if let Sym::Scalar(local, ..) = t {
                out.insert(format!("#{local}"));
            }
        }
    }

    /// Adds the names a defined function called inside `n` can assign through its arguments; `false` if a call has no usable
    /// definition (the caller then falls back to the function-wide set).
    pub(super) fn add_escaping_args(&self, n: Node<'_>, out: &mut HashSet<String>) -> bool {
        if n.kind() == "call_expression"
            && let Some(f) = n.child_by_field_name("function")
            && let Some(&func) = self.functions.get(text(f, self.src))
        {
            let params = super::inline::callee_params(func);
            let args = self.call_args(n);
            let Some(params) = params else { return false };
            let mut c = params.walk();
            let params: Vec<_> = params.named_children(&mut c).collect();
            if params.len() != args.len() {
                return false;
            }
            for (p, a) in params.into_iter().zip(args) {
                let t = text(p, self.src);
                if p.kind() != "parameter_declaration" {
                    // a shape not understood (a variadic, a default): anything in the argument may alias
                    collect_identifiers(a, self.src, out);
                } else if t.contains('&') {
                    // a reference: the callee assigns the argument's variable itself
                    lvalue_roots(a, self.src, out);
                } else if t.contains('*') {
                    // a pointer: a scalar local is reachable only as `&local`; an offset (`p + n`) only names elements
                    address_taken(a, self.src, out);
                }
                // a by-value parameter is the callee's own copy
            }
        }
        let mut c = n.walk();
        n.named_children(&mut c)
            .all(|k| self.add_escaping_args(k, out))
    }

    /// A `For` bound is read once by the IR and every iteration by C: they agree only if nothing it names is assigned while the
    /// loop runs (`assigned`, from `loop_assigned`) and nothing is loaded from memory.
    pub(super) fn require_invariant(&mut self, n: Node<'_>, assigned: &HashSet<String>) -> R<()> {
        // `sizeof` does not evaluate its operand
        if n.kind() == "sizeof_expression" {
            return Ok(());
        }
        let is_cast = n.kind() == "call_expression"
            && n.child_by_field_name("function")
                .is_some_and(|f| text(f, self.src).starts_with("static_cast<"));
        // a `static_cast<T>(x)` is a conversion of its operand, which is checked below like any other
        if n.kind() == "subscript_expression" || (n.kind() == "call_expression" && !is_cast) {
            return self.not_yet(n, "a loop bound that reads memory or calls a function");
        }
        let named = match n.kind() {
            "identifier" => assigned.contains(text(n, self.src)),
            "field_expression" => assigned.contains(&unspaced(n, self.src)),
            _ => false,
        } || matches!(
            self.named_symbol(n),
            Some(Sym::Scalar(local, ..)) if assigned.contains(&format!("#{local}"))
        );
        if named {
            return self.not_yet(
                n,
                "a loop bound or step that names a variable the function assigns",
            );
        }
        let mut c = n.walk();
        n.named_children(&mut c)
            .try_for_each(|k| self.require_invariant(k, assigned))
    }
}

/// Whether two symbols are the same storage.
fn same_object(a: &Sym, b: &Sym) -> bool {
    match (a, b) {
        (Sym::Scalar(x, ..), Sym::Scalar(y, ..)) => x == y,
        (Sym::Vector(x, ..), Sym::Vector(y, ..)) => x == y,
        (Sym::Struct(x), Sym::Struct(y)) => std::rc::Rc::ptr_eq(x, y),
        _ => false,
    }
}

/// Adds each member assigned inside `n` (`v.s = x`, `v.a.b++`), as written without spaces.
fn member_targets<'t>(n: Node<'t>, out: &mut Vec<Node<'t>>) {
    let target = match n.kind() {
        "assignment_expression" => n.child_by_field_name("left"),
        "update_expression" => n.child_by_field_name("argument"),
        _ => None,
    };
    if let Some(t) = target.filter(|t| t.kind() == "field_expression") {
        out.push(t);
    }
    let mut c = n.walk();
    for k in n.named_children(&mut c) {
        member_targets(k, out);
    }
}

fn unspaced(n: Node<'_>, src: &str) -> String {
    text(n, src).split_whitespace().collect()
}

pub(crate) fn collect_identifiers(n: Node<'_>, src: &str, out: &mut HashSet<String>) {
    if n.kind() == "identifier" {
        out.insert(text(n, src).to_string());
    }
    let mut c = n.walk();
    for k in n.named_children(&mut c) {
        collect_identifiers(k, src, out);
    }
}

/// The variables an lvalue argument names: `x`, `x.f`, `x[i]` and `(x)` give `x`; any other shape gives every identifier in it.
pub(crate) fn lvalue_roots(n: Node<'_>, src: &str, out: &mut HashSet<String>) {
    match n.kind() {
        "identifier" => {
            out.insert(text(n, src).to_string());
        }
        "parenthesized_expression" => {
            if let Some(k) = n.named_child(0) {
                lvalue_roots(k, src, out);
            }
        }
        "subscript_expression" | "field_expression" => {
            if let Some(k) = n.child_by_field_name("argument") {
                lvalue_roots(k, src, out);
            }
        }
        _ => collect_identifiers(n, src, out),
    }
}

/// The variables whose address an argument takes (`&x`, `&x.f`, `&x[i]`): the only scalars a pointer parameter can reach.
pub(crate) fn address_taken(n: Node<'_>, src: &str, out: &mut HashSet<String>) {
    if n.kind() == "pointer_expression"
        && n.child_by_field_name("operator")
            .is_some_and(|o| text(o, src) == "&")
        && let Some(k) = n.child_by_field_name("argument")
    {
        lvalue_roots(k, src, out);
    }
    let mut c = n.walk();
    for k in n.named_children(&mut c) {
        address_taken(k, src, out);
    }
}

/// Whether `n` holds a `continue` that belongs to the loop around it (one inside a nested loop belongs to that loop).
pub(crate) fn has_continue(n: Node<'_>) -> bool {
    if n.kind() == "continue_statement" {
        return true;
    }
    if matches!(
        n.kind(),
        "for_statement" | "while_statement" | "do_statement"
    ) {
        return false;
    }
    let mut c = n.walk();
    n.children(&mut c).any(has_continue)
}

/// Whether `n` holds a `break` or a `continue` that belongs to the loop around it. One inside a nested loop belongs to that
/// loop, and a `break` inside a `switch` belongs to the `switch`.
pub(crate) fn leaves_loop(n: Node<'_>) -> bool {
    match n.kind() {
        "break_statement" | "continue_statement" => true,
        "for_statement" | "while_statement" | "do_statement" => false,
        "switch_statement" => has_continue(n),
        _ => {
            let mut c = n.walk();
            n.children(&mut c).any(leaves_loop)
        }
    }
}

/// Whether `n` holds a `return` at any depth.
pub(crate) fn has_return(n: Node<'_>) -> bool {
    let mut c = n.walk();
    n.kind() == "return_statement" || n.children(&mut c).any(has_return)
}

/// The IR's limit is exclusive: `i >= b` stops above `b - 1`, `i <= b` stops at `b + 1`.
pub(crate) fn exclusive_limit(op: &str, be: ScalarExpr, ty: E) -> ScalarExpr {
    match op {
        ">=" => ScalarExpr::Sub(Box::new(be), Box::new(ScalarExpr::ConstInt(1, ty))),
        "<=" => ScalarExpr::Add(Box::new(be), Box::new(ScalarExpr::ConstInt(1, ty))),
        _ => be,
    }
}
