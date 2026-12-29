// SPDX-License-Identifier: MIT OR Apache-2.0
//! Statements: blocks, assignments, `if`/`while`/counted `for`, `#pragma unroll` (ROADMAP U19).

use super::globals::fold_with;
use super::pointer::byte_size;
use super::*;

/// A place in memory and the type of the element there.
type Slot = (Place, E);

/// A value and its element type.
type Typed = (ScalarExpr, E);

impl<'s, 't> Walker<'s, 't> {
    pub(super) fn block_of(&mut self, n: Node<'_>) -> R<Block> {
        self.scopes.push(HashMap::new());
        let alias_mark = self.alias_log.len();
        let mut out = Vec::new();
        let r = if n.kind() == "compound_statement" {
            let mut c = n.walk();
            let kids: Vec<_> = n.named_children(&mut c).collect();
            if self.flag_ret.is_some() {
                self.flag_seq(&kids, &mut out)
            } else {
                kids.into_iter().try_for_each(|k| self.stmt(k, &mut out))
            }
        } else if self.flag_ret.is_some() {
            self.flag_seq(&[n], &mut out)
        } else {
            self.stmt(n, &mut out)
        };
        self.scopes.pop();
        self.undo_aliases(alias_mark);
        r.map(|()| Block(out))
    }

    pub(super) fn stmt(&mut self, n: Node<'_>, out: &mut Vec<Stmt>) -> R<()> {
        if n.kind() == "preproc_call" {
            return self.pragma(n);
        }
        // a hint binds the statement right after it: any other statement drops it, a `for` takes it
        let unroll = std::mem::take(&mut self.pending_unroll);
        match n.kind() {
            "compound_statement" => {
                let b = self.block_of(n)?;
                // a nested `{ }` is a scope, not a statement: splice its statements (the IR scopes `Let` by block, so
                // keep them in a one-armed `If` would change nothing, and splicing is exact).
                out.extend(b.0);
                Ok(())
            }
            "declaration" => self.declaration(n, out),
            "alias_declaration" | "type_definition" => self.alias_statement(n),
            "static_assert_declaration" => self.static_assert(n),
            // nvcuda only wraps namespaces (`wmma`): naming it changes no lookup this walker does
            "using_declaration"
                if self.is_using_nvcuda(n)
                    || self.is_plain_using(n)
                    || self.is_using_declared_namespace(n) =>
            {
                Ok(())
            }
            "namespace_alias_definition" if self.is_declared_namespace_alias(n) => Ok(()),
            "expression_statement" => self.expression_statement(n, out),
            "if_statement" => self.if_statement(n, out),
            "while_statement" | "for_statement" | "do_statement" => {
                self.loop_statement(n, out, unroll)
            }
            "break_statement" => push(out, Stmt::Break),
            "continue_statement" => push(out, Stmt::Continue),
            "return_statement" if self.flag_ret.is_some() => self.flag_return(n, out),
            "return_statement" => self.return_statement(n, out),
            "comment" | ";" => Ok(()),
            other => self.not_yet(n, format!("a `{other}` statement")),
        }
    }

    fn loop_statement(&mut self, n: Node<'_>, out: &mut Vec<Stmt>, unroll: Unroll) -> R<()> {
        self.loop_depth += 1;
        let r = match n.kind() {
            "while_statement" => self.while_statement(n, out),
            "do_statement" => self.do_statement(n, out),
            _ => self.for_statement(n, out, unroll),
        };
        self.loop_depth -= 1;
        r?;
        self.flag_after_loop(n, out);
        Ok(())
    }

    fn return_statement(&mut self, n: Node<'_>, out: &mut Vec<Stmt>) -> R<()> {
        if let Some(call) = super::returns::returned_call(n) {
            self.call_statement(call, out)?;
            self.flush(out);
        } else if n.named_child_count() > 0 {
            return self.not_yet(n, "a `return` with a value");
        }
        push(out, Stmt::Return)
    }

    fn is_using_nvcuda(&self, n: Node<'_>) -> bool {
        let words: Vec<&str> = self.src[n.byte_range()].split_whitespace().collect();
        matches!(words.as_slice(), ["using", "namespace", "nvcuda;"])
    }

    /// `using namespace a::b;` naming a namespace this source declares: every name in it is already found under its one
    /// declaration (a name declared in two namespaces declines where it is used), so the directive changes no lookup. A namespace
    /// the source does not declare could bring in a name the walker treats as built in, so that declines.
    fn is_using_declared_namespace(&self, n: Node<'_>) -> bool {
        let words: Vec<&str> = self.src[n.byte_range()].split_whitespace().collect();
        let ["using", "namespace", path] = words.as_slice() else {
            return false;
        };
        self.namespace_declared(path.trim_end_matches(';'))
    }

    /// `namespace hm = a::b;` where `a::b` is a namespace this source declares: the alias names no new scope here, for a call
    /// through it reaches the function by its unique short name (a name declared in two namespaces declines, as for the full path).
    fn is_declared_namespace_alias(&self, n: Node<'_>) -> bool {
        let words: Vec<&str> = self.src[n.byte_range()].split_whitespace().collect();
        let ["namespace", _, "=", path] = words.as_slice() else {
            return false;
        };
        self.namespace_declared(path.trim_end_matches(';'))
    }

    /// Whether a `namespace` of this qualified name is defined in the source.
    fn namespace_declared(&self, path: &str) -> bool {
        let path = path.trim_start_matches("::");
        let mut stack: Vec<Node<'_>> = self.root.into_iter().collect();
        while let Some(d) = stack.pop() {
            if d.kind() == "namespace_definition"
                && let Some(name) = d.child_by_field_name("name")
            {
                let mut full = super::namespaces::path(d, self.src);
                full.push(text(name, self.src).trim());
                if full.join("::") == path {
                    return true;
                }
            }
            let mut c = d.walk();
            stack.extend(d.children(&mut c));
        }
        false
    }

    /// `using a::b::X;` naming something this source declares at exactly that path, which changes no lookup this walker does: a
    /// name it reaches is found under its one declaration, and a name declared twice declines. One that names something the
    /// source does not declare could redirect a built-in name, and a constant `X` with more than one declaration would be found
    /// by the plain lookup under the nearer one, so both decline.
    fn is_plain_using(&self, n: Node<'_>) -> bool {
        let written = &self.src[n.byte_range()];
        let Some(path) = written
            .strip_prefix("using")
            .and_then(|w| w.strip_suffix(';'))
            .map(|w| w.trim().trim_start_matches("::"))
        else {
            return false;
        };
        let Some((_, name)) = path.rsplit_once("::") else {
            return false;
        };
        let inner = format!("::{name}");
        let constants = self
            .consts
            .keys()
            .filter(|k| *k == name || k.ends_with(&inner))
            .count();
        constants <= 1 && (self.consts.contains_key(path) || self.defines_at(path, name))
    }

    /// Whether a function or struct called `name` is defined in the source at the qualified `path`.
    fn defines_at(&self, path: &str, name: &str) -> bool {
        let mut stack: Vec<Node<'_>> = self.root.into_iter().collect();
        while let Some(n) = stack.pop() {
            let id = match n.kind() {
                "function_definition" => n
                    .child_by_field_name("declarator")
                    .and_then(|d| d.child_by_field_name("declarator")),
                "struct_specifier" | "class_specifier" => n.child_by_field_name("name"),
                _ => None,
            };
            if id.is_some_and(|i| text(i, self.src) == name) {
                let mut full = super::namespaces::path(n, self.src);
                full.push(name);
                if full.join("::") == path {
                    return true;
                }
            }
            let mut c = n.walk();
            stack.extend(n.children(&mut c));
        }
        false
    }

    pub(super) fn flush(&mut self, out: &mut Vec<Stmt>) {
        out.append(&mut self.hoisted);
    }

    pub(super) fn expression_statement(&mut self, n: Node<'_>, out: &mut Vec<Stmt>) -> R<()> {
        let Some(e) = n.named_child(0) else {
            return Ok(());
        };
        match e.kind() {
            "assignment_expression" => self.assignment(e, out),
            "update_expression" => self.update(e, out),
            "call_expression" => self.call_statement(e, out),
            "comma_expression" | "parenthesized_expression" => self.effect(e, out),
            "gnu_asm_expression" => self.asm_statement(e, out),
            // `cg::thread_block_tile<32> w = cg::tiled_partition<32>(b);` parses as a comparison chain
            "binary_expression" => match self.tile_declaration(n) {
                Some(r) => r,
                None => self.not_yet(e, "a `binary_expression` expression statement"),
            },
            // `(void)x;` silences an unused-variable warning and does nothing: only a plain name or literal, never a call or an assignment
            "cast_expression" if self.is_void_discard(e) => Ok(()),
            other => self.not_yet(e, format!("a `{other}` expression statement")),
        }
    }

    /// `(void)name;` / `(void)3;`: a cast to `void` of something with no effect.
    fn is_void_discard(&self, e: Node<'_>) -> bool {
        let void = e
            .child_by_field_name("type")
            .is_some_and(|t| text(t, self.src).trim() == "void");
        void && e
            .child_by_field_name("value")
            .is_some_and(|v| matches!(v.kind(), "identifier" | "number_literal"))
    }

    pub(super) fn assignment(&mut self, n: Node<'_>, out: &mut Vec<Stmt>) -> R<()> {
        let (Some(lhs), Some(rhs), Some(op)) = (
            n.child_by_field_name("left"),
            n.child_by_field_name("right"),
            n.child_by_field_name("operator"),
        ) else {
            return self.not_yet(n, "an assignment of an unexpected shape");
        };
        let op = text(op, self.src).trim_end_matches('=').to_string();
        // `a = b = e`: the inner assignment first, then the outer one reads its target (the converted value, as in C). Only a
        // named inner target: reading it back repeats no index expression
        let inner = (rhs.kind() == "assignment_expression")
            .then(|| rhs.child_by_field_name("left"))
            .flatten()
            .filter(|l| l.kind() == "identifier");
        let rhs = match inner {
            Some(target) => {
                self.assignment(rhs, out)?;
                target
            }
            None => rhs,
        };
        // these resolve the target before the right side, so a target that writes something (`d[i++].x = i`) declines
        if matches!(lhs.kind(), "field_expression") && self.may_write(lhs) {
            return self.not_yet(
                lhs,
                "an assignment to a member of a target with a side effect",
            );
        }
        if self.layout_store(lhs, &op, rhs, out)? {
            return Ok(());
        }
        match lhs.kind() {
            "identifier" => self.assign_local(lhs, &op, rhs, out),
            "subscript_expression" | "pointer_expression" => {
                if self.assign_pointer_element(lhs, &op, rhs, out)? {
                    return Ok(());
                }
                if self.may_write(lhs) && self.vector_target(lhs)?.is_some() {
                    return self
                        .not_yet(lhs, "a vector stored through a target with a side effect");
                }
                if self.vector_store(lhs, &op, rhs, out)? {
                    return Ok(());
                }
                self.assign_element(lhs, &op, rhs, out)
            }
            "field_expression" => self.assign_member(lhs, &op, rhs, out),
            "call_expression" => self.assign_through_call(lhs, (&op, rhs), out),
            other => self.not_yet(lhs, format!("an assignment to a `{other}`")),
        }
    }

    /// A scalar kept in memory (its address is taken): a store, a read-modify-write for `+=`.
    fn assign_memory_scalar(
        &mut self,
        (alloc, elem): (u32, E),
        lhs: Node<'_>,
        op: &str,
        rhs: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        // a scalar kept in memory (its address is taken): a store, a read-modify-write for `+=`
        let (r, rt) = self.expr(rhs)?;
        let boolean = self.bools.allocs.contains(&alloc);
        let value = if op.is_empty() {
            self.convert_c(r, (rt, elem), boolean, rhs)?
        } else {
            let cur = self.vecalloc_lanes(alloc, (elem, 1))[0].clone();
            self.compound_as((cur, elem), op, (r, rt), boolean, lhs)?
        };
        self.flush(out);
        out.push(Stmt::Store {
            place: Place::AllocRaw {
                alloc,
                byte_offset: ScalarExpr::ConstInt(0, E::I64),
                elem,
            },
            value,
        });
        Ok(())
    }

    pub(super) fn assign_local(
        &mut self,
        lhs: Node<'_>,
        op: &str,
        rhs: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let name = text(lhs, self.src);
        if let Some(Sym::Vector(ls, elem, lanes)) = self.lookup(name) {
            return self.assign_vector(ls, (elem, lanes), op, rhs, out);
        }
        if let Some(Sym::Struct(dst)) = self.lookup(name) {
            return self.assign_struct(&dst, op, rhs, out);
        }
        if let Some(Sym::Pointer(p)) = self.lookup(name) {
            return self.move_pointer(lhs, &p, op, rhs, out);
        }
        if let Some(Sym::VecAlloc(alloc, elem, 1)) = self.lookup(name) {
            return self.assign_memory_scalar((alloc, elem), lhs, op, rhs, out);
        }
        if let Some(Sym::Element(place, elem)) = self.lookup(name) {
            return self.assign_place(((*place).clone(), elem), lhs, op, rhs, out);
        }
        let Some(Sym::Scalar(local, ty, fixed)) = self.lookup(name) else {
            return self.not_yet(
                lhs,
                format!("an assignment to `{name}`, which is not a scalar local"),
            );
        };
        match fixed {
            Fixed::Param => {
                return self.not_yet(lhs, format!("an assignment to the parameter `{name}`"));
            }
            Fixed::Counter => {
                return self.not_yet(lhs, format!("an assignment to the loop counter `{name}`"));
            }
            Fixed::No => {}
        }
        let (r, rt) = self.expr(rhs)?;
        let value = self.compound(ScalarExpr::Local(local), ty, op, (r, rt), lhs)?;
        self.flush(out);
        out.push(Stmt::Assign { local, value });
        Ok(())
    }

    pub(super) fn assign_element(
        &mut self,
        lhs: Node<'_>,
        op: &str,
        rhs: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        // C++17 evaluates the right side first. That only shows when a side writes something, and then its value is taken now
        if self.may_write(lhs) || self.may_write(rhs) {
            let (r, rt) = self.expr(rhs)?;
            let value = self.new_local(rt);
            self.hoisted.push(Stmt::Let {
                local: value,
                init: r,
            });
            let target = self.element_place(lhs)?;
            return self.store_value(target, lhs, op, (ScalarExpr::Local(value), rt), out);
        }
        let target = self.element_place(lhs)?;
        self.assign_place(target, lhs, op, rhs, out)
    }

    /// A store to a place already resolved, a read-modify-write for `+=`.
    pub(super) fn assign_place(
        &mut self,
        (place, elem): (Place, E),
        lhs: Node<'_>,
        op: &str,
        rhs: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let value = self.expr(rhs)?;
        self.store_value((place, elem), lhs, op, value, out)
    }

    /// [`Self::assign_place`] with the right side already evaluated.
    pub(super) fn store_value(
        &mut self,
        target: Slot,
        lhs: Node<'_>,
        op: &str,
        value: Typed,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let ((place, elem), (r, rt)) = (target, value);
        let boolean = self.is_bool_place(&place);
        let value = if op.is_empty() {
            self.convert_c(r, (rt, elem), boolean, lhs)?
        } else {
            let local = self.new_local(elem);
            self.hoisted.push(Stmt::Load {
                local,
                place: place.clone(),
            });
            self.compound_as((ScalarExpr::Local(local), elem), op, (r, rt), boolean, lhs)?
        };
        self.flush(out);
        out.push(Stmt::Store { place, value });
        Ok(())
    }

    /// `old op= rhs` as the value stored back, converted to the target's type; plain `=` converts `rhs` alone.
    pub(super) fn compound(
        &self,
        old: ScalarExpr,
        ty: E,
        op: &str,
        rhs: (ScalarExpr, E),
        at: Node<'_>,
    ) -> R<ScalarExpr> {
        let boolean = matches!(&old, ScalarExpr::Local(l) if self.bools.locals.contains(l));
        self.compound_as((old, ty), op, rhs, boolean, at)
    }

    /// [`Self::compound`] where the caller says whether the target is a `bool`.
    pub(super) fn compound_as(
        &self,
        target: Typed,
        op: &str,
        rhs: Typed,
        boolean: bool,
        at: Node<'_>,
    ) -> R<ScalarExpr> {
        let (old, ty) = target;
        if op.is_empty() {
            return self.convert_c(rhs.0, (rhs.1, ty), boolean, at);
        }
        let (v, vt) = self.binary(op, (old, ty), rhs, at)?;
        self.convert_c(v, (vt, ty), boolean, at)
    }

    pub(super) fn update(&mut self, n: Node<'_>, out: &mut Vec<Stmt>) -> R<()> {
        let (Some(arg), Some(op)) = (
            n.child_by_field_name("argument"),
            n.child_by_field_name("operator"),
        ) else {
            return self.not_yet(n, "an increment of an unexpected shape");
        };
        if self.step_element(n, out)?.is_some() {
            return Ok(());
        }
        // `p++` on a pointer local moves it by one element
        if let Some(Sym::Pointer(p)) = self.lookup(text(arg, self.src)) {
            let sign = if text(op, self.src) == "++" { "+" } else { "-" };
            let one = (ScalarExpr::ConstInt(1, E::I32), E::I32);
            return self.move_pointer_by(arg, &p, sign, one, out);
        }
        let one = Self::lit_one_for(self.lookup(text(arg, self.src)));
        let Some(one) = one else {
            return self.not_yet(
                arg,
                "an increment of something that is not an integer local",
            );
        };
        if matches!(self.lookup(text(arg, self.src)), Some(Sym::Scalar(l, ..)) if self.bools.locals.contains(&l))
        {
            return self.not_yet(arg, "an increment of a `bool`");
        }
        let sign = if text(op, self.src) == "++" { "+" } else { "-" };
        self.assign_local_value(arg, sign, one, out)
    }

    pub(super) fn lit_one_for(sym: Option<Sym>) -> Option<(ScalarExpr, E)> {
        match sym {
            Some(Sym::Scalar(_, t, _) | Sym::VecAlloc(_, t, 1) | Sym::Element(_, t))
                if int_range(t).is_some() || matches!(t, E::F32 | E::F64) =>
            {
                // C adds `int` 1: to a narrower operand (the IR has no narrow integer leaf) and to a floating one, which the
                // usual conversions then turn into its type
                let one = if byte_size(t).is_some_and(|s| s < 4) || int_range(t).is_none() {
                    E::I32
                } else {
                    t
                };
                Some((ScalarExpr::ConstInt(1, one), one))
            }
            _ => None,
        }
    }

    pub(super) fn assign_local_value(
        &mut self,
        lhs: Node<'_>,
        op: &str,
        v: (ScalarExpr, E),
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let name = text(lhs, self.src);
        if let Some(Sym::VecAlloc(alloc, elem, 1)) = self.lookup(name) {
            let cur = self.vecalloc_lanes(alloc, (elem, 1))[0].clone();
            let value = self.compound(cur, elem, op, v, lhs)?;
            self.flush(out);
            out.push(Stmt::Store {
                place: Place::AllocRaw {
                    alloc,
                    byte_offset: ScalarExpr::ConstInt(0, E::I64),
                    elem,
                },
                value,
            });
            return Ok(());
        }
        if let Some(Sym::Element(place, elem)) = self.lookup(name) {
            let place = (*place).clone();
            let cur = self.new_local(elem);
            self.hoisted.push(Stmt::Load {
                local: cur,
                place: place.clone(),
            });
            let value = self.compound(ScalarExpr::Local(cur), elem, op, v, lhs)?;
            self.flush(out);
            out.push(Stmt::Store { place, value });
            return Ok(());
        }
        let Some(Sym::Scalar(local, ty, fixed)) = self.lookup(name) else {
            return self.not_yet(lhs, format!("an update of `{name}`"));
        };
        if fixed != Fixed::No {
            return self.not_yet(
                lhs,
                format!("an update of the parameter or loop counter `{name}`"),
            );
        }
        let value = self.compound(ScalarExpr::Local(local), ty, op, v, lhs)?;
        out.push(Stmt::Assign { local, value });
        Ok(())
    }

    pub(super) fn condition(&mut self, n: Node<'_>) -> R<ScalarExpr> {
        let inner = if n.kind() == "condition_clause" {
            n.child_by_field_name("value")
        } else {
            Some(n)
        };
        let Some(inner) = inner else {
            return self.not_yet(n, "a condition with a declaration");
        };
        Ok(self.truth_expr(inner)?.0)
    }

    pub(super) fn if_statement(&mut self, n: Node<'_>, out: &mut Vec<Stmt>) -> R<()> {
        let (Some(c), Some(then)) = (
            n.child_by_field_name("condition"),
            n.child_by_field_name("consequence"),
        ) else {
            return self.not_yet(n, "an `if` of an unexpected shape");
        };
        if let Some(taken) = self.constexpr_choice(n, c)? {
            let arm = if taken {
                Some(then)
            } else {
                n.child_by_field_name("alternative")
                    .and_then(|a| a.named_child(0))
            };
            if let Some(arm) = arm {
                out.extend(self.block_of(arm)?.0);
            }
            return Ok(());
        }
        let cond = self.condition(c)?;
        self.flush(out);
        let then = self.block_of(then)?;
        let els = match n.child_by_field_name("alternative") {
            Some(a) => match a.named_child(0) {
                Some(s) => self.block_of(s)?,
                None => Block::default(),
            },
            None => Block::default(),
        };
        out.push(Stmt::If { cond, then, els });
        Ok(())
    }

    /// Which arm of an `if constexpr` the source's own constants choose. `None` for a plain `if`, for a condition that is
    /// not such a constant, and when the context supplies values of its own: both arms are then lifted.
    fn constexpr_choice(&mut self, n: Node<'_>, condition: Node<'_>) -> R<Option<bool>> {
        let mut cursor = n.walk();
        let constexpr = n
            .children(&mut cursor)
            .any(|k| text(k, self.src) == "constexpr");
        if !constexpr || !self.source_constants_only {
            return Ok(None);
        }
        self.constant_truth(condition)
    }

    /// The truth of a constant condition. `!`, `&&` and `||` are read from the syntax, since their lifted forms select between
    /// constants of the compute type, which need not be an integer.
    fn constant_truth(&mut self, n: Node<'_>) -> R<Option<bool>> {
        let wrapper = matches!(n.kind(), "condition_clause" | "parenthesized_expression");
        if wrapper
            && n.named_child_count() == 1
            && let Some(inner) = n.named_child(0)
        {
            return self.constant_truth(inner);
        }
        let op = n.child_by_field_name("operator").map(|o| text(o, self.src));
        let left = n.child_by_field_name("left");
        let right = n.child_by_field_name("right");
        match (n.kind(), op, left, right) {
            ("unary_expression", Some("!"), ..) => match n.child_by_field_name("argument") {
                Some(a) => Ok(self.constant_truth(a)?.map(|t| !t)),
                None => Ok(None),
            },
            ("binary_expression", Some(op @ ("&&" | "||")), Some(l), Some(r)) => {
                // `false && r` and `true || r` are decided without `r`
                match self.constant_truth(l)? {
                    Some(t) if t == (op == "||") => Ok(Some(t)),
                    Some(_) => self.constant_truth(r),
                    None => Ok(None),
                }
            }
            _ => self.folded_truth(n),
        }
    }

    fn folded_truth(&mut self, n: Node<'_>) -> R<Option<bool>> {
        let mark = self.hoisted.len();
        let lifted = self.condition(n);
        // what an inlined `constexpr` call put before the condition: run on constants, never emitted
        let pre = self.hoisted.split_off(mark);
        let lifted = lifted?;
        let mut env = HashMap::new();
        if !self.run_constant(&pre, &mut env) {
            return Ok(None);
        }
        let known = fold_with(&lifted, &|x| match x {
            ScalarExpr::Local(l) => env.get(l).copied().or_else(|| self.known_local(*l)),
            _ => None,
        });
        Ok(known.map(|v| v != 0))
    }

    /// The value of `e` once `pre`, the statements an inlined `constexpr` call put before it, have run on constants. `None`
    /// when they are not all constants, or `e` is not one.
    pub(super) fn fold_after(&self, pre: &[Stmt], e: &ScalarExpr) -> Option<i128> {
        let mut env = HashMap::new();
        if !self.run_constant(pre, &mut env) {
            return None;
        }
        fold_with(e, &|x| match x {
            ScalarExpr::Local(l) => env.get(l).copied().or_else(|| self.known_local(*l)),
            _ => None,
        })
    }

    /// Runs straight-line statements whose values are all constants, recording each local they set. `false` when a statement
    /// is not one (a store, a loop, a branch on an unknown value): the condition is then not a constant.
    fn run_constant(&self, stmts: &[Stmt], env: &mut HashMap<u32, (i128, Option<E>)>) -> bool {
        for s in stmts {
            match s {
                Stmt::Let { local, init: value } | Stmt::Assign { local, value } => {
                    let v = fold_with(value, &|x| match x {
                        ScalarExpr::Local(l) => {
                            env.get(l).copied().or_else(|| self.known_local(*l))
                        }
                        _ => None,
                    });
                    match v {
                        Some(v) => {
                            let ty = self.locals.get(*local as usize).map(|d| d.elem);
                            env.insert(*local, (v, ty));
                        }
                        None => {
                            env.remove(local);
                        }
                    }
                }
                Stmt::If { cond, then, els } => {
                    let c = fold_with(cond, &|x| match x {
                        ScalarExpr::Local(l) => {
                            env.get(l).copied().or_else(|| self.known_local(*l))
                        }
                        _ => None,
                    });
                    let Some(c) = c else { return false };
                    if !self.run_constant(if c != 0 { &then.0 } else { &els.0 }, env) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        true
    }
    // ---- expressions ----
}
