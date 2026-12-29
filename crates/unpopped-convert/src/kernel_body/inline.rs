// SPDX-License-Identifier: MIT OR Apache-2.0
//! Inlining of the source's own functions (ROADMAP U19 slice 4c-2, `docs/options-u19-slice5-decode-census.md`): a call to a
//! function defined in the same source is replaced by its body, in the caller's statement list. Scalar parameters are bound
//! by value (a fresh local holding the converted argument) or, for `T&`, to the caller's own local, so an assignment through
//! the reference reaches the caller. A callee may `return` once, as its last statement. Pointer and struct parameters,
//! recursion and a `return` anywhere else decline (4c-4 for pointers).

use super::returns::{RetTy, Returned};
use super::structs::StructInst;
use super::tree::{VOLATILE, find_volatile};
use super::{Fixed, R, Sym, Walker, text};
use std::collections::HashMap;
use std::rc::Rc;
use tree_sitter::Node;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Place, Stmt};
use unpopped_vocab::ElementKind as E;

/// The deepest chain of inlined calls (a guard, not a limit anyone should meet).
pub(super) const MAX_DEPTH: usize = 16;

/// How a parameter takes its argument.
enum Bind {
    /// A copy: a fresh local initialised from the converted argument.
    Value(E),
    /// `T&`: the caller's own local.
    Reference(E),
}

/// Whether the call statement `call` is the last statement of the kernel's own body (not inside a loop, an `if` or a block), so a
/// `return` in the callee ends the kernel too.
fn is_kernel_tail_call(call: Node<'_>) -> bool {
    let Some(stmt) = call.parent().filter(|p| p.kind() == "expression_statement") else {
        return false;
    };
    let Some(block) = stmt.parent().filter(|b| b.kind() == "compound_statement") else {
        return false;
    };
    block
        .parent()
        .is_some_and(|f| f.kind() == "function_definition")
        && u32::try_from(block.named_child_count().saturating_sub(1))
            .ok()
            .and_then(|last| block.named_child(last))
            == Some(stmt)
}

/// How an inlined callee runs: its name (for the recursion stack), whether it is a lambda (which sees the caller's scopes), and
/// whether a tail call to it exits the kernel.
#[derive(Clone, Copy)]
struct InlineMode<'a> {
    name: &'a str,
    lambda: bool,
    exits: bool,
}

impl<'s, 't> Walker<'s, 't> {
    /// Whether `name` is a function defined in this source (so a call to it is inlined).
    pub(super) fn defines(&self, name: &str) -> bool {
        self.functions.contains_key(name)
    }

    /// Inline the call `call` of `name`. The callee's statements are appended to `out`; the value of its `return`, if any, is
    /// the result.
    pub(super) fn inline_call(
        &mut self,
        call: Node<'_>,
        name: &str,
        out: &mut Vec<Stmt>,
    ) -> R<Option<(ScalarExpr, E)>> {
        let func = match self.functions.get(name) {
            Some(&func) => self.pick_overload(call, name, func)?,
            None => match self.explicit_template_target(call, name) {
                Some(func) => self.pick_explicit(call, name, func)?,
                None => {
                    return self.not_yet(
                        call,
                        self.unexpanded_or(name, format!("a call to `{name}`")),
                    );
                }
            },
        };
        self.inline_function(call, func, name, None, out)
            .map(scalar_result)
    }

    /// The template among the overloads of `f<args>` the arguments pick: the sets are kept under the plain name, and only
    /// templates take a written argument list.
    fn pick_explicit(&mut self, call: Node<'_>, name: &str, first: Node<'t>) -> R<Node<'t>> {
        let base = name.split('<').next().unwrap_or(name).trim();
        let short = base.rsplit("::").next().unwrap_or(base);
        // held aside while the overload is picked, which evaluates the arguments
        let explicit = std::mem::take(&mut self.explicit_args);
        let args = self.call_args(call);
        let func = self.pick_method(call, short, first, (&args, true))?;
        self.explicit_args = explicit;
        Ok(func)
    }

    /// Inline the method `mname` of `this` (a missing method declines by name).
    pub(super) fn inline_method(
        &mut self,
        call: Node<'_>,
        this: &Rc<StructInst>,
        mname: &str,
        out: &mut Vec<Stmt>,
    ) -> R<Option<(ScalarExpr, E)>> {
        let func = self
            .methods
            .get(&this.sname)
            .and_then(|m| m.get(mname))
            .copied();
        let Some(func) = func else {
            return self.not_yet(
                call,
                format!(
                    "the member `{mname}` of struct `{}`, which has no such method",
                    this.sname
                ),
            );
        };
        let name = format!("{}::{mname}", this.sname);
        // held aside while the overload is picked, which evaluates the arguments
        let explicit = std::mem::take(&mut self.explicit_args);
        let args = self.call_args(call);
        let func = self.pick_method(call, &name, func, (&args, !explicit.is_empty()))?;
        self.explicit_args = explicit;
        self.inline_function(call, func, &name, Some(this), out)
            .map(scalar_result)
    }

    /// The callee's parameters bound to the call's arguments (plus the instance's own fields inside a method).
    pub(super) fn bind_call_params(
        &mut self,
        call: Node<'_>,
        func: Node<'t>,
        name: &str,
        this: Option<&Rc<StructInst>>,
        out: &mut Vec<Stmt>,
    ) -> R<HashMap<String, Sym>> {
        let args = self.call_args(call);
        self.bind_params((call, args), func, name, this, out)
    }

    /// As [`Self::bind_call_params`] with the arguments already in hand (`v[i]` has them in its brackets); `call` is where a
    /// decline points.
    pub(super) fn bind_params(
        &mut self,
        (call, args): (Node<'_>, Vec<Node<'_>>),
        func: Node<'t>,
        name: &str,
        this: Option<&Rc<StructInst>>,
        out: &mut Vec<Stmt>,
    ) -> R<HashMap<String, Sym>> {
        let plist = callee_params(func);
        // a comment among the parameters (`float /*unused*/`) is not one
        let params: Vec<_> = plist
            .map(|pl| {
                let mut cursor = pl.walk();
                pl.named_children(&mut cursor)
                    .filter(|p| p.kind() != "comment")
                    .collect()
            })
            .unwrap_or_default();
        if params.len() != args.len() {
            return self.not_yet(
                call,
                format!(
                    "`{name}` with {} argument(s), it takes {}",
                    args.len(),
                    params.len()
                ),
            );
        }
        let mut bound = self.bind_template_consts(out);
        if let Some(inst) = this {
            Self::bind_instance(&mut bound, inst);
        }
        for (p, a) in params.into_iter().zip(args) {
            // an unnamed parameter (`float /*p1*/`) is passed and never read: the argument is still evaluated, as C does
            if p.child_by_field_name("declarator").is_none() && self.struct_type_of(p).is_none() {
                self.expr(a)?;
                continue;
            }
            let (pname, sym) = self.bind_argument(p, a, out)?;
            bound.insert(pname, sym);
        }
        Ok(bound)
    }

    /// A non-type template parameter the call wrote (`f<256>(..)`) is a constant of the body.
    fn bind_template_consts(&mut self, out: &mut Vec<Stmt>) -> HashMap<String, Sym> {
        let mut bound = HashMap::new();
        for (cname, v, ty) in std::mem::take(&mut self.pending_consts) {
            let local = self.new_local(ty);
            out.push(Stmt::Let {
                local,
                init: ScalarExpr::ConstInt(i128::from(v), ty),
            });
            self.known.insert(local, i128::from(v));
            bound.insert(cname, Sym::Scalar(local, ty, Fixed::No));
        }
        bound
    }

    /// Inside a method the instance's own fields are in scope by name, and a sibling method call finds the instance itself.
    fn bind_instance(bound: &mut HashMap<String, Sym>, inst: &Rc<StructInst>) {
        for (n, s) in &inst.fields {
            bound.insert(n.clone(), s.clone());
        }
        bound.insert(
            super::methods::THIS.to_string(),
            Sym::Struct(Rc::clone(inst)),
        );
    }

    /// A callee this walker can inline: a body, a parameter list (a lambda `[&] { ... }` has none), a lambda's environment in
    /// reach, and nothing `volatile`.
    fn check_inlinable(&mut self, call: Node<'_>, func: Node<'t>, name: &str) -> R<()> {
        let lambda = func.kind() == "lambda_expression";
        let plist = callee_params(func);
        if func.child_by_field_name("body").is_none() {
            return self.not_yet(call, format!("`{name}` without a parameter list or body"));
        }
        // `[&] { ... }` has no parameter list; a function always does
        if plist.is_none() && !lambda {
            return self.not_yet(call, format!("`{name}` without a parameter list or body"));
        }
        if lambda {
            self.check_lambda_env(call, name)?;
        }
        if find_volatile(func, self.src, |_| false).is_some() {
            return self.not_yet(call, VOLATILE.to_string());
        }
        Ok(())
    }

    /// Runs the callee's body with its parameters in scope: a lambda sees the caller's scopes, a function only its own.
    fn run_inlined(
        &mut self,
        body: Node<'t>,
        ret_ty: Option<RetTy>,
        mode: InlineMode<'_>,
        bound: HashMap<String, Sym>,
        out: &mut Vec<Stmt>,
    ) -> R<Option<Returned>> {
        let InlineMode {
            name,
            lambda,
            exits,
        } = mode;
        self.inline_stack.push(name.to_string());
        // a lambda sees the caller's scopes (it captures by reference): its parameters go on top, and the scopes come back as the
        // body left them, so a captured pointer it advanced stays advanced
        let saved = if lambda {
            self.scopes.push(bound);
            Vec::new()
        } else {
            std::mem::replace(&mut self.scopes, vec![bound])
        };
        let saved_exit = std::mem::replace(&mut self.callee_exits_kernel, exits);
        // an alias the callee declares is in scope in the callee only
        let alias_mark = self.alias_log.len();
        let r = self.callee_body(body, ret_ty, out);
        self.undo_aliases(alias_mark);
        self.callee_exits_kernel = saved_exit;
        if lambda {
            self.scopes.pop();
        } else {
            self.scopes = saved;
        }
        self.inline_stack.pop();
        r
    }

    pub(super) fn inline_function(
        &mut self,
        call: Node<'_>,
        func: Node<'t>,
        name: &str,
        this: Option<&Rc<StructInst>>,
        out: &mut Vec<Stmt>,
    ) -> R<Option<Returned>> {
        if self.inline_stack.len() >= MAX_DEPTH || self.inline_stack.iter().any(|n| n == name) {
            return self.not_yet(call, format!("a recursive call to `{name}`"));
        }
        // a function template called without `<...>`: C++ calls a specialisation for the deduced types, or the template with
        // its type parameters deduced, which are bound as aliases for this call only
        let deduced = self.deduce_template(call, func, name)?;
        let func = deduced.specialisation.unwrap_or(func);
        // the Baracuda half-precision atomic add helper, word for word: the one atomic it stands for (`half_atomic.rs`)
        if this.is_none() && self.is_half_atomic_add(func) {
            self.atomic(call, "atomicAdd", false)?;
            out.append(&mut self.hoisted);
            return Ok(None);
        }
        // the same helpers for max, min and multiply: the loop each stands for (`half_atomic_cas.rs`)
        if this.is_none()
            && let Some(op) = self.half_cas_op(func)
        {
            self.half_cas_call(call, op, out)?;
            return Ok(None);
        }
        self.check_inlinable(call, func, name)?;
        if this.is_some() {
            self.check_member_template(call, func, name, &deduced)?;
        }
        let bindings = deduced.bindings;
        self.pending_consts = deduced.constants;
        let saved_aliases = (!bindings.is_empty()).then(|| self.type_aliases.clone());
        self.type_aliases.extend(bindings.iter().cloned());
        // a parameter bound to a struct is also a way to call its static members (`TileT::rows()`)
        let saved_functions = self.bind_struct_members(&bindings);
        let r = self.inline_body(call, func, name, this, out);
        if let Some(saved) = saved_functions {
            self.functions = saved;
        }
        if let Some(saved) = saved_aliases {
            self.type_aliases = saved;
        }
        r
    }

    /// The return type, the bound parameters and the body of one call.
    fn inline_body(
        &mut self,
        call: Node<'_>,
        func: Node<'t>,
        name: &str,
        this: Option<&Rc<StructInst>>,
        out: &mut Vec<Stmt>,
    ) -> R<Option<Returned>> {
        let ret_ty = self.return_type(func)?;
        let bound = self.bind_call_params(call, func, name, this, out)?;
        self.inline_bound(call, func, name, (ret_ty, bound), out)
    }

    /// The body of `func` run with its parameters already `bound`.
    pub(super) fn inline_bound(
        &mut self,
        call: Node<'_>,
        func: Node<'t>,
        name: &str,
        (ret_ty, bound): (Option<RetTy>, HashMap<String, Sym>),
        out: &mut Vec<Stmt>,
    ) -> R<Option<Returned>> {
        let Some(body) = func.child_by_field_name("body") else {
            return self.not_yet(call, format!("`{name}` without a body"));
        };
        let lambda = func.kind() == "lambda_expression";
        let exits = ret_ty.is_none() && self.inline_stack.is_empty() && is_kernel_tail_call(call);
        let mode = InlineMode {
            name,
            lambda,
            exits,
        };
        let returns_bool = self.returns_bool(func);
        let outer = std::mem::replace(&mut self.bools.returning, returns_bool);
        let r = self.run_inlined(body, ret_ty, mode, bound, out);
        self.bools.returning = outer;
        r
    }

    /// Whether the function or lambda is declared to return `bool`.
    fn returns_bool(&self, func: Node<'_>) -> bool {
        let ty = if func.kind() == "lambda_expression" || trailing_type(func).is_some() {
            trailing_type(func)
        } else {
            func.child_by_field_name("type")
        };
        ty.is_some_and(|t| self.is_bool_name(text(t, self.src)))
    }

    /// The vector shape `func` returns by value, when its declared type is a vector.
    pub(super) fn returned_vector(&self, func: Node<'_>) -> Option<(E, u8)> {
        func.child_by_field_name("declarator")
            .filter(|d| d.kind() == "function_declarator" && trailing_type(func).is_none())?;
        let written = text(func.child_by_field_name("type")?, self.src)
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        super::vector_type(&self.resolve_alias_text(&written))
    }

    /// `void` is `None`; otherwise the element or vector type. A trailing `-> T` is the type; `-> T*` and `-> T&` decline.
    pub(super) fn return_type(&self, func: Node<'_>) -> R<Option<RetTy>> {
        if let Some(sname) = self.returned_struct(func) {
            return Ok(Some(RetTy::Struct(sname)));
        }
        if let Some((elem, lanes)) = self.returned_vector(func) {
            return Ok(Some(RetTy::Vector(elem, lanes)));
        }
        let scalar = self.scalar_return_type(func)?;
        Ok(scalar.map(RetTy::Scalar))
    }

    /// The struct a function is declared to return (by value), through a type alias or a deduced template parameter.
    fn returned_struct(&self, func: Node<'_>) -> Option<String> {
        if func.kind() == "lambda_expression" {
            return None;
        }
        let t = func.child_by_field_name("type")?;
        let name = self.resolve_alias_text(text(t, self.src));
        self.is_struct(&name).then_some(name)
    }

    fn scalar_return_type(&self, func: Node<'_>) -> R<Option<E>> {
        if let Some(t) = trailing_type(func) {
            if t.parent()
                .is_some_and(|d| d.child_by_field_name("declarator").is_some())
            {
                return self.not_yet(func, "a trailing return type that is not a plain type");
            }
            return match text(t, self.src) {
                "void" => Ok(None),
                _ => self.type_of(Some(t), func).map(Some),
            };
        }
        if func.kind() == "lambda_expression" {
            let at = (func.start_byte(), func.end_byte());
            return Ok(self.lambda_returns.get(&at).copied());
        }
        let conv = func
            .child_by_field_name("declarator")
            .filter(|d| d.kind() == "operator_cast");
        if let Some(c) = conv {
            return self.type_of(c.child_by_field_name("type"), c).map(Some);
        }
        let ty = func.child_by_field_name("type");
        if ty.is_some_and(|t| text(t, self.src) == "void") {
            return Ok(None);
        }
        if ty.is_some_and(|t| text(t, self.src) == "auto") {
            return self.auto_return(func).map(Some);
        }
        self.type_of(ty, func).map(Some)
    }

    /// A by-value or reference parameter of scalar type `ty`.
    fn bind_scalar_argument(
        &mut self,
        p: Node<'_>,
        d: Node<'_>,
        ty: E,
        arg: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<(String, Sym)> {
        let (kind, id) = match d.kind() {
            "identifier" => (Bind::Value(ty), d),
            "reference_declarator" => {
                let id = d.named_child(0).filter(|i| i.kind() == "identifier");
                let Some(id) = id else {
                    return self.not_yet(d, "a reference parameter of an unexpected shape");
                };
                if super::has_const(p, self.src) {
                    // a plain local or a memory element of `T` is bound as itself; any other argument binds a temporary
                    let same = match self.local_of_type(arg, ty) {
                        Some(same) => Some(same),
                        None => self.element_of_type(arg, ty, out)?,
                    };
                    if let Some(same) = same {
                        return Ok((text(id, self.src).to_string(), same));
                    }
                    (Bind::Value(ty), id)
                } else {
                    (Bind::Reference(ty), id)
                }
            }
            other => {
                return self.not_yet(
                    d,
                    format!("a `{other}` parameter of an inlined function (pointer parameters are a later slice)"),
                );
            }
        };
        let pname = text(id, self.src).to_string();
        match kind {
            Bind::Value(t) => self.bind_value(pname, (t, self.declared_bool(p)), arg, out),
            Bind::Reference(t) => self.bind_reference(pname, t, arg, out),
        }
    }

    /// One parameter bound to one argument, in the caller's scope; the initialising `Let` goes to `out`.
    pub(super) fn bind_argument(
        &mut self,
        p: Node<'_>,
        arg: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<(String, Sym)> {
        if let Some(sname) = self
            .struct_type_of(p)
            .or_else(|| self.instance_struct(p, arg))
        {
            return self.bind_struct_argument(p, arg, &sname, out);
        }
        let Some(d) = p.child_by_field_name("declarator") else {
            return self.not_yet(p, "an unnamed parameter");
        };
        // `void*` takes any pointer argument unchanged (the helper casts it to what it reads; census slice 3)
        let void_ptr = d.kind() == "pointer_declarator"
            && p.child_by_field_name("type")
                .is_some_and(|t| text(t, self.src).trim() == "void");
        if void_ptr {
            return self.bind_pointer_argument(d, None, arg, out);
        }
        if let Some(shape) = self.vector_parameter(p) {
            return if d.kind() == "pointer_declarator" {
                self.bind_pointer_argument(d, Some(shape), arg, out)
            } else {
                self.bind_vector_argument(p, d, shape, arg, out)
            };
        }
        let ty = self.type_of(p.child_by_field_name("type"), p)?;
        if d.kind() == "pointer_declarator" {
            return self.bind_pointer_argument(d, Some((ty, 1)), arg, out);
        }
        self.bind_scalar_argument(p, d, ty, arg, out)
    }

    /// What a name, a struct member or a vector lane refers to.
    pub(super) fn named_symbol(&mut self, n: Node<'_>) -> Option<Sym> {
        match n.kind() {
            "identifier" => self.lookup(text(n, self.src)),
            "field_expression" => match self.vector_lane(n) {
                Some((Sym::Vector(lanes, at, _), i)) => Some(Sym::Scalar(lanes[i], at, Fixed::No)),
                _ => self.resolve_member(n).ok().flatten(),
            },
            _ => None,
        }
    }

    /// The argument's own symbol when it names a scalar local (or struct member, or bound element) of type `t`.
    pub(super) fn local_of_type(&mut self, arg: Node<'_>, t: E) -> Option<Sym> {
        self.named_symbol(arg)
            .filter(|s| matches!(s, Sym::Scalar(_, at, _) | Sym::Element(_, at) if *at == t))
    }

    /// The vector and the lane index of `v.x`, `v.y`, `v.z` or `v.w`, where `v` names a vector local.
    fn vector_lane(&self, n: Node<'_>) -> Option<(Sym, usize)> {
        if n.kind() != "field_expression" {
            return None;
        }
        let base = n
            .child_by_field_name("argument")
            .filter(|b| b.kind() == "identifier")?;
        let field = text(n.child_by_field_name("field")?, self.src);
        let i = ["x", "y", "z", "w"].iter().position(|l| *l == field)?;
        let sym = self.lookup(text(base, self.src))?;
        match &sym {
            Sym::Vector(_, _, count) | Sym::VecAlloc(_, _, count) if i < usize::from(*count) => {
                Some((sym, i))
            }
            _ => None,
        }
    }

    /// An argument that names a cell of an allocation: `Some(None)` when the cell is of another type than `t`.
    fn cell_of_type(&mut self, inner: Node<'_>, t: E) -> Option<Option<Sym>> {
        let found = |alloc, at, byte: i128| {
            let place = Place::AllocRaw {
                alloc,
                byte_offset: ScalarExpr::ConstInt(byte, E::I64),
                elem: at,
            };
            (at == t).then(|| Sym::Element(Rc::new(place), t))
        };
        // a scalar local whose address is taken lives in memory: the reference is that cell
        if inner.kind() == "identifier"
            && let Some(Sym::VecAlloc(alloc, at, 1)) = self.lookup(text(inner, self.src))
        {
            return Some(found(alloc, at, 0));
        }
        if let Some((Sym::VecAlloc(alloc, at, _), i)) = self.vector_lane(inner)
            && let Some(size) = super::pointer::byte_size(at)
        {
            return Some(found(alloc, at, i as i128 * i128::from(size)));
        }
        None
    }

    /// The symbol for an argument that is a memory element (`a[i]`, `*p`) of type `t`: its place, the index evaluated now.
    pub(super) fn element_of_type(
        &mut self,
        arg: Node<'_>,
        t: E,
        out: &mut Vec<Stmt>,
    ) -> R<Option<Sym>> {
        let mut inner = arg;
        while inner.kind() == "parenthesized_expression" {
            let Some(i) = inner.named_child(0) else {
                return Ok(None);
            };
            inner = i;
        }
        if let Some(cell) = self.cell_of_type(inner, t) {
            return Ok(cell);
        }
        if !self.is_memory_element(inner) {
            return Ok(None);
        }
        // the probe is undone when the element is of another type: C++ binds a temporary, which evaluates the argument once
        let (hoisted, locals) = (self.hoisted.len(), self.locals.len());
        let (mut place, elem) = self.element_place(inner)?;
        if elem != t {
            self.hoisted.truncate(hoisted);
            self.locals.truncate(locals);
            return Ok(None);
        }
        out.append(&mut self.hoisted);
        match &mut place {
            Place::Logical { coords, .. } => {
                for c in coords {
                    self.pin_index(c, arg, out)?;
                }
            }
            Place::Alloc { index, .. } => self.pin_index(index, arg, out)?,
            Place::Raw { byte_offset, .. } | Place::AllocRaw { byte_offset, .. } => {
                self.pin_index(byte_offset, arg, out)?;
            }
            _ => return Ok(None),
        }
        Ok(Some(Sym::Element(Rc::new(place), t)))
    }

    /// The symbol for an argument that is a vector in memory of the parameter's type, its address evaluated now.
    fn vector_element(
        &mut self,
        arg: Node<'_>,
        (elem, lanes): (E, u8),
        out: &mut Vec<Stmt>,
    ) -> R<Option<Sym>> {
        let Some((p, index)) = self.vector_target(arg)? else {
            return Ok(None);
        };
        if (p.pointee, p.lanes) != (elem, lanes) {
            return Ok(None);
        }
        let mut places = self.lane_places(&p, index, arg)?;
        out.append(&mut self.hoisted);
        for place in &mut places {
            if let Place::Raw { byte_offset, .. } | Place::AllocRaw { byte_offset, .. } = place {
                self.pin_index(byte_offset, arg, out)?;
            }
        }
        Ok(Some(Sym::VecElement(places.into(), elem, lanes)))
    }

    /// `*p`, or a subscript of a buffer, an array or a pointer (not of a read-only parameter array or a vector).
    fn is_memory_element(&mut self, n: Node<'_>) -> bool {
        if n.kind() == "pointer_expression" {
            return n
                .child_by_field_name("operator")
                .is_some_and(|o| text(o, self.src) == "*");
        }
        if n.kind() != "subscript_expression" {
            return false;
        }
        let mut base = n;
        while base.kind() == "subscript_expression" {
            let Some(a) = base.child_by_field_name("argument") else {
                return false;
            };
            base = a;
        }
        let sym = match base.kind() {
            "identifier" => self.lookup(text(base, self.src)),
            "field_expression" => self.resolve_member(base).ok().flatten(),
            _ => return true,
        };
        matches!(
            sym,
            Some(Sym::Buffer(..) | Sym::Alloc(..) | Sym::Pointer(..))
        )
    }

    /// An index in a fresh immutable local, so the bound element cannot move when a variable its expression named changes.
    fn pin_index(&mut self, e: &mut ScalarExpr, at: Node<'_>, out: &mut Vec<Stmt>) -> R<()> {
        if matches!(e, ScalarExpr::ConstInt(..)) {
            return Ok(());
        }
        let ty = self.ty_of(e, at)?;
        let local = self.new_local(ty);
        let init = std::mem::replace(e, ScalarExpr::Local(local));
        out.push(Stmt::Let { local, init });
        Ok(())
    }

    /// The vector shape a parameter declaration is typed with (through the aliases in scope).
    pub(super) fn vector_parameter(&self, p: Node<'_>) -> Option<(E, u8)> {
        let written = text(p.child_by_field_name("type")?, self.src)
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        super::vector_type(&self.resolve_alias_text(&written))
    }

    /// A vector parameter: `T& v` and `const T& v` name the caller's vector of the same type, `T v` is a copy of its lanes.
    fn bind_vector_argument(
        &mut self,
        p: Node<'_>,
        d: Node<'_>,
        (elem, lanes): (E, u8),
        arg: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<(String, Sym)> {
        let (by_ref, id) = match d.kind() {
            "identifier" => (false, Some(d)),
            "reference_declarator" => (true, d.named_child(0).filter(|i| i.kind() == "identifier")),
            other => return self.not_yet(d, format!("a `{other}` parameter of vector type")),
        };
        let Some(id) = id else {
            return self.not_yet(d, "a vector parameter of an unexpected shape");
        };
        let pname = text(id, self.src).to_string();
        let same = (arg.kind() == "identifier")
            .then(|| self.lookup(text(arg, self.src)))
            .flatten()
            .filter(|s| {
                matches!(s, Sym::Vector(_, e, k) | Sym::VecAlloc(_, e, k) | Sym::VecElement(_, e, k)
                    if (*e, *k) == (elem, lanes))
            });
        if by_ref {
            if let Some(same) = same {
                return Ok((pname, same));
            }
            if !super::has_const(p, self.src) {
                return self.not_yet(
                    arg,
                    "a reference argument that is not a vector local of the parameter's type",
                );
            }
            if let Some(same) = self.vector_element(arg, (elem, lanes), out)? {
                return Ok((pname, same));
            }
        }
        let values = self.vector_value(arg, (elem, lanes))?;
        out.append(&mut self.hoisted);
        let mut ls = [0u32; 4];
        for (k, v) in values.into_iter().enumerate() {
            ls[k] = self.new_local(elem);
            out.push(Stmt::Let {
                local: ls[k],
                init: v,
            });
        }
        Ok((pname, Sym::Vector(ls, elem, lanes)))
    }

    /// A by-value parameter: a fresh local holding the converted argument.
    fn bind_value(
        &mut self,
        pname: String,
        (t, boolean): (E, bool),
        arg: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<(String, Sym)> {
        let (v, vt) = self.expr(arg)?;
        let v = self.convert_c(v, (vt, t), boolean, arg)?;
        out.append(&mut self.hoisted);
        let local = self.new_local(t);
        if boolean {
            self.bools.locals.insert(local);
        }
        out.push(Stmt::Let { local, init: v });
        Ok((pname, Sym::Scalar(local, t, Fixed::No)))
    }

    /// A `T&` parameter: the caller's own local or memory element, which must be of the same type.
    fn bind_reference(
        &mut self,
        pname: String,
        t: E,
        arg: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<(String, Sym)> {
        // a scalar struct field is a local of its own, so it binds like a name
        let target = match arg.kind() {
            "identifier" => self.lookup(text(arg, self.src)),
            "field_expression" => self.resolve_member(arg)?,
            _ => None,
        };
        match target {
            Some(Sym::Scalar(l, at, Fixed::No)) if at == t => {
                Ok((pname, Sym::Scalar(l, t, Fixed::No)))
            }
            Some(Sym::Element(place, at)) if at == t => Ok((pname, Sym::Element(place, t))),
            _ => match self.element_of_type(arg, t, out)? {
                Some(element) => Ok((pname, element)),
                None => self.not_yet(
                    arg,
                    format!(
                        "a reference argument that is not a plain local or memory element of the parameter's type `{t:?}`"
                    ),
                ),
            },
        }
    }

    /// The struct a parameter declaration is typed with, if it is one of this source's structs.
    fn struct_type_of(&self, p: Node<'_>) -> Option<String> {
        let t = p.child_by_field_name("type")?;
        self.struct_named(t).map(str::to_string).or_else(|| {
            // a template parameter bound to a struct for this call (`T v` with `T` deduced to `S`)
            let resolved = self.resolve_alias_text(text(t, self.src));
            self.is_struct(&resolved).then_some(resolved)
        })
    }

    /// A struct parameter: `S& s` aliases the caller's instance, `const S& s` too (it is read-only), `S s` is a copy.
    fn bind_struct_argument(
        &mut self,
        p: Node<'_>,
        arg: Node<'_>,
        sname: &str,
        out: &mut Vec<Stmt>,
    ) -> R<(String, Sym)> {
        let Some(d) = p.child_by_field_name("declarator") else {
            return self.not_yet(p, "an unnamed parameter");
        };
        let (by_ref, id) = match d.kind() {
            "identifier" => (false, Some(d)),
            "reference_declarator" => (true, d.named_child(0).filter(|i| i.kind() == "identifier")),
            other => return self.not_yet(d, format!("a `{other}` parameter of struct type")),
        };
        let Some(id) = id else {
            return self.not_yet(d, "a struct parameter of an unexpected shape");
        };
        let pname = text(id, self.src).to_string();
        if by_ref
            && arg.kind() == "subscript_expression"
            && let Some(element) = self.struct_element(arg)?
            && self.shape_of(&element) == self.shape_named(sname)
        {
            self.flush(out);
            return Ok((pname, Sym::Struct(element)));
        }
        if by_ref {
            let from = self.struct_local_value(arg, sname)?;
            return Ok((pname, Sym::Struct(from)));
        }
        let from = self.struct_value(arg, sname, out)?;
        let copy = self.clone_struct(&from, &pname, arg, out)?;
        Ok((pname, Sym::Struct(copy)))
    }

    /// `T* name` bound to a pointer argument: the pointer, its offset pinned in a local (so it cannot move afterwards).
    /// `ty` is the parameter's pointee and its lane count.
    fn bind_pointer_argument(
        &mut self,
        d: Node<'_>,
        ty: Option<(E, u8)>,
        arg: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<(String, Sym)> {
        let id = d
            .child_by_field_name("declarator")
            .filter(|i| i.kind() == "identifier");
        let Some(id) = id else {
            return self.not_yet(d, "a pointer parameter of an unexpected shape");
        };
        let Some(mut p) = self.ptr_expr(arg)? else {
            return self.not_yet(
                arg,
                "a pointer parameter given something that is not a pointer expression",
            );
        };
        // a scalar parameter takes any lane count of its element, as before; a vector parameter only its own
        if let Some((ty, lanes)) = ty.filter(|(t, n)| *t != p.pointee || (*n > 1 && *n != p.lanes))
        {
            let of = |t: E, n: u8| {
                if n > 1 {
                    format!("{t:?}x{n}")
                } else {
                    format!("{t:?}")
                }
            };
            return self.not_yet(
                arg,
                format!(
                    "an implicit pointer conversion from {}* to {}* (cast it)",
                    of(p.pointee, p.lanes),
                    of(ty, lanes)
                ),
            );
        }
        out.append(&mut self.hoisted);
        p.off = self.pin_offset(p.off, out);
        Ok((text(id, self.src).to_string(), Sym::Pointer(p)))
    }
}

/// The value of a call read as a scalar: a vector result is read by `vector_value`, and is discarded by a call statement.
pub(super) fn scalar_result(r: Option<Returned>) -> Option<(ScalarExpr, E)> {
    match r {
        Some(Returned::Scalar(v, t)) => Some((v, t)),
        Some(Returned::Vector(_) | Returned::Struct(_)) | None => None,
    }
}

/// The parameter list of a function or method (a conversion operator keeps it one level down).
pub(super) fn callee_params(func: Node<'_>) -> Option<Node<'_>> {
    let d = func.child_by_field_name("declarator")?;
    let d = match d.kind() {
        "operator_cast" => d.child_by_field_name("declarator")?,
        // `T& f(...)`: the reference wraps the function declarator
        "reference_declarator" => d.named_child(0)?,
        _ => d,
    };
    d.child_by_field_name("parameters")
}

/// Whether `body` has a `return` that carries a value (a nested lambda's own returns do not count).
pub(super) fn returns_value(body: Node<'_>) -> bool {
    if body.kind() == "lambda_expression" {
        return false;
    }
    if body.kind() == "return_statement" && body.named_child_count() > 0 {
        return true;
    }
    let mut c = body.walk();
    body.named_children(&mut c).any(returns_value)
}

/// The type written after `->` on a function or lambda.
fn trailing_type(func: Node<'_>) -> Option<Node<'_>> {
    let d = func.child_by_field_name("declarator")?;
    d.named_children(&mut d.walk())
        .find(|k| k.kind() == "trailing_return_type")?
        .named_child(0)?
        .child_by_field_name("type")
}
