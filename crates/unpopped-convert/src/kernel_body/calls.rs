// SPDX-License-Identifier: MIT OR Apache-2.0
//! Calls: math functions through the frontend's tables, atomics and call statements (ROADMAP U19).

use super::*;

impl<'s, 't> Walker<'s, 't> {
    /// A call statement on a member (`group.sync()`, a tile or method call), a `memcpy`, or a functor call; `None` when `e` is
    /// none of those.
    fn method_or_functor_statement(&mut self, e: Node<'_>, out: &mut Vec<Stmt>) -> Option<R<()>> {
        if let Some(f) = e
            .child_by_field_name("function")
            .filter(|f| f.kind() == "field_expression")
        {
            if let Some(r) = self.group_statement(e, f, out) {
                return Some(r);
            }
            if let Some(r) = self.cuda_pipeline_method(e, f, out) {
                return Some(r);
            }
            if let Some(r) = self.tile_statement(e, f, out) {
                return Some(r);
            }
            return Some(self.method_statement(e, f, out));
        }
        if let Some(r) = self.memcpy_statement(e, out) {
            return Some(r);
        }
        if let Some(f) = e.child_by_field_name("function")
            && let Some(r) = self.functor_call(e, f, out)
        {
            return Some(r.map(|_| ()));
        }
        None
    }

    /// A call statement: only `__syncthreads()` (a block barrier) in slice 2.
    pub(super) fn call_statement(&mut self, e: Node<'_>, out: &mut Vec<Stmt>) -> R<()> {
        if let Some(r) = self.method_or_functor_statement(e, out) {
            return r;
        }
        let callee = e
            .child_by_field_name("function")
            .map(|f| self.short_callee(text(f, self.src)));
        let nargs = e
            .child_by_field_name("arguments")
            .map_or(0, |a| a.named_child_count());
        if let Some(r) = callee.and_then(|c| self.wmma_statement(e, c, out)) {
            return r;
        }
        if let Some(r) = callee.and_then(|c| self.surface_statement(e, c, out)) {
            return r;
        }
        if let Some(r) = callee.and_then(|c| self.pipeline_statement(e, c, out)) {
            return r;
        }
        if let Some(r) = callee.and_then(|c| self.cuda_pipeline_call(e, c, out)) {
            return r;
        }
        match (callee, nargs) {
            (Some("__syncthreads"), 0) if self.launch.is_some() => push(
                out,
                Stmt::Barrier {
                    scope: Scope::Block,
                    kind: BarrierKind::Full,
                },
            ),
            (Some(f), _) if self.defines(f) || self.names_explicit_template(f) => {
                self.flush(out);
                self.inline_call(e, f, out)?;
                Ok(())
            }
            (Some(f), _) if f.starts_with("atomic") => {
                self.atomic(e, f, false)?;
                self.flush(out);
                Ok(())
            }
            (Some("__syncthreads"), _) => self.not_yet(
                e,
                "`__syncthreads` without a launch (use `lift_kernel_launched`) or with arguments",
            ),
            (Some(f), _) => self.not_yet(e, self.unexpanded_or(f, format!("a call to `{f}`"))),
            (None, _) => self.not_yet(e, "a call"),
        }
    }

    pub(super) fn call_args<'n>(&self, n: Node<'n>) -> Vec<Node<'n>> {
        n.child_by_field_name("arguments")
            .map_or_else(Vec::new, |a| {
                let mut c = a.walk();
                a.named_children(&mut c).collect()
            })
    }

    /// `(Acc)(x)` where the grammar read `(Acc)` as a parenthesised expression because it did not know `Acc` is a type: when the
    /// name is a type alias (or scalar type) and no variable of that name is in scope, it is the C cast to it. `None` otherwise.
    fn parenthesised_type_cast(
        &mut self,
        call: Node<'_>,
        f: Node<'_>,
    ) -> Option<R<(ScalarExpr, E)>> {
        if f.kind() != "parenthesized_expression" {
            return None;
        }
        let inner = f
            .named_child(0)
            .filter(|i| matches!(i.kind(), "identifier" | "type_identifier"))?;
        let name = text(inner, self.src);
        if self.lookup(name).is_some() {
            return None;
        }
        let to = self.ctype(name).ok()?;
        let args = self.call_args(call);
        let [x] = args.as_slice() else {
            return Some(
                self.not_yet(call, format!("a cast to `{name}` of {} values", args.len())),
            );
        };
        Some((|| {
            let (e, from) = self.expr(*x)?;
            Ok((
                self.convert_c(e, (from, to), self.is_bool_name(name), *x)?,
                to,
            ))
        })())
    }

    /// A namespace-qualified call (`baracuda::block_reduce_max_f32(..)`) of a function this source defines is that function by its
    /// short name (the walker is namespace-blind, as for qualified template calls). Any other name is returned as written.
    pub(super) fn short_callee<'a>(&self, written: &'a str) -> &'a str {
        // `(f)(x)`: a callee in parentheses (a function substituted for a template parameter, once per level) is `f`, but only
        // when `f` is a function this source defines: `(Idx)(x)` with a local `Idx` is not a call of it
        let mut name = written.trim();
        while let Some(inner) = name
            .strip_prefix('(')
            .and_then(|r| r.strip_suffix(')'))
            .map(str::trim)
            .filter(|n| {
                !n.is_empty()
                    && n.chars().all(|c| {
                        c.is_ascii_alphanumeric() || c == '_' || c == ':' || c == '(' || c == ')'
                    })
            })
        {
            name = inner;
        }
        let known = |n: &str| {
            self.defines(n)
                || n.rsplit_once("::")
                    .is_some_and(|(_, short)| self.defines(short))
        };
        if name.len() != written.trim().len() && !known(name) {
            return written;
        }
        if self.defines(name) {
            return name;
        }
        // `ns::Struct::f` or `ns::f`: the namespace is not a scope the walker keeps, so each leading `x::` is dropped until a
        // function this source defines is named (`ns::Acc__t0::init` is `Acc__t0::init`, then `init`)
        let mut rest = name;
        while let Some((_, tail)) = rest.split_once("::") {
            if self.defines(tail) {
                return tail;
            }
            rest = tail;
        }
        name
    }

    /// A math call through the frontend's tables, or an atomic that returns the old value (hoisted as a statement).
    pub(super) fn call_expr(&mut self, n: Node<'_>) -> R<(ScalarExpr, E)> {
        let Some(f) = n.child_by_field_name("function") else {
            return self.not_yet(n, "a call of an unexpected shape");
        };
        if let Some(r) = self.parenthesised_type_cast(n, f) {
            return r;
        }
        if f.kind() == "field_expression" {
            if let Some(r) = self.group_value(n, f) {
                return r;
            }
            if let Some(r) = self.tile_value(n, f) {
                return r;
            }
            return self.method_value(n, f);
        }
        let mut body = Vec::new();
        if let Some(r) = self.functor_call(n, f, &mut body) {
            let r = r?;
            self.hoisted.append(&mut body);
            return match r {
                Some(v) => Ok(v),
                None => self.not_yet(n, "the result of a functor call that returns void"),
            };
        }
        let name = self.short_callee(text(f, self.src));
        if let Some(r) = self.intrinsic_call(n, name) {
            return r;
        }
        self.named_call(n, name)
    }

    /// A call to one of the closed intrinsic families (tile, shuffle, conversion, rounding, fast-math, half, complex, class).
    fn intrinsic_call(&mut self, n: Node<'_>, name: &str) -> Option<R<(ScalarExpr, E)>> {
        if let Some(r) = self.tile_reduce(n, name) {
            return Some(r);
        }
        if let Some(r) = self.sync_shuffle(n, name) {
            return Some(r);
        }
        if let Some(r) = self.sync_vote(n, name) {
            return Some(r);
        }
        if let Some(r) = self.convert_intrinsic(n, name) {
            return Some(r);
        }
        if let Some(r) = self.rounded_arithmetic(n, name) {
            return Some(r);
        }
        if let Some(r) = self.fast_math(n, name) {
            return Some(r);
        }
        if let Some(r) = self.bitcast_intrinsic(n, name) {
            return Some(r);
        }
        if let Some(r) = self.half_conversion(n, name) {
            return Some(r);
        }
        if let Some(r) = self.fp8_widening(n, name) {
            return Some(r);
        }
        if let Some(r) = self.half_intrinsic(n, name) {
            return Some(r);
        }
        if let Some(r) = self.complex_scalar(n, name) {
            return Some(r);
        }
        if let Some(r) = self.half2_lane(n, name) {
            return Some(r);
        }
        if let Some(r) = self.float_class(n, name) {
            return Some(r);
        }
        None
    }

    /// A call by name: a function defined in the source (inlined), an atomic, a cast, `min`/`max`, `__ldg` or a math function.
    fn named_call(&mut self, n: Node<'_>, name: &str) -> R<(ScalarExpr, E)> {
        if self.defines(name) || self.names_explicit_template(name) {
            let mut body = Vec::new();
            let r = self.inline_call(n, name, &mut body)?;
            self.hoisted.append(&mut body);
            return match r {
                Some(v) => Ok(v),
                None => self.not_yet(n, format!("the result of `{name}`, which returns void")),
            };
        }
        if name.starts_with("atomic") {
            return match self.atomic(n, name, true)? {
                Some(v) => Ok(v),
                None => self.not_yet(n, "an atomic without a result"),
            };
        }
        if let Some(r) = self.texture_call(n, name) {
            return r;
        }
        let args = self.call_args(n);
        if let Some(r) = self.functional_cast(n, name, &args)? {
            return Ok(r);
        }
        if matches!(name, "min" | "max") && args.len() == 2 {
            return self.min_max(n, name == "min", args[0], args[1]);
        }
        if name == "__ldg" && args.len() == 1 {
            // `__ldg(&a[i])` is a read through the read-only cache: a plain load (the cache path is a hint, never a meaning)
            let (place, elem, _) = self.address_of(args[0])?;
            let local = self.new_local(elem);
            self.hoisted.push(Stmt::Load { local, place });
            return Ok((ScalarExpr::Local(local), elem));
        }
        match args.len() {
            3 if matches!(name, "fma" | "fmaf") => self.fused_multiply_add(n, name, &args),
            1 if self.unary_op(name).is_some() => self.math_unary(n, name, args[0]),
            2 if self.binary_op(name).is_some() => self.math_binary(n, name, args[0], args[1]),
            _ => self.not_yet(
                n,
                self.unexpanded_or(
                    name,
                    format!("a call to `{name}` with {} argument(s)", args.len()),
                ),
            ),
        }
    }

    /// A C++ functional cast `uint64_t(x)` or `static_cast<uint64_t>(x)`: the same conversion as `(uint64_t)x`; `None` when `name` is not
    /// a scalar type with one argument.
    fn functional_cast(
        &mut self,
        n: Node<'_>,
        name: &str,
        args: &[Node<'_>],
    ) -> R<Option<(ScalarExpr, E)>> {
        let cast_to = name
            .strip_prefix("static_cast<")
            .and_then(|r| r.strip_suffix('>'))
            .map_or(name, str::trim);
        let cast_to = name
            .strip_prefix("reinterpret_cast<")
            .and_then(|r| r.strip_suffix('>'))
            .map_or(cast_to, str::trim);
        let (Ok(to), 1) = (self.ctype(cast_to), args.len()) else {
            return Ok(None);
        };
        if let Some(r) = self.pointer_to_integer(args[0], to, n)? {
            return Ok(Some(r));
        }
        if name.starts_with("reinterpret_cast<") {
            return self.not_yet(n, "a `reinterpret_cast` of a value to a scalar type");
        }
        let (v, from) = self.expr(args[0])?;
        let boolean = self.is_bool_name(cast_to);
        Ok(Some((self.convert_c(v, (from, to), boolean, n)?, to)))
    }

    /// The element place a raw (byte-offset) place names, when it is an element of the base's own type: an atomic's place is an
    /// element, and a pointer into a buffer or array (`T* p = &a[i]`, a helper's `T* addr`) is the byte offset `i * sizeof(T)`.
    /// A place at another type (a cast pointer) stays raw and the atomic declines.
    fn unraw(&self, place: Place) -> Place {
        match place {
            Place::Raw {
                buffer,
                byte_offset,
                elem,
            } if matches!(
                self.params.get(buffer as usize).map(|p| &p.kind),
                Some(unpopped::kernel::ParamKind::Buffer { elem: be, rank: Some(1), .. }) if *be == elem
            ) =>
            {
                Place::Logical {
                    buffer,
                    coords: vec![element_index(byte_offset, elem)],
                }
            }
            Place::AllocRaw {
                alloc,
                byte_offset,
                elem,
            } if self
                .allocs
                .get(alloc as usize)
                .is_some_and(|a| a.elem == elem) =>
            {
                Place::Alloc {
                    alloc,
                    index: element_index(byte_offset, elem),
                }
            }
            other => other,
        }
    }

    /// `atomicAdd(&a[i], v)` and its kin: one `AtomicRmw` (or `AtomicCas`), relaxed, at device scope (block scope on a
    /// `__shared__` array), as CUDA's are. With `want_old` the old value is a fresh local and the result.
    pub(super) fn atomic(
        &mut self,
        n: Node<'_>,
        name: &str,
        want_old: bool,
    ) -> R<Option<(ScalarExpr, E)>> {
        let args = self.call_args(n);
        let Some(op) = atomic_op(name) else {
            return self.not_yet(n, format!("the atomic `{name}`"));
        };
        let want = if op.is_some() { 2 } else { 3 };
        if args.len() != want {
            return self.not_yet(n, format!("`{name}` with {} argument(s)", args.len()));
        }
        let (place, elem, scope) = self.address_of(args[0])?;
        let place = self.unraw(place);
        // a buffer `Raw` place takes an atomic (the IR's `AtomicRmw`/`AtomicCas` byte-offset form); an allocation one does not yet
        if matches!(place, Place::AllocRaw { .. }) {
            return self.not_yet(
                n,
                "an atomic through a pointer into an allocation at another type (the IR's allocation atomics take no raw place)",
            );
        }
        // the IR's float `Max`/`Min` keeps a NaN; CUDA's atomic is not stated to, so it is not the same statement
        if matches!(op, Some(AtomicOp::Max | AtomicOp::Min))
            && unpopped::types::int_range(elem).is_none()
        {
            return self.not_yet(n, format!("`{name}` on a floating-point element"));
        }
        let old = want_old.then(|| self.new_local(elem));
        let stmt = self.atomic_stmt(op, &args, (place, elem, scope), old)?;
        self.hoisted.push(stmt);
        Ok(old.map(|l| (ScalarExpr::Local(l), elem)))
    }

    /// The `AtomicRmw` (or, for `atomicCAS`, the `AtomicCas`) of `args` on `target`.
    fn atomic_stmt(
        &mut self,
        op: Option<AtomicOp>,
        args: &[Node<'_>],
        (place, elem, scope): (Place, E, Scope),
        old: Option<u32>,
    ) -> R<Stmt> {
        let first = self.expr(args[1])?;
        let first = self.convert(first.0, first.1, elem, args[1])?;
        let order = MemoryOrder::Relaxed;
        Ok(match op {
            Some(op) => Stmt::AtomicRmw {
                op,
                place,
                value: first,
                old,
                order,
                scope,
            },
            None => {
                let d = self.expr(args[2])?;
                let desired = self.convert(d.0, d.1, elem, args[2])?;
                Stmt::AtomicCas {
                    place,
                    expected: first,
                    desired,
                    old,
                    order,
                    scope,
                }
            }
        })
    }

    /// CUDA `min(a, b)` and `max(a, b)`: the plain integer minimum or maximum, and on floats `fminf`/`fmaxf` (the IEEE form that
    /// returns the other operand when one is NaN). Both operands convert to their common type first.
    fn min_max(
        &mut self,
        n: Node<'_>,
        is_min: bool,
        a: Node<'_>,
        b: Node<'_>,
    ) -> R<(ScalarExpr, E)> {
        let (x, xt) = self.expr(a)?;
        let (y, yt) = self.expr(b)?;
        let common = self.common_type(xt, yt, n)?;
        let x = self.convert(x, xt, common, a)?;
        let y = self.convert(y, yt, common, b)?;
        let op = match (is_min, int_range(common).is_some()) {
            (true, true) => BinaryOp::Min,
            (false, true) => BinaryOp::Max,
            (true, false) => BinaryOp::FminIeee,
            (false, false) => BinaryOp::FmaxIeee,
        };
        let e = ScalarExpr::Binary(op, Box::new(x), Box::new(y));
        let ty = self.ty_of(&e, n)?;
        Ok((e, ty))
    }
}

/// The IR operation of a CUDA atomic: `Some(Some(op))` for a read-modify-write, `Some(None)` for `atomicCAS`, `None` for any
/// other name.
fn atomic_op(name: &str) -> Option<Option<AtomicOp>> {
    Some(match name {
        "atomicAdd" => Some(AtomicOp::Add),
        "atomicMax" => Some(AtomicOp::Max),
        "atomicMin" => Some(AtomicOp::Min),
        "atomicAnd" => Some(AtomicOp::And),
        "atomicOr" => Some(AtomicOp::Or),
        "atomicXor" => Some(AtomicOp::Xor),
        "atomicExch" => Some(AtomicOp::Exchange),
        "atomicInc" => Some(AtomicOp::Inc),
        "atomicDec" => Some(AtomicOp::Dec),
        "atomicCAS" => None,
        _ => return None,
    })
}

/// The element index of a byte offset into storage of `elem`-typed elements (`elem` has a whole byte size).
fn element_index(byte_offset: ScalarExpr, elem: E) -> ScalarExpr {
    let size = super::pointer::byte_size(elem).unwrap_or(1);
    ScalarExpr::Div(
        Box::new(byte_offset),
        Box::new(ScalarExpr::ConstInt(i128::from(size), E::I64)),
    )
}
