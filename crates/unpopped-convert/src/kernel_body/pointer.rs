// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Symbolic pointers** (ROADMAP U19 slice 4c-4; pm-kernels ruling Q6, 2026-11-21, `docs/options-u19-slice5-decode-census.md`):
//! the IR has no pointer value (U9c option C was declined), so the walker carries a pointer as a *base* (a buffer parameter or an
//! allocation), the pointee type and a **byte offset** (an `I64` expression), and lowers every dereference to
//! `Place::Raw`/`Place::AllocRaw`. A pointer that must survive as a value (stored to memory, compared, returned from a call that
//! is not inlined, reassigned) is not representable, so it declines.
//!
//! A pointer **local** is fixed when it is declared: its offset is evaluated into a fresh immutable local then, so a later
//! change to a variable the expression mentioned cannot change where the pointer points. An atomic through a pointer into a buffer
//! is an `AtomicRmw`/`AtomicCas` on the `Place::Raw` (a byte-offset atomic); one into an allocation at another type declines.

use super::{R, Sym, Walker, text};
use tree_sitter::Node;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Place, Stmt};
use unpopped_vocab::ElementKind as E;

/// What a pointer points into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PBase {
    /// A buffer parameter (index into `KernelFn::params`).
    Buffer(u32),
    /// An allocation (index into `KernelFn::allocs`).
    Alloc(u32),
    /// A pointer read from a pointer array or made from an integer, held in this IR pointer local (ROADMAP U104).
    Loaded(u32),
}

/// A pointer: where it points into, the type it is read as, and its byte offset from the base's first element.
#[derive(Clone, Debug)]
pub(super) struct PtrVal {
    pub(super) base: PBase,
    pub(super) pointee: E,
    /// The pointee type is `bool` (held as `pointee` `U8`), so a store through it writes `!= 0` (`bools.rs`).
    pub(super) boolean: bool,
    /// `1` for a scalar pointee; `2` or `4` when the pointee is a CUDA vector type (`int4`): then `pointee` is the lane type.
    pub(super) lanes: u8,
    /// Bytes from the start of the base; an `I64` expression.
    pub(super) off: ScalarExpr,
    /// The laid-out struct this pointer points at (U38d): `pointee` is then `U8` and the stride is the layout's size.
    pub(super) strukt: Option<String>,
}

/// The byte size of a pointee type (whole bytes only), or `None`.
pub(super) fn byte_size(t: E) -> Option<i64> {
    Some(match t {
        E::I8 | E::U8 | E::Bool | E::Fp8E4M3FN | E::Fp8E5M2 => 1,
        E::F16 | E::Bf16 | E::I16 | E::U16 => 2,
        E::F32 | E::F32Strict | E::I32 | E::U32 => 4,
        E::F64 | E::I64 | E::U64 => 8,
        _ => return None,
    })
}

impl<'s, 't> Walker<'s, 't> {
    /// A conditional with exactly one `nullptr`/`NULL` arm: the other arm and whether the null one is the consequence.
    fn null_arm<'n>(&self, a: Node<'n>, b: Node<'n>) -> Option<(Node<'n>, bool)> {
        let is_null = |x: Node<'_>| {
            let mut x = x;
            while x.kind() == "parenthesized_expression" {
                match x.named_child(0) {
                    Some(i) => x = i,
                    None => break,
                }
            }
            matches!(text(x, self.src), "nullptr" | "NULL")
        };
        let (ptr_arm, null_on_true) = match (is_null(a), is_null(b)) {
            (false, true) => (a, false),
            (true, false) => (b, true),
            _ => return None,
        };
        Some((ptr_arm, null_on_true))
    }

    /// `Some` if `n` is a pointer expression this walker models (a pointer name, `p + i`, `p - i`, `i + p`, `&p[i]`, a cast to
    /// a pointer type, a parenthesis of one); `None` if it is not a pointer expression; a decline if it is one it cannot model.
    /// `(da != nullptr) ? da + off : nullptr` (either arm the `nullptr`): the optional-pointer idiom. Whether a buffer is null is
    /// known when lifting (`LiftContext::with_null_buffer`), so the condition must be a constant there and picks its arm. A chosen
    /// `nullptr` stands for the other arm's own base when that base is a buffer the caller declared null (so a later `if (p)` is
    /// false and a read through it declines); any other `nullptr` has no representation here and declines.
    fn ptr_conditional(&mut self, n: Node<'_>) -> R<Option<PtrVal>> {
        let (Some(c), Some(a), Some(b)) = (
            n.child_by_field_name("condition"),
            n.child_by_field_name("consequence"),
            n.child_by_field_name("alternative"),
        ) else {
            return Ok(None);
        };
        let Some((ptr_arm, null_on_true)) = self.null_arm(a, b) else {
            return Ok(None);
        };
        let (cv, _) = self.truth_expr(c)?;
        let ScalarExpr::ConstInt(v, _) = cv else {
            return self.not_yet(
                c,
                "a pointer chosen by a condition that is not known when lifting",
            );
        };
        let null_chosen = (v != 0) == null_on_true;
        let Some(p) = self.ptr_expr(ptr_arm)? else {
            return Ok(None);
        };
        if !null_chosen {
            return Ok(Some(p));
        }
        let declared_null = match &p.base {
            PBase::Buffer(i) => self
                .params
                .get(*i as usize)
                .is_some_and(|q| self.null_buffers.contains(&q.name)),
            PBase::Alloc(_) | PBase::Loaded(_) => false,
        };
        if declared_null {
            Ok(Some(p))
        } else {
            self.not_yet(
                n,
                "a `nullptr` pointer value that is not a buffer the caller declared null",
            )
        }
    }

    pub(super) fn ptr_expr(&mut self, n: Node<'_>) -> R<Option<PtrVal>> {
        match n.kind() {
            "identifier" => Ok(self.pointer_named(text(n, self.src))),
            "parenthesized_expression" => match n.named_child(0) {
                Some(i) => self.ptr_expr(i),
                None => Ok(None),
            },
            "field_expression" => {
                if let Some(p) = self.layout_field_pointer(n)? {
                    return Ok(Some(p));
                }
                Ok(match self.resolve_member(n)? {
                    Some(Sym::Pointer(p)) => Some(p),
                    // an array field of a struct is a private allocation: the member decays to a pointer to it
                    Some(Sym::Alloc(i, e)) => Some(PtrVal {
                        base: PBase::Alloc(i),
                        pointee: e,
                        boolean: self.bools.allocs.contains(&i),
                        lanes: 1,
                        off: ScalarExpr::ConstInt(0, E::I64),
                        strukt: None,
                    }),
                    _ => None,
                })
            }
            "conditional_expression" => self.ptr_conditional(n),
            "cast_expression" => self.ptr_cast(n),
            "call_expression" => self.ptr_reinterpret(n),
            "binary_expression" => self.ptr_arith(n),
            "pointer_expression" => self.ptr_address_of(n),
            "subscript_expression" => self.loaded_pointer(n),
            _ => Ok(None),
        }
    }

    pub(super) fn pointer_named(&self, name: &str) -> Option<PtrVal> {
        let zero = ScalarExpr::ConstInt(0, E::I64);
        match self.lookup(name)? {
            Sym::Buffer(i, e) => Some(PtrVal {
                base: PBase::Buffer(i),
                pointee: e,
                boolean: self.bools.buffers.contains(&i),
                lanes: 1,
                off: zero,
                strukt: None,
            }),
            Sym::Alloc(i, e) => Some(PtrVal {
                base: PBase::Alloc(i),
                pointee: e,
                boolean: self.bools.allocs.contains(&i),
                lanes: 1,
                off: zero,
                strukt: None,
            }),
            Sym::Pointer(p) => Some(p),
            _ => None,
        }
    }

    /// `reinterpret_cast<T*>(p)`: the same place, read as `T` (as `(T*)p`).
    fn ptr_reinterpret(&mut self, n: Node<'_>) -> R<Option<PtrVal>> {
        let f = n
            .child_by_field_name("function")
            .map_or("", |f| text(f, self.src));
        // `static_cast<T*>(p)` between pointer types (a `void*` to `T*` is the usual one) reads the same place as `reinterpret_cast`
        let Some(inner) = f
            .strip_prefix("reinterpret_cast<")
            .or_else(|| f.strip_prefix("static_cast<"))
            .or_else(|| f.strip_prefix("const_cast<"))
            .and_then(|r| r.strip_suffix('>'))
            .map(|t| t.trim().trim_start_matches("const ").trim())
        else {
            return Ok(None);
        };
        let Some(tname) = inner.strip_suffix('*').map(str::trim) else {
            return Ok(None);
        };
        let args = self.call_args(n);
        let [a] = args.as_slice() else {
            return Ok(None);
        };
        let Some(mut p) = self.ptr_expr(*a)?.or_else(|| self.word_aligned_down(*a)) else {
            if let Ok(elem) = self.ctype(tname)
                && let Some(mut p) = self.integer_to_pointer(*a, elem)?
            {
                p.boolean = self.is_bool_name(tname);
                return Ok(Some(p));
            }
            return self.not_yet(n, "a `reinterpret_cast` of something that is not a pointer");
        };
        p.boolean = self.is_bool_name(tname);
        if let Some((elem, lanes)) = super::vector_type(&self.resolve_alias_text(tname)) {
            (p.pointee, p.lanes, p.strukt) = (elem, lanes, None);
        } else if let Some(sname) = self.layout_name(tname) {
            (p.pointee, p.lanes, p.strukt) = (E::U8, 1, Some(sname));
        } else {
            match self.ctype(tname) {
                Ok(e) => (p.pointee, p.lanes, p.strukt) = (e, 1, None),
                Err(why) => {
                    return self.not_yet(n, format!("a `reinterpret_cast` to `{tname}*`: {why}"));
                }
            }
        }
        Ok(Some(p))
    }

    /// `(T*)p`: the same place, read as `T`.
    fn ptr_cast(&mut self, n: Node<'_>) -> R<Option<PtrVal>> {
        let (Some(ty), Some(v)) = (
            n.child_by_field_name("type"),
            n.child_by_field_name("value"),
        ) else {
            return Ok(None);
        };
        let is_ptr = ty
            .child_by_field_name("declarator")
            .is_some_and(|d| d.kind().contains("pointer"));
        if !is_ptr {
            return Ok(None);
        }
        let Some(mut p) = self.ptr_expr(v)?.or_else(|| self.word_aligned_down(v)) else {
            return self.cast_integer_to_pointer(n, ty, v);
        };
        let tname = ty.child_by_field_name("type").map(|t| {
            text(t, self.src)
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
        });
        p.boolean = tname.as_deref().is_some_and(|t| self.is_bool_name(t));
        if let Some(sname) = tname.as_deref().and_then(|t| self.layout_name(t)) {
            (p.pointee, p.lanes, p.strukt) = (E::U8, 1, Some(sname));
        } else if let Some((elem, lanes)) = tname
            .as_deref()
            .and_then(|t| super::vector_type(&self.resolve_alias_text(t)))
        {
            (p.pointee, p.lanes, p.strukt) = (elem, lanes, None);
        } else {
            p.pointee = self.type_of(ty.child_by_field_name("type"), ty)?;
            (p.lanes, p.strukt) = (1, None);
        }
        Ok(Some(p))
    }

    /// `(T*)x` where `x` is not a pointer: a 64-bit integer converts; anything else declines.
    fn cast_integer_to_pointer(
        &mut self,
        n: Node<'_>,
        ty: Node<'_>,
        v: Node<'_>,
    ) -> R<Option<PtrVal>> {
        let elem = self.type_of(ty.child_by_field_name("type"), ty)?;
        let boolean = ty
            .child_by_field_name("type")
            .is_some_and(|t| self.is_bool_name(text(t, self.src)));
        match self.integer_to_pointer(v, elem)? {
            Some(p) => Ok(Some(PtrVal { boolean, ..p })),
            None => self.not_yet(
                n,
                "a cast to a pointer type of something that is not a pointer or a 64-bit integer",
            ),
        }
    }

    /// Whether `n` is a multi-dimensional array named as it is (local or field): it decays to a pointer to its rows.
    fn is_row_array(&mut self, n: Node<'_>) -> R<bool> {
        let sym = match n.kind() {
            "parenthesized_expression" => match n.named_child(0) {
                Some(i) => return self.is_row_array(i),
                None => None,
            },
            "identifier" => self.lookup(text(n, self.src)),
            "field_expression" => self.resolve_member(n)?,
            _ => None,
        };
        Ok(matches!(sym, Some(Sym::Alloc(alloc, _)) if self.alloc_dims.contains_key(&alloc)))
    }

    /// `p + i`, `i + p`, `p - i`.
    fn ptr_arith(&mut self, n: Node<'_>) -> R<Option<PtrVal>> {
        let (Some(l), Some(r), Some(op)) = (
            n.child_by_field_name("left"),
            n.child_by_field_name("right"),
            n.child_by_field_name("operator"),
        ) else {
            return Ok(None);
        };
        let op = text(op, self.src);
        if op != "+" && op != "-" {
            return Ok(None);
        }
        if self.is_row_array(l)? || self.is_row_array(r)? {
            return self.not_yet(
                n,
                "arithmetic on the name of a multi-dimensional array, which steps by whole rows (cast it to `T*` first)",
            );
        }
        if let Some(p) = self.ptr_expr(l)? {
            if self.ptr_expr(r)?.is_some() {
                return self.not_yet(n, "a pointer difference or a sum of two pointers");
            }
            return self.offset_by(p, r, op == "-", n).map(Some);
        }
        if op == "+"
            && let Some(p) = self.ptr_expr(r)?
        {
            return self.offset_by(p, l, false, n).map(Some);
        }
        Ok(None)
    }

    /// `&a[i][j]` of a multi-dimensional array: the flat element's address (the array is one row-major allocation); `None` when
    /// `arg` is not such an element.
    pub(super) fn nd_element_address(&mut self, arg: Node<'_>) -> R<Option<PtrVal>> {
        let Some((Place::Alloc { alloc, index }, elem)) = self.nd_element_place(arg)? else {
            return Ok(None);
        };
        let Some(size) = byte_size(elem) else {
            return self.not_yet(arg, format!("a pointer to {elem:?} (no whole-byte size)"));
        };
        let off = ScalarExpr::Mul(
            Box::new(index),
            Box::new(ScalarExpr::ConstInt(i128::from(size), E::I64)),
        );
        Ok(Some(PtrVal {
            base: PBase::Alloc(alloc),
            pointee: elem,
            boolean: self.bools.allocs.contains(&alloc),
            lanes: 1,
            off,
            strukt: None,
        }))
    }

    /// The place `p[index]` (`index` of `None` is `*p`), and its type.
    pub(super) fn pointer_place(
        &mut self,
        p: &PtrVal,
        index: Option<Node<'_>>,
        at: Node<'_>,
    ) -> R<(Place, E)> {
        if p.strukt.is_some() {
            return self.not_yet(
                at,
                "a struct read or written whole through a pointer (read a member: `p[i].field`)",
            );
        }
        let off = match index {
            Some(i) => {
                let step = self.scaled(i, p.pointee, at)?;
                ScalarExpr::Add(Box::new(p.off.clone()), Box::new(step))
            }
            None => p.off.clone(),
        };
        let place = match p.base {
            PBase::Buffer(buffer) => Place::Raw {
                buffer,
                byte_offset: off,
                elem: p.pointee,
            },
            PBase::Alloc(alloc) => Place::AllocRaw {
                alloc,
                byte_offset: off,
                elem: p.pointee,
            },
            PBase::Loaded(local) => self.loaded_place(local, p, &off, at)?,
        };
        // set last: a pointer read inside `index` must not decide for this place
        self.bools.through_pointer = p.boolean;
        Ok((place, p.pointee))
    }

    /// Binds a pointer local: its offset pinned to a local the pointer can move (when it is assigned) or a fixed value.
    pub(super) fn bind_pointer_local(&mut self, id: Node<'_>, mut p: PtrVal, out: &mut Vec<Stmt>) {
        self.flush(out);
        let name = text(id, self.src).to_string();
        p.off = if self.assigned.contains(&name) {
            // the pointer moves (`p += n`): its offset is a local the assignment can update, even when it starts constant
            let local = self.new_local(E::I64);
            self.aligned.insert(local, self.divisor(&p.off));
            out.push(Stmt::Let { local, init: p.off });
            ScalarExpr::Local(local)
        } else {
            self.pin_offset(p.off, out)
        };
        if let ScalarExpr::Local(local) = p.off {
            // a pointer moves in whole elements, so no more than one element's alignment survives a move
            let size = byte_size(p.pointee).map_or(1, |s| s * i64::from(p.lanes));
            if self.assigned.contains(&name) {
                let d = self.aligned.get(&local).copied().unwrap_or(1);
                self.aligned.insert(local, d.min(size));
            }
        }
        self.scopes
            .last_mut()
            .expect("a scope is open")
            .insert(name, Sym::Pointer(p));
    }

    /// One declarator of `T* name = <pointer expression>;`.
    fn pointer_declarator(
        &mut self,
        d: Node<'_>,
        (ty, lanes): (E, u8),
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let (id, value) = match d.kind() {
            "init_declarator" => (
                d.child_by_field_name("declarator"),
                d.child_by_field_name("value"),
            ),
            _ => (Some(d), None),
        };
        let id = id
            .filter(|i| i.kind() == "pointer_declarator")
            .and_then(|i| i.child_by_field_name("declarator"));
        if id.is_some_and(|i| i.kind() == "array_declarator") {
            return self.pointer_array_declarator(d, (ty, lanes), out);
        }
        let (Some(id), Some(value)) = (id.filter(|i| i.kind() == "identifier"), value) else {
            return self.not_yet(
                d,
                "a pointer local that is not `T* name = <pointer expression>;`",
            );
        };
        let Some(p) = self.ptr_expr(value)? else {
            return self.not_yet(
                value,
                "a pointer local initialised from something that is not a pointer expression",
            );
        };
        if p.pointee != ty || p.lanes != lanes {
            return self.not_yet(
                value,
                format!(
                    "an implicit pointer conversion from {:?}* to {ty:?}* (cast it)",
                    p.pointee
                ),
            );
        }
        self.bind_pointer_local(id, p, out);
        Ok(())
    }

    /// `T* name = <pointer expression>;`: a pointer local, fixed now (its offset is evaluated into a local).
    pub(super) fn pointer_declaration(
        &mut self,
        n: Node<'_>,
        ty: E,
        lanes: u8,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let mut c = n.walk();
        let decls: Vec<_> = n.children_by_field_name("declarator", &mut c).collect();
        for d in decls {
            self.pointer_declarator(d, (ty, lanes), out)?;
        }
        Ok(())
    }

    /// `p += n` / `p -= n` on a pointer local that was declared as a mover: its offset local moves by `n` elements. Any other
    /// assignment to a pointer local (a new base, `p = q`) declines.
    pub(super) fn move_pointer(
        &mut self,
        lhs: Node<'_>,
        p: &PtrVal,
        op: &str,
        rhs: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        self.movable(lhs, p, op)?;
        let by = self.expr(rhs)?;
        self.move_pointer_by(lhs, p, op, by, out)
    }

    /// The offset local and element size of a pointer that `op` can move; declines otherwise.
    fn movable(&self, lhs: Node<'_>, p: &PtrVal, op: &str) -> R<(u32, i64)> {
        let name = text(lhs, self.src);
        let (ScalarExpr::Local(local), true) = (&p.off, matches!(op, "+" | "-")) else {
            return self.not_yet(
                lhs,
                format!("an assignment to `{name}`, which is not a scalar local (a pointer local only moves with `+=` or `-=`)"),
            );
        };
        let Some(size) = byte_size(p.pointee).map(|s| s * i64::from(p.lanes)) else {
            return self.not_yet(
                lhs,
                format!("moving the pointer `{name}`, whose pointee has no whole-byte size"),
            );
        };
        Ok((*local, size))
    }

    /// [`Self::move_pointer`] with the number of elements already evaluated (`p++` moves by one).
    pub(super) fn move_pointer_by(
        &mut self,
        lhs: Node<'_>,
        p: &PtrVal,
        op: &str,
        (r, rt): (ScalarExpr, E),
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let (local, size) = self.movable(lhs, p, op)?;
        let n = self.convert(r, rt, E::I64, lhs)?;
        let delta = ScalarExpr::Mul(
            Box::new(n),
            Box::new(ScalarExpr::ConstInt(i128::from(size), E::I64)),
        );
        let cur = Box::new(ScalarExpr::Local(local));
        let value = if op == "+" {
            ScalarExpr::Add(cur, Box::new(delta))
        } else {
            ScalarExpr::Sub(cur, Box::new(delta))
        };
        self.flush(out);
        out.push(Stmt::Assign { local, value });
        Ok(())
    }

    /// The offset in a fresh immutable local (so the pointer cannot move when a variable its expression named changes).
    pub(super) fn pin_offset(&mut self, off: ScalarExpr, out: &mut Vec<Stmt>) -> ScalarExpr {
        if matches!(off, ScalarExpr::ConstInt(..)) {
            return off;
        }
        let local = self.new_local(E::I64);
        self.aligned.insert(local, self.divisor(&off));
        out.push(Stmt::Let { local, init: off });
        ScalarExpr::Local(local)
    }
}
