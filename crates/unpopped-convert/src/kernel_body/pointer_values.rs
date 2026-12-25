// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Pointers as values in C source** (ROADMAP U104): arrays of pointers (`T* a[N];`, `a[i] = p;` and a pointer read back from
//! `a[i]`), a pointer converted to a 64-bit integer (`(uintptr_t)p`) and an integer converted back (`(T*)x`), lifted to the IR's
//! pointer array and `Stmt::PtrToInt` / `PtrExpr::FromInt`. C does not say which memory such a pointer points into, so it is
//! `Generic`; nothing is inferred from what is stored.
//!
//! An IR pointer moves in whole elements and the walker's pointer in bytes, so a pointer is stored in an array only when its byte
//! offset is known to be a multiple of its element size ([`Walker::divisor`]). A conversion to an integer keeps any byte offset.

use super::pointer::{PBase, PtrVal, byte_size};
use super::*;
use unpopped::kernel::{PtrBase, PtrExpr};

/// The largest alignment the walker tracks: the largest element size.
const MAX_ALIGN: i64 = 8;

/// The array of pointers a pointer is stored into: which array, its element type, and the slot index.
struct ArraySlot {
    array: u32,
    elem: E,
    index: ScalarExpr,
}

impl<'s, 't> Walker<'s, 't> {
    /// The largest power of two, up to [`MAX_ALIGN`], that the `I64` byte offset `e` is known to be a multiple of.
    pub(super) fn divisor(&self, e: &ScalarExpr) -> i64 {
        match e {
            ScalarExpr::ConstInt(0, _) => MAX_ALIGN,
            ScalarExpr::ConstInt(v, _) => 1 << v.trailing_zeros().min(3),
            ScalarExpr::Mul(a, b) => (self.divisor(a) * self.divisor(b)).min(MAX_ALIGN),
            ScalarExpr::Add(a, b) | ScalarExpr::Sub(a, b) => self.divisor(a).min(self.divisor(b)),
            ScalarExpr::Local(l) => self.aligned.get(l).copied().unwrap_or(1),
            // a wrapping integer conversion keeps the low bits, which are all a divisor up to `MAX_ALIGN` reads
            ScalarExpr::Cast(inner, spec)
                if spec.sat == unpopped::ir::Saturation::Wrap && int_range(spec.to).is_some() =>
            {
                self.divisor(inner)
            }
            _ => 1,
        }
    }

    /// `off` bytes as whole elements of `size` bytes, or `None` when `off` is not known to be a whole number of them.
    fn elements(&self, off: &ScalarExpr, size: i64) -> Option<ScalarExpr> {
        if self.divisor(off) < size {
            return None;
        }
        let whole = |v: i128| v / i128::from(size);
        Some(match off {
            ScalarExpr::ConstInt(v, t) => ScalarExpr::ConstInt(whole(*v), *t),
            ScalarExpr::Mul(a, b) => match &**b {
                ScalarExpr::ConstInt(k, _) if *k == i128::from(size) => (**a).clone(),
                ScalarExpr::ConstInt(k, t) if k % i128::from(size) == 0 => {
                    ScalarExpr::Mul(a.clone(), Box::new(ScalarExpr::ConstInt(whole(*k), *t)))
                }
                _ => divided(off, size),
            },
            ScalarExpr::Add(a, b) => match (self.elements(a, size), self.elements(b, size)) {
                (Some(ScalarExpr::ConstInt(0, _)), Some(y)) => y,
                (Some(x), Some(ScalarExpr::ConstInt(0, _))) => x,
                (Some(x), Some(y)) => ScalarExpr::Add(Box::new(x), Box::new(y)),
                _ => divided(off, size),
            },
            _ => divided(off, size),
        })
    }

    /// The element size of a pointer that goes into, or came out of, a pointer array of `elem`.
    fn array_step(&self, p: &PtrVal, elem: E, at: Node<'_>) -> R<i64> {
        if p.pointee != elem || p.lanes != 1 || p.strukt.is_some() {
            return self.not_yet(
                at,
                format!("a pointer from an array of `{elem:?}*` used at another pointee type"),
            );
        }
        match byte_size(elem) {
            Some(s) => Ok(s),
            None => self.not_yet(at, format!("a pointer to {elem:?} (no whole-byte size)")),
        }
    }

    fn new_pointer_local(&mut self, elem: E) -> u32 {
        self.locals
            .push(LocalDecl::pointer(elem, MemorySpace::Generic));
        u32::try_from(self.locals.len() - 1).unwrap_or(u32::MAX)
    }

    /// A pointer converted to the integer type `to`: the address of its base element zero plus its byte offset. `None` when
    /// `v` is not a pointer expression.
    pub(super) fn pointer_to_integer(
        &mut self,
        v: Node<'_>,
        to: E,
        at: Node<'_>,
    ) -> R<Option<(ScalarExpr, E)>> {
        if unpopped::types::int_range(to).is_none() {
            return Ok(None);
        }
        let Some(p) = self.ptr_expr(v)? else {
            return Ok(None);
        };
        if !matches!(to, E::U64 | E::I64) {
            return self.not_yet(at, "a pointer converted to an integer of less than 64 bits");
        }
        let from = match p.base {
            PBase::Loaded(l) => l,
            PBase::Buffer(b) => {
                let elem = self.buffer_element_type(b, at)?;
                self.base_pointer(elem, PtrBase::Buffer(b))
            }
            PBase::Alloc(a) => {
                let Some(elem) = self.allocs.get(a as usize).map(|d| d.elem) else {
                    return Err(self.invalid("a pointer into an unknown allocation"));
                };
                self.base_pointer(elem, PtrBase::Alloc(a))
            }
        };
        let local = self.new_local(E::U64);
        self.hoisted.push(Stmt::PtrToInt { local, from });
        let off = self.convert(p.off, E::I64, E::U64, at)?;
        let address = ScalarExpr::Add(Box::new(ScalarExpr::Local(local)), Box::new(off));
        Ok(Some((self.convert(address, E::U64, to, at)?, to)))
    }

    fn buffer_element_type(&self, buffer: u32, at: Node<'_>) -> R<E> {
        match self.params.get(buffer as usize).map(|p| &p.kind) {
            Some(unpopped::kernel::ParamKind::Buffer { elem, .. })
                if byte_size(*elem).is_some() =>
            {
                Ok(*elem)
            }
            _ => self.not_yet(at, "the address of a buffer with no whole-byte element"),
        }
    }

    /// A pointer local at element zero of `base`.
    fn base_pointer(&mut self, elem: E, base: PtrBase) -> u32 {
        let local = self.new_pointer_local(elem);
        self.hoisted.push(Stmt::SetPtr {
            local,
            value: PtrExpr::Base {
                base,
                index: ScalarExpr::ConstInt(0, E::I64),
            },
        });
        local
    }

    /// `(T*)x` of a 64-bit integer: the pointer the address names. `None` when `v` is not a 64-bit integer.
    pub(super) fn integer_to_pointer(&mut self, v: Node<'_>, elem: E) -> R<Option<PtrVal>> {
        if byte_size(elem).is_none() {
            return self.not_yet(v, "an integer converted to a pointer to a sub-byte type");
        }
        let (value, from) = self.expr(v)?;
        if !matches!(from, E::U64 | E::I64) {
            return Ok(None);
        }
        let value = self.convert(value, from, E::U64, v)?;
        let local = self.new_pointer_local(elem);
        self.hoisted.push(Stmt::SetPtr {
            local,
            value: PtrExpr::FromInt { value },
        });
        Ok(Some(PtrVal {
            base: PBase::Loaded(local),
            pointee: elem,
            boolean: false,
            lanes: 1,
            off: ScalarExpr::ConstInt(0, E::I64),
            strukt: None,
        }))
    }

    /// `T* a[N];`, with an optional `= { p, q }`.
    pub(super) fn pointer_array_declarator(
        &mut self,
        d: Node<'_>,
        (elem, lanes): (E, u8),
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let (decl, init) = match d.kind() {
            "init_declarator" => (
                d.child_by_field_name("declarator"),
                d.child_by_field_name("value"),
            ),
            _ => (Some(d), None),
        };
        let Some(array) = decl.and_then(|i| i.child_by_field_name("declarator")) else {
            return self.not_yet(d, "a pointer array declarator of an unexpected shape");
        };
        if lanes != 1 || byte_size(elem).is_none() {
            return self.not_yet(d, "an array of pointers to a vector or a sub-byte type");
        }
        let (id, dims) = self.array_shape(array, "a pointer array")?;
        let ([len], "identifier") = (dims.as_slice(), id.kind()) else {
            return self.not_yet(d, "a pointer array that is not `T* name[N]`");
        };
        self.locals
            .push(LocalDecl::pointer_array(elem, MemorySpace::Generic, *len));
        let local = u32::try_from(self.locals.len() - 1).unwrap_or(u32::MAX);
        if self.declared_bool(d) {
            self.bools.pointer_arrays.insert(local);
        }
        let name = text(id, self.src).to_string();
        self.scopes
            .last_mut()
            .expect("a scope is open")
            .insert(name, Sym::PtrArray(local, elem));
        match init {
            Some(list) => self.pointer_array_initialiser(list, (local, elem, *len), out),
            None => Ok(()),
        }
    }

    fn pointer_array_initialiser(
        &mut self,
        list: Node<'_>,
        (array, elem, len): (u32, E, u32),
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let mut c = list.walk();
        let values: Vec<_> = list
            .named_children(&mut c)
            .filter(|v| v.kind() != "comment")
            .collect();
        if list.kind() != "initializer_list" || values.len() > len as usize {
            return self.not_yet(list, "a pointer array initialiser of an unexpected shape");
        }
        for (i, v) in values.into_iter().enumerate() {
            let p = self.stored_pointer(v)?;
            let index = ScalarExpr::ConstInt(i as i128, E::I32);
            self.store_pointer(p, (array, elem), index, v, out)?;
        }
        Ok(())
    }

    /// `(array local, element type, index)` when `n` is `a[i]` of a pointer array.
    fn pointer_array_element(&mut self, n: Node<'_>) -> R<Option<(u32, E, ScalarExpr)>> {
        let (Some(arg), Some(idx)) = (
            n.child_by_field_name("argument"),
            n.child_by_field_name("indices"),
        ) else {
            return Ok(None);
        };
        if arg.kind() != "identifier" {
            return Ok(None);
        }
        let Some(Sym::PtrArray(array, elem)) = self.lookup(text(arg, self.src)) else {
            return Ok(None);
        };
        let (Some(one), 1) = (idx.named_child(0), idx.named_child_count()) else {
            return self.not_yet(idx, "an index with other than one subscript");
        };
        let (index, it) = self.expr(one)?;
        if unpopped::types::int_range(it).is_none() {
            return self.outside(one, "a floating-point index");
        }
        Ok(Some((array, elem, index)))
    }

    /// The pointer read from `a[i]`, held in a pointer local of its own, so a later store to `a[i]` does not change it.
    pub(super) fn loaded_pointer(&mut self, n: Node<'_>) -> R<Option<PtrVal>> {
        let Some((array, elem, index)) = self.pointer_array_element(n)? else {
            return Ok(None);
        };
        let local = self.new_pointer_local(elem);
        self.hoisted.push(Stmt::SetPtr {
            local,
            value: PtrExpr::Element { array, index },
        });
        Ok(Some(PtrVal {
            base: PBase::Loaded(local),
            pointee: elem,
            boolean: self.bools.pointer_arrays.contains(&array),
            lanes: 1,
            off: ScalarExpr::ConstInt(0, E::I64),
            strukt: None,
        }))
    }

    /// The place at byte offset `off` of the pointer read from an array into `local`.
    pub(super) fn loaded_place(
        &mut self,
        local: u32,
        p: &PtrVal,
        off: &ScalarExpr,
        at: Node<'_>,
    ) -> R<Place> {
        let elem = self.locals.get(local as usize).map(|l| l.elem);
        let Some(elem) = elem else {
            return Err(self.invalid("a loaded pointer without a local"));
        };
        // a BYTE pointer (`void*`, `char*`) cast to another pointee type (a `void*` field read as `float`); any other pointer keeps
        // its own pointee type: a typed read at the byte offset as written, never
        // masked, rounded or aligned (`Place::PtrBytes`, which only a `Load` takes)
        if elem == E::U8
            && p.pointee != elem
            && p.lanes == 1
            && p.strukt.is_none()
            && byte_size(p.pointee).is_some()
        {
            return Ok(Place::PtrBytes {
                local,
                byte_offset: off.clone(),
                elem: p.pointee,
            });
        }
        let size = self.array_step(p, elem, at)?;
        let Some(offset) = self.elements(off, size) else {
            return self.not_yet(at, "a pointer from an array moved by part of an element");
        };
        Ok(Place::Ptr { local, offset })
    }

    /// Set a fresh pointer local of `elem` to `value` and store it at `index` of the pointer array `array`.
    fn set_and_store(
        &mut self,
        elem: E,
        value: PtrExpr,
        slot: (u32, ScalarExpr),
        out: &mut Vec<Stmt>,
    ) {
        let from = self.new_pointer_local(elem);
        self.flush(out);
        out.push(Stmt::SetPtr { local: from, value });
        out.push(Stmt::StorePtr {
            array: slot.0,
            index: slot.1,
            from,
        });
    }

    fn stored_pointer(&mut self, v: Node<'_>) -> R<PtrVal> {
        match self.ptr_expr(v)? {
            Some(p) => Ok(p),
            None => self.not_yet(v, "a value stored in a pointer array that is not a pointer"),
        }
    }

    /// `a[i] = p;`; `false` when `lhs` is not an element of a pointer array.
    pub(super) fn assign_pointer_element(
        &mut self,
        lhs: Node<'_>,
        op: &str,
        rhs: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<bool> {
        let is_element = lhs
            .child_by_field_name("argument")
            .filter(|a| a.kind() == "identifier")
            .is_some_and(|a| matches!(self.lookup(text(a, self.src)), Some(Sym::PtrArray(..))));
        if lhs.kind() != "subscript_expression" || !is_element {
            return Ok(false);
        }
        if !op.is_empty() {
            return self.not_yet(lhs, "a pointer array element moved in place");
        }
        // C++17: the right side first
        let p = self.stored_pointer(rhs)?;
        let Some((array, elem, index)) = self.pointer_array_element(lhs)? else {
            return Ok(false);
        };
        self.store_pointer(p, (array, elem), index, rhs, out)?;
        Ok(true)
    }

    /// A pointer into a base of another element type stored in an array: only a byte region viewed as `T` has a form.
    fn store_byte_view_pointer(
        &mut self,
        p: PtrVal,
        slot: ArraySlot,
        (base_elem, at): (Option<E>, Node<'_>),
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let ArraySlot { array, elem, index } = slot;
        // a byte region viewed as `T` is a typed view; a base of any other element type has no such form
        let base = match (p.base, base_elem) {
            (PBase::Buffer(b), Some(E::U8 | E::I8)) => PtrBase::Buffer(b),
            (PBase::Alloc(a), Some(E::U8 | E::I8)) => PtrBase::Alloc(a),
            _ => {
                return self.not_yet(
                    at,
                    "a pointer stored in an array whose base has another element type (not a byte region viewed as `T`)",
                );
            }
        };
        // the byte offset is passed as written: nothing here rounds or masks it, and one that is not a whole `T` traps
        // when the view is set
        let value = PtrExpr::ByteView {
            base,
            byte_offset: p.off.clone(),
        };
        self.set_and_store(elem, value, (array, index), out);
        Ok(())
    }

    fn store_pointer(
        &mut self,
        p: PtrVal,
        (array, elem): (u32, E),
        index: ScalarExpr,
        at: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let size = self.array_step(&p, elem, at)?;
        let base_elem = match p.base {
            PBase::Buffer(b) => self.buffer_element_type(b, at).ok(),
            PBase::Alloc(a) => self.allocs.get(a as usize).map(|d| d.elem),
            PBase::Loaded(_) => None,
        };
        if base_elem.is_some_and(|e| e != p.pointee) {
            let slot = ArraySlot { array, elem, index };
            return self.store_byte_view_pointer(p, slot, (base_elem, at), out);
        }
        let Some(by) = self.elements(&p.off, size) else {
            return self.not_yet(
                at,
                "a pointer stored in an array whose offset is not known to be whole elements",
            );
        };
        let value = match p.base {
            PBase::Buffer(b) => Some(PtrExpr::Base {
                base: PtrBase::Buffer(b),
                index: by,
            }),
            PBase::Alloc(a) => Some(PtrExpr::Base {
                base: PtrBase::Alloc(a),
                index: by,
            }),
            PBase::Loaded(from) if matches!(by, ScalarExpr::ConstInt(0, _)) => {
                self.flush(out);
                out.push(Stmt::StorePtr { array, index, from });
                return Ok(());
            }
            PBase::Loaded(from) => Some(PtrExpr::Offset { from, by }),
        };
        let from = self.new_pointer_local(elem);
        self.flush(out);
        if let Some(value) = value {
            out.push(Stmt::SetPtr { local: from, value });
        }
        out.push(Stmt::StorePtr { array, index, from });
        Ok(())
    }
}

/// `off / size` in `I64`.
fn divided(off: &ScalarExpr, size: i64) -> ScalarExpr {
    ScalarExpr::Div(
        Box::new(off.clone()),
        Box::new(ScalarExpr::ConstInt(i128::from(size), E::I64)),
    )
}
