// SPDX-License-Identifier: MIT OR Apache-2.0
//! Struct parameters of the walker: by-value struct and array parameters, member resolution and assignment (split out of `structs.rs`, ROADMAP U39 slice C2).

use super::structs::{ArrSize, MAX_PARAM_ARRAY, StructInst, index_ladder};
use super::*;
use std::rc::Rc;
use unpopped::exec::MemorySpace;
use unpopped::kernel::{BufferRole, LocalDecl, StructField};

impl<'s, 't> Walker<'s, 't> {
    /// `a.b.c`: the member a field-access chain names, if its root is a struct instance (`None` otherwise, so `threadIdx.x`
    /// and a vector member fall through to their own handling).
    pub(super) fn resolve_member(&mut self, n: Node<'_>) -> R<Option<Sym>> {
        let (Some(a), Some(f)) = (
            n.child_by_field_name("argument"),
            n.child_by_field_name("field"),
        ) else {
            return Ok(None);
        };
        let base = match a.kind() {
            "identifier" => self.lookup(text(a, self.src)),
            "field_expression" => self.resolve_member(a)?,
            "subscript_expression" => self.struct_element(a)?.map(Sym::Struct),
            _ => None,
        };
        let Some(Sym::Struct(inst)) = base else {
            return Ok(None);
        };
        let name = text(f, self.src);
        match inst.fields.iter().find(|(n, _)| n == name) {
            Some((_, s)) => Ok(Some(s.clone())),
            None => self.not_yet(
                f,
                format!("the member `{name}`, which the struct does not have"),
            ),
        }
    }

    /// A struct-typed kernel parameter: one `ParamKind::Struct` over the flattened scalar fields, bound as a struct instance
    /// whose fields cannot be assigned.
    pub(super) fn bind_struct_param(&mut self, pname: &str, sname: &str, at: Node<'_>) -> R<Sym> {
        let mut flat = Vec::new();
        let inst = self.param_struct(sname, pname, at, &mut flat)?;
        self.params.push(Param::structure(pname.to_string(), flat));
        Ok(Sym::Struct(inst))
    }

    pub(super) fn param_struct(
        &mut self,
        sname: &str,
        label: &str,
        at: Node<'_>,
        flat: &mut Vec<StructField>,
    ) -> R<Rc<StructInst>> {
        let Some(defs) = self.structs.get(sname).cloned() else {
            return self.not_yet(at, format!("the struct `{sname}`"));
        };
        let mut fields = Vec::new();
        for f in defs {
            let path = format!("{label}.{}", f.name);
            // a `Q* q` field is a pointer, not a nested `Q` by value (it falls through to the decline below)
            let sym = if self.is_struct(&f.ty) && f.array.is_none() && !f.pointer {
                Sym::Struct(self.param_struct(&f.ty, &path, at, flat)?)
            } else if let (Ok(e), None, None, false) =
                (self.ctype(&f.ty), &f.array, &f.unsupported, f.pointer)
            {
                let local = self.new_local(e);
                flat.push(StructField::new(path, e, local));
                Sym::Scalar(local, e, Fixed::Param)
            } else if let (Ok(e), Some(size), None, false) =
                (self.ctype(&f.ty), &f.array, &f.unsupported, f.pointer)
                && f.more.is_empty()
            {
                self.param_array(&path, e, size, at, flat)?
            } else if f.pointer
                && f.ty.trim() == "void"
                && f.array.is_none()
                && f.unsupported.is_none()
            {
                // a `void*` field is an untyped byte pointer, as a `void*` kernel parameter is a byte buffer: the launch binds it to a
                // byte buffer and a byte offset, and the kernel reads it through a cast
                self.param_pointer(&path, E::U8, f.read_only, flat)
            } else if let (Ok(e), None, None, true, false) = (
                self.ctype(&f.ty),
                &f.array,
                &f.unsupported,
                f.pointer,
                self.is_bool_name(&f.ty),
            ) {
                self.param_pointer(&path, e, f.read_only, flat)
            } else {
                return self.not_yet(at, format!("the field `{path}` of a struct parameter: only scalar fields, arrays of scalars and nested structs of them, and pointers to scalars, are allowed"));
            };
            fields.push((f.name, sym));
        }
        Ok(Rc::new(StructInst {
            sname: sname.to_string(),
            fields,
        }))
    }

    /// A pointer field `T* path` of a struct parameter: a pointer local in the stated `Global` space, which the launch binds to a named
    /// buffer and an element offset (`KernelArg::Ptr`). `const T*` is read-only, any other pointer read-write; the launch must name a buffer that allows that.
    fn param_pointer(
        &mut self,
        path: &str,
        e: E,
        read_only: bool,
        flat: &mut Vec<StructField>,
    ) -> Sym {
        let role = if read_only {
            BufferRole::Read
        } else {
            BufferRole::ReadWrite
        };
        self.locals.push(LocalDecl::pointer(e, MemorySpace::Global));
        let local = u32::try_from(self.locals.len() - 1).unwrap_or(u32::MAX);
        flat.push(StructField::pointer(
            path,
            e,
            (MemorySpace::Global, role),
            local,
        ));
        Sym::Pointer(super::pointer::PtrVal {
            base: super::pointer::PBase::Loaded(local),
            pointee: e,
            boolean: false,
            lanes: 1,
            off: ScalarExpr::ConstInt(0, E::I64),
            strukt: None,
        })
    }

    /// An array field of a struct parameter, **flattened** to `n` scalar fields `path[0]` .. `path[n-1]` (option A of
    /// `docs/options-u23b-struct-array-fields.md`: no IR change). The flattened fields lie consecutively with the element's
    /// alignment, which is the C layout of the array byte for byte. An array larger than [`MAX_PARAM_ARRAY`] declines.
    pub(super) fn param_array(
        &mut self,
        path: &str,
        e: E,
        size: &ArrSize,
        at: Node<'_>,
        flat: &mut Vec<StructField>,
    ) -> R<Sym> {
        let n = self.arr_count(size, at)?;
        if n > MAX_PARAM_ARRAY {
            return self.not_yet(
                at,
                format!(
                    "the array field `{path}` of {n} elements in a struct parameter (at most {MAX_PARAM_ARRAY} are flattened)"
                ),
            );
        }
        let mut locals = Vec::new();
        for k in 0..n {
            let local = self.new_local(e);
            flat.push(StructField::new(format!("{path}[{k}]"), e, local));
            locals.push(local);
        }
        Ok(Sym::ParamArray(locals, e))
    }

    /// `p.v[i]` of a struct parameter's array field: the element as an expression. A constant index is the element itself; a
    /// runtime index is `Select(i == 0, v0, Select(i == 1, v1, ... 0))`. **An index outside `0..n` reads `0`** (C leaves it
    /// undefined; a total result is the same refinement the integer rules make, `docs/int-div-shift-semantics.md`), and a
    /// negative index of an unsigned type is a huge one, so also `0`. `None` when `n` is not such an array.
    pub(super) fn param_array_read(&mut self, n: Node<'_>) -> R<Option<(ScalarExpr, E)>> {
        let (Some(arg), Some(idx)) = (
            n.child_by_field_name("argument"),
            n.child_by_field_name("indices"),
        ) else {
            return Ok(None);
        };
        // a field of an element of an array of structs is not a parameter's array, and resolving it here would read its index twice
        if arg.kind() != "field_expression" || is_element_field(arg) {
            return Ok(None);
        }
        let Some(Sym::ParamArray(locals, e)) = self.resolve_member(arg)? else {
            return Ok(None);
        };
        let Some(i) = idx.named_child(0).filter(|_| idx.named_child_count() == 1) else {
            return self.not_yet(idx, "an index with other than one subscript");
        };
        let (ie, it) = self.expr(i)?;
        if super::int_range(it).is_none() {
            return self.outside(i, "a floating-point index");
        }
        let zero = if super::int_range(e).is_some() {
            ScalarExpr::ConstInt(0, e)
        } else {
            self.convert(ScalarExpr::Const(0.0), self.compute, e, n)?
        };
        if let Some(k) = super::globals::fold(&ie) {
            let at = usize::try_from(k).ok().and_then(|k| locals.get(k));
            return Ok(Some((at.map_or(zero, |l| ScalarExpr::Local(*l)), e)));
        }
        // the index is read once per rung: bind a compound one to a local first
        let ie = if matches!(ie, ScalarExpr::Local(_)) {
            ie
        } else {
            let t = self.new_local(it);
            self.hoisted.push(Stmt::Let { local: t, init: ie });
            ScalarExpr::Local(t)
        };
        let ladder = index_ladder(&ie, it, &locals, zero);
        Ok(Some((ladder, e)))
    }

    /// `s.x = e` and `s.x += e`: the member's scalar local.
    pub(super) fn assign_struct_member(
        &mut self,
        m: Sym,
        lhs: Node<'_>,
        op: &str,
        rhs: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        if let Sym::Element(place, ty) = m {
            return self.assign_struct_element(((*place).clone(), ty), lhs, op, rhs, out);
        }
        let Sym::Scalar(local, ty, fixed) = m else {
            return self.not_yet(lhs, "an assignment to a struct or array member as a whole (assign its scalar members, or an array element)");
        };
        if fixed != Fixed::No {
            return self.not_yet(lhs, "an assignment to a member of a struct parameter");
        }
        let (r, rt) = self.expr(rhs)?;
        let value = self.compound(ScalarExpr::Local(local), ty, op, (r, rt), lhs)?;
        self.flush(out);
        out.push(Stmt::Assign { local, value });
        Ok(())
    }

    /// `a[i].f = e` and `a[i].f += e`: a store, after a load for the compound form.
    fn assign_struct_element(
        &mut self,
        (place, ty): (Place, E),
        lhs: Node<'_>,
        op: &str,
        rhs: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let (r, rt) = self.expr(rhs)?;
        let old = if op.is_empty() {
            None
        } else {
            let local = self.new_local(ty);
            self.hoisted.push(Stmt::Load {
                local,
                place: place.clone(),
            });
            Some(ScalarExpr::Local(local))
        };
        let zero = self.zero_of(ty, lhs)?;
        let boolean = self.is_bool_place(&place);
        let value = self.compound_as((old.unwrap_or(zero), ty), op, (r, rt), boolean, lhs)?;
        self.flush(out);
        out.push(Stmt::Store { place, value });
        Ok(())
    }

    /// `a = b` of two struct values of one type: a field-by-field copy.
    pub(super) fn assign_struct(
        &mut self,
        dst: &StructInst,
        op: &str,
        rhs: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        if !op.is_empty() {
            return self.not_yet(rhs, "a compound assignment to a whole struct");
        }
        let sname = self
            .structs
            .iter()
            .find(|(_, d)| {
                d.iter()
                    .map(|f| f.name.as_str())
                    .eq(dst.fields.iter().map(|(n, _)| n.as_str()))
            })
            .map(|(n, _)| n.clone());
        let Some(sname) = sname else {
            return self.not_yet(rhs, "an assignment to a struct of an unknown type");
        };
        let src = self.struct_value(rhs, &sname, out)?;
        self.copy_struct(dst, &src, out)
    }
}

/// `a[i].f`: a field of a subscript.
fn is_element_field(n: Node<'_>) -> bool {
    n.child_by_field_name("argument")
        .is_some_and(|a| a.kind() == "subscript_expression")
}
