// SPDX-License-Identifier: MIT OR Apache-2.0
//! A local array of structs `S a[N]` (ROADMAP U19): one `Private` allocation per field, `N` elements (`N * M` for a field
//! `T f[M]`). `a[i].f` is element `i` of the field's allocation. An element is reached through its fields, or bound to an `S&`
//! parameter of an inlined function; a pointer or reference to one elsewhere, a copy of one, and `__shared__` decline.

use super::structs::{FieldDef, StructInst, array_extent};
use super::*;
use std::rc::Rc;

/// The allocations of one `S a[N]`: per field its name, allocation, element type and extent (`None` for a scalar field).
pub(super) struct StructArray {
    sname: String,
    fields: Vec<(String, u32, E, Option<u32>)>,
}

impl<'s, 't> Walker<'s, 't> {
    /// `S a[N];`, `d` being the array declarator.
    pub(super) fn struct_array_declaration(
        &mut self,
        sname: &str,
        d: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let id = d
            .child_by_field_name("declarator")
            .filter(|i| i.kind() == "identifier");
        let size = d
            .child_by_field_name("size")
            .and_then(|s| array_extent(s, self.src));
        let (Some(id), Some(size)) = (id, size) else {
            return self.not_yet(d, "an array of structs that is not `S name[N]`");
        };
        if self.launch.is_none() {
            return self.not_yet(
                d,
                "an array of structs without a launch (use `lift_kernel_launched`)",
            );
        }
        let name = text(id, self.src).to_string();
        let len = self.arr_count(&size, d)?;
        let Some(defs) = self.structs.get(sname).cloned() else {
            return self.not_yet(d, format!("the struct `{sname}`"));
        };
        let mut fields = Vec::new();
        for f in defs {
            fields.push(self.struct_array_field(&name, f, len, d, out)?);
        }
        let array = Rc::new(StructArray {
            sname: sname.to_string(),
            fields,
        });
        self.scopes
            .last_mut()
            .expect("a scope is open")
            .insert(name, Sym::StructArray(array));
        Ok(())
    }

    /// The allocation of one field of the array `name` of `len` structs.
    fn struct_array_field(
        &mut self,
        name: &str,
        f: FieldDef,
        len: u32,
        at: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<(String, u32, E, Option<u32>)> {
        let path = format!("{name}.{}", f.name);
        let plain = !f.pointer && f.unsupported.is_none() && f.more.is_empty();
        let Some(e) = self.ctype(&f.ty).ok().filter(|_| plain) else {
            return self.not_yet(at, format!("the field `{path}` of an array of structs: only scalars and one-dimensional arrays of scalars"));
        };
        let width = match &f.array {
            Some(m) => Some(self.arr_count(m, at)?),
            None => None,
        };
        let alloc = self.struct_field_alloc(&path, e, (len, width), at, out)?;
        if self.is_bool_name(&f.ty) {
            self.bools.allocs.insert(alloc);
        }
        Ok((f.name, alloc, e, width))
    }

    /// The zeroed allocation of one field of `len` structs.
    fn struct_field_alloc(
        &mut self,
        path: &str,
        e: E,
        (len, width): (u32, Option<u32>),
        at: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<u32> {
        let Some(n) = len.checked_mul(width.unwrap_or(1)) else {
            return self.not_yet(at, format!("the array field `{path}`, which is too large"));
        };
        self.allocs.push(AllocDecl::new(
            path,
            MemorySpace::Private,
            e,
            Extent::Static(n),
        ));
        let alloc = u32::try_from(self.allocs.len() - 1).unwrap_or(u32::MAX);
        self.zero_fill(alloc, e, n, at, out)?;
        Ok(alloc)
    }

    /// The element `a[i]` of an array of structs, as an instance whose fields are that element's places, `i` read once into a
    /// local; `None` when `n` is not an element of one.
    pub(super) fn struct_element(&mut self, n: Node<'_>) -> R<Option<Rc<StructInst>>> {
        let (Some(arg), Some(idx)) = (
            n.child_by_field_name("argument"),
            n.child_by_field_name("indices"),
        ) else {
            return Ok(None);
        };
        let Some(Sym::StructArray(array)) = Some(arg)
            .filter(|a| a.kind() == "identifier")
            .and_then(|a| self.lookup(text(a, self.src)))
        else {
            return Ok(None);
        };
        let one = idx.named_child(0).filter(|_| idx.named_child_count() == 1);
        let Some(one) = one.filter(|i| !self.has_effects(*i)) else {
            return self.not_yet(
                idx,
                "an index of an array of structs that is not one expression without side effects",
            );
        };
        let index = self.pinned_index(one)?;
        let fields = array
            .fields
            .iter()
            .map(|(name, alloc, e, width)| (name.clone(), element_field(*alloc, *e, *width, index)))
            .collect();
        Ok(Some(Rc::new(StructInst {
            sname: array.sname.clone(),
            fields,
        })))
    }

    /// The local holding the index `i` as `I64`.
    fn pinned_index(&mut self, i: Node<'_>) -> R<u32> {
        let (ie, it) = self.expr(i)?;
        if int_range(it).is_none() {
            return self.outside(i, "a floating-point index");
        }
        let init = self.convert(ie, it, E::I64, i)?;
        let local = self.new_local(E::I64);
        self.hoisted.push(Stmt::Let { local, init });
        Ok(local)
    }
}

/// One field of element `index`: its element of the field's allocation, or its row of `width` elements.
fn element_field(alloc: u32, e: E, width: Option<u32>, index: u32) -> Sym {
    let index = ScalarExpr::Local(index);
    match width {
        None => Sym::Element(Rc::new(Place::Alloc { alloc, index }), e),
        Some(m) => {
            let width = ScalarExpr::ConstInt(i128::from(m), E::I64);
            let base = ScalarExpr::Mul(Box::new(index), Box::new(width));
            Sym::Row(alloc, e, Box::new(base))
        }
    }
}
