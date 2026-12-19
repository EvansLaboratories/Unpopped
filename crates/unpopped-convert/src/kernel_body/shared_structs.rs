// SPDX-License-Identifier: MIT OR Apache-2.0
//! A `__shared__` struct (ROADMAP U19): `__shared__ Tile t;` where every field of `Tile` is an array of a scalar type, as a tile
//! of shared memory is. Each array field becomes one `Shared` allocation (never zero-filled: shared memory starts undefined),
//! so every thread of the block reads and writes the same storage. A scalar field, a nested struct, a pointer field or an
//! initialiser on the declaration decline by name: a scalar field would need one shared slot per field, which no kernel here
//! has asked for.

use super::structs::{FieldDef, StructInst};
use super::*;
use std::rc::Rc;

impl<'s, 't> Walker<'s, 't> {
    /// `__shared__ S a, b;`: each name bound to an instance whose array fields are shared allocations.
    pub(super) fn shared_struct_declaration(&mut self, n: Node<'_>, sname: &str) -> R<()> {
        let mut c = n.walk();
        let decls: Vec<_> = n.children_by_field_name("declarator", &mut c).collect();
        for d in decls {
            if d.kind() != "identifier" {
                return self.not_yet(
                    d,
                    "a `__shared__` struct declarator that is not a plain name (no initialiser, array or pointer)",
                );
            }
            let name = text(d, self.src).to_string();
            let inst = self.new_shared_struct(sname, &name, d)?;
            self.scopes
                .last_mut()
                .expect("a scope is open")
                .insert(name, Sym::Struct(inst));
        }
        Ok(())
    }

    fn new_shared_struct(&mut self, sname: &str, label: &str, at: Node<'_>) -> R<Rc<StructInst>> {
        if self.launch.is_none() {
            return self.not_yet(
                at,
                "a `__shared__` struct without a launch (use `lift_kernel_launched`)",
            );
        }
        let Some(defs) = self.structs.get(sname).cloned() else {
            return self.not_yet(at, format!("the struct `{sname}`"));
        };
        let mut fields = Vec::new();
        for f in defs {
            let path = format!("{label}.{}", f.name);
            let sym = self.shared_field(&f, sname, &path, at)?;
            fields.push((f.name.clone(), sym));
        }
        Ok(Rc::new(StructInst {
            sname: sname.to_string(),
            fields,
        }))
    }

    fn shared_field(&mut self, f: &FieldDef, sname: &str, path: &str, at: Node<'_>) -> R<Sym> {
        if let Some(why) = &f.unsupported {
            return self.not_yet(at, format!("the field `{path}` of `{sname}`: {why}"));
        }
        let Some(size) = f.array.clone().filter(|_| !f.pointer) else {
            return self.not_yet(
                at,
                format!("the field `{path}` of the `__shared__` struct `{sname}`, which is not an array (only array fields are shared storage here)"),
            );
        };
        if self.is_struct(&f.ty) || super::vector_type(&f.ty).is_some() {
            return self.not_yet(
                at,
                format!("the field `{path}` of the `__shared__` struct `{sname}`, an array of a struct or vector type"),
            );
        }
        let e = match self.ctype(&f.ty) {
            Ok(e) => e,
            Err(why) => return self.not_yet(at, format!("the field `{path}`: {why}")),
        };
        let dims: Vec<u32> = std::iter::once(&size)
            .chain(&f.more)
            .map(|sz| self.arr_count(sz, at))
            .collect::<R<_>>()?;
        let Some(count) = dims.iter().try_fold(1u32, |a, d| a.checked_mul(*d)) else {
            return self.not_yet(at, format!("the array field `{path}`, which is too large"));
        };
        self.allocs.push(AllocDecl::new(
            path,
            MemorySpace::Shared,
            e,
            Extent::Static(count),
        ));
        let alloc = u32::try_from(self.allocs.len() - 1).unwrap_or(u32::MAX);
        if self.is_bool_name(&f.ty) {
            self.bools.allocs.insert(alloc);
        }
        if dims.len() > 1 {
            self.alloc_dims.insert(alloc, dims);
        }
        Ok(Sym::Alloc(alloc, e))
    }
}
