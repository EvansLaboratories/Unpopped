// SPDX-License-Identifier: MIT OR Apache-2.0
//! Struct values of the walker: initialisation, cloning, declaration and copy (split out of `structs.rs`, ROADMAP U39 slice C2).

use super::structs::{FieldDef, StructInst};
use super::*;
use std::rc::Rc;

impl<'s, 't> Walker<'s, 't> {
    pub(super) fn init_field(
        &mut self,
        f: &FieldDef,
        path: &str,
        e: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<Sym> {
        if f.pointer {
            let Some(mut p) = self.ptr_expr(e)? else {
                return self.not_yet(e, format!("the pointer field `{path}` initialised from something that is not a pointer expression"));
            };
            let want = match self.ctype(&f.ty) {
                Ok(t) => t,
                Err(why) => return self.not_yet(e, format!("the pointer field `{path}`: {why}")),
            };
            if p.pointee != want {
                return self.not_yet(e, format!("the pointer field `{path}` of type {want:?}* initialised from a {:?}* (cast it)", p.pointee));
            }
            out.append(&mut self.hoisted);
            p.off = self.pin_offset(p.off, out);
            return Ok(Sym::Pointer(p));
        }
        if self.is_struct(&f.ty) && f.array.is_none() {
            if e.kind() == "initializer_list" {
                return Ok(Sym::Struct(self.struct_init(&f.ty, path, e, out)?));
            }
            let from = self.struct_value(e, &f.ty, out)?;
            return Ok(Sym::Struct(self.clone_struct(&from, path, e, out)?));
        }
        if f.array.is_some()
            && f.more.is_empty()
            && f.unsupported.is_none()
            && e.kind() == "initializer_list"
        {
            return self.init_array_field(f, path, e, out);
        }
        let (Ok(t), None, None) = (self.ctype(&f.ty), &f.array, &f.unsupported) else {
            return self.not_yet(e, format!("the field `{path}`: only scalar, pointer and struct fields take a brace element"));
        };
        let (v, vt) = self.expr(e)?;
        let boolean = self.is_bool_name(&f.ty);
        let v = self.convert_c(v, (vt, t), boolean, e)?;
        out.append(&mut self.hoisted);
        let local = self.new_local(t);
        if boolean {
            self.bools.locals.insert(local);
        }
        out.push(Stmt::Let { local, init: v });
        Ok(Sym::Scalar(local, t, Fixed::No))
    }

    /// `{ e0, e1 }` for an array field: the zero-filled array, then each element given.
    fn init_array_field(
        &mut self,
        f: &FieldDef,
        path: &str,
        list: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<Sym> {
        let made = self.new_field(f, path, list, out)?;
        let Sym::Alloc(alloc, elem) = made else {
            return self.not_yet(
                list,
                format!("a brace list for the array field `{path}` of this element type"),
            );
        };
        let Extent::Static(n) = self.allocs[alloc as usize].extent else {
            return Err(self.invalid("a struct array field with a dynamic size"));
        };
        let mut c = list.walk();
        let elems: Vec<_> = list.named_children(&mut c).collect();
        if elems.len() > n as usize {
            return self.not_yet(list, format!("more elements than `{path}` holds"));
        }
        let boolean = self.bools.allocs.contains(&alloc);
        for (i, e) in elems.into_iter().enumerate() {
            let (v, vt) = self.expr(e)?;
            let value = self.convert_c(v, (vt, elem), boolean, e)?;
            self.flush(out);
            out.push(Stmt::Store {
                place: Place::Alloc {
                    alloc,
                    index: ScalarExpr::ConstInt(i as i128, E::I32),
                },
                value,
            });
        }
        Ok(made)
    }

    /// A struct array field copied into a fresh private allocation of the same static size.
    pub(super) fn clone_array_field(
        &mut self,
        (a, e): (u32, E),
        path: String,
        out: &mut Vec<Stmt>,
    ) -> R<Sym> {
        let Extent::Static(n) = self.allocs[a as usize].extent else {
            return Err(self.invalid("a struct array field with a dynamic size"));
        };
        self.allocs.push(AllocDecl::new(
            path,
            MemorySpace::Private,
            e,
            Extent::Static(n),
        ));
        let alloc = u32::try_from(self.allocs.len() - 1).unwrap_or(u32::MAX);
        if self.bools.allocs.contains(&a) {
            self.bools.allocs.insert(alloc);
        }
        if let Some(dims) = self.alloc_dims.get(&a).cloned() {
            self.alloc_dims.insert(alloc, dims);
        }
        self.copy_array(alloc, a, e, out)?;
        Ok(Sym::Alloc(alloc, e))
    }

    /// A fresh instance holding `src`'s values: scalars copied into new locals, arrays copied into new allocations, nested
    /// structs cloned, pointers shared (a pointer value is immutable).
    pub(super) fn clone_struct(
        &mut self,
        src: &StructInst,
        label: &str,
        at: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<Rc<StructInst>> {
        let mut fields = Vec::new();
        for (name, s) in &src.fields {
            let path = format!("{label}.{name}");
            let copy = match s {
                Sym::Scalar(l, t, _) => {
                    let local = self.new_local(*t);
                    if self.bools.locals.contains(l) {
                        self.bools.locals.insert(local);
                    }
                    out.push(Stmt::Let {
                        local,
                        init: ScalarExpr::Local(*l),
                    });
                    Sym::Scalar(local, *t, Fixed::No)
                }
                Sym::Alloc(a, e) => self.clone_array_field((*a, *e), path, out)?,
                Sym::Struct(inner) => Sym::Struct(self.clone_struct(inner, &path, at, out)?),
                Sym::Pointer(p)
                    if p.lanes > 1 && matches!(p.base, super::pointer::PBase::Alloc(_)) =>
                {
                    return self.not_yet(
                        at,
                        format!(
                            "the field `{path}`, an array of vectors, copied (copy its elements)"
                        ),
                    );
                }
                Sym::Pointer(p) => Sym::Pointer(p.clone()),
                // a struct parameter's array is a row of immutable locals (an element is never assigned): the copy shares them
                Sym::ParamArray(ls, e) => Sym::ParamArray(ls.clone(), *e),
                _ => {
                    return self.not_yet(at, format!("the field `{path}`, which cannot be copied"));
                }
            };
            fields.push((name.clone(), copy));
        }
        Ok(Rc::new(StructInst {
            sname: src.sname.clone(),
            fields,
        }))
    }

    /// `S name;`, `S name = other;`, `S a, b;`: instances, copied from another struct value when initialised.
    /// `const S& view = t;` / `S& view = t;`: another name for the instance `t` (the struct's fields are locals and allocations,
    /// so the name shares them). Only a name or a member that is itself an instance; anything else declines.
    fn struct_reference(&mut self, r: Node<'_>, value: Option<Node<'_>>) -> R<()> {
        let id = r.named_child(0).filter(|i| i.kind() == "identifier");
        let (Some(id), Some(v)) = (id, value) else {
            return self.not_yet(r, "a struct reference without a name or an initialiser");
        };
        let target = match v.kind() {
            "identifier" => self.lookup(text(v, self.src)),
            "field_expression" => self.resolve_member(v)?,
            _ => None,
        };
        let Some(Sym::Struct(inst)) = target else {
            return self.not_yet(
                v,
                "a struct reference to something that is not a struct instance in scope",
            );
        };
        self.scopes
            .last_mut()
            .expect("a scope is open")
            .insert(text(id, self.src).to_string(), Sym::Struct(inst));
        Ok(())
    }

    pub(super) fn struct_declaration(
        &mut self,
        n: Node<'_>,
        sname: &str,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let mut c = n.walk();
        let decls: Vec<_> = n.children_by_field_name("declarator", &mut c).collect();
        for d in decls {
            self.struct_declarator(sname, d, out)?;
        }
        Ok(())
    }

    /// One declarator of a struct declaration: an array, a pointer, a reference, or a plain name with its initialiser.
    fn struct_declarator(&mut self, sname: &str, d: Node<'_>, out: &mut Vec<Stmt>) -> R<()> {
        let (id, value) = match d.kind() {
            "init_declarator" => (
                d.child_by_field_name("declarator"),
                d.child_by_field_name("value"),
            ),
            _ => (Some(d), None),
        };
        if let Some(a) = id.filter(|i| i.kind() == "array_declarator" && value.is_none()) {
            return self.struct_array_declaration(sname, a, out);
        }
        if let Some(pd) = id.filter(|i| i.kind() == "pointer_declarator") {
            return self.struct_pointer_local(sname, pd, value, out);
        }
        if let Some(r) = id
            .filter(|i| i.kind() == "reference_declarator")
            .map(|r| self.struct_reference(r, value))
        {
            return r;
        }
        let Some(id) = id.filter(|i| i.kind() == "identifier") else {
            return self.not_yet(d, "a struct declarator that is not a plain name");
        };
        let name = text(id, self.src).to_string();
        let inst = match value {
            None => self.new_struct(sname, &name, d, out)?,
            Some(v) if v.kind() == "initializer_list" => self.struct_init(sname, &name, v, out)?,
            Some(v) => {
                let from = self.struct_value(v, sname, out)?;
                self.clone_struct(&from, &name, v, out)?
            }
        };
        self.scopes
            .last_mut()
            .expect("a scope is open")
            .insert(name, Sym::Struct(inst));
        Ok(())
    }

    /// The struct a value expression names (a struct local, parameter or member), which must be of type `sname`.
    pub(super) fn struct_value(
        &mut self,
        v: Node<'_>,
        sname: &str,
        out: &mut Vec<Stmt>,
    ) -> R<Rc<StructInst>> {
        if v.kind() == "call_expression" {
            return self.struct_call_value(v, sname, out);
        }
        if let Some(read) = self.layout_struct_read(v, sname, out)? {
            return Ok(read);
        }
        self.struct_local_value(v, sname)
    }

    /// [`Self::struct_value`] for a value that must already be an instance (a reference binds to it, so a copy read out of a
    /// layout would lose the writes).
    pub(super) fn struct_local_value(&mut self, v: Node<'_>, sname: &str) -> R<Rc<StructInst>> {
        let sym = match v.kind() {
            "identifier" => self.lookup(text(v, self.src)),
            "field_expression" => self.resolve_member(v)?,
            _ => None,
        };
        match sym {
            Some(Sym::Struct(i)) if self.shape_of(&i) == self.shape_named(sname) => Ok(i),
            _ => self.not_yet(v, format!("a value of struct `{sname}` that is not a struct local, parameter or member of that type")),
        }
    }

    /// The names of an instance's fields (a cheap structural type check between instance and definition).
    pub(super) fn shape_of(&self, i: &StructInst) -> Vec<String> {
        i.fields.iter().map(|(n, _)| n.clone()).collect()
    }

    pub(super) fn shape_named(&self, sname: &str) -> Vec<String> {
        self.structs
            .get(sname)
            .map_or_else(Vec::new, |d| d.iter().map(|f| f.name.clone()).collect())
    }

    /// `dst = src` field by field: scalars assigned, arrays copied element by element, nested structs recursively.
    pub(super) fn copy_struct(
        &mut self,
        dst: &StructInst,
        src: &StructInst,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        for ((_, d), (_, s)) in dst.fields.iter().zip(&src.fields) {
            match (d, s) {
                (Sym::Scalar(dl, ..), Sym::Scalar(sl, ..)) => {
                    out.push(Stmt::Assign {
                        local: *dl,
                        value: ScalarExpr::Local(*sl),
                    });
                }
                (Sym::Alloc(da, e), Sym::Alloc(sa, _)) => self.copy_array(*da, *sa, *e, out)?,
                (Sym::Struct(di), Sym::Struct(si)) => self.copy_struct(di, si, out)?,
                _ => return Err(self.invalid("a struct copy between instances of different shape")),
            }
        }
        Ok(())
    }

    pub(super) fn copy_array(&mut self, dst: u32, src: u32, elem: E, out: &mut Vec<Stmt>) -> R<()> {
        let Extent::Static(len) = self.allocs[src as usize].extent else {
            return Err(self.invalid("a struct array field with a dynamic size"));
        };
        for k in 0..len {
            let at = |alloc| Place::Alloc {
                alloc,
                index: ScalarExpr::ConstInt(i128::from(k), E::I32),
            };
            let tmp = self.new_local(elem);
            out.push(Stmt::Load {
                local: tmp,
                place: at(src),
            });
            out.push(Stmt::Store {
                place: at(dst),
                value: ScalarExpr::Local(tmp),
            });
        }
        Ok(())
    }
}
