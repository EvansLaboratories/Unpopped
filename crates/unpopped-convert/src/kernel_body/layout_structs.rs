// SPDX-License-Identifier: MIT OR Apache-2.0
//! Structs read and written in place through a caller-stated layout (ROADMAP U38d, pointer-to-struct parameters). A `S* p`
//! parameter whose layout the caller gave is a byte buffer; `p[i]` is the bytes `[i*size, (i+1)*size)`. A whole struct is read
//! into a fresh instance or stored from one field by field in the layout's own field order and offsets (padding is not
//! moved); a field, or an element of an array field, is a typed byte place of its own. **The walker derives no layout**: a field
//! the layout lacks, a vector or nested field moved whole, and a compound assignment to a whole struct decline by name. A
//! buffer written this way is written only this way (`roles::refuse_layout_writes`).

use super::layouts::member_access;
use super::pointer::{PtrVal, byte_size};
use super::structs::StructInst;
use super::{Extent, R, Sym, Walker, text};
use std::rc::Rc;
use tree_sitter::Node;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Place, Stmt};
use unpopped_vocab::ElementKind as E;

/// One layout field as typed byte places: one for a scalar, one per element for an array field.
struct Site {
    name: String,
    places: Vec<(Place, E)>,
}

/// Whether `n` sits inside the body of a loop (`for`, `while`, `do`, range `for`) of its function.
fn in_loop_body(n: Node<'_>) -> bool {
    let mut up = n.parent();
    while let Some(p) = up {
        match p.kind() {
            "for_statement" | "while_statement" | "do_statement" | "for_range_loop" => return true,
            "function_definition" | "lambda_expression" => return false,
            _ => up = p.parent(),
        }
    }
    false
}

impl<'s, 't> Walker<'s, 't> {
    /// `y[i]` or `*y` where `y` points at a laid-out struct: the pointer and the element index, if any.
    fn layout_element<'n>(&mut self, n: Node<'n>) -> R<Option<(PtrVal, Option<Node<'n>>)>> {
        // an element expression that writes (`*(p + i++)`) is never probed: reading it as a pointer would run its effect twice
        if self.may_write(n) {
            return Ok(None);
        }
        let deref = n.kind() == "pointer_expression"
            && n.child(0).is_some_and(|c| text(c, self.src) == "*");
        let obj = match (n.kind(), deref) {
            ("subscript_expression", _) => n,
            (_, true) => match n.child_by_field_name("argument") {
                Some(a) => a,
                None => return Ok(None),
            },
            _ => return Ok(None),
        };
        self.struct_object(obj)
    }

    /// Every field of `sname`'s layout as places, in the layout's order.
    fn layout_sites(
        &mut self,
        at: Node<'_>,
        p: &PtrVal,
        element: Option<Node<'_>>,
        sname: &str,
    ) -> R<Vec<Site>> {
        let layout = self.struct_layouts.get(sname).cloned();
        let Some(layout) = layout else {
            return self.not_yet(at, format!("the struct `{sname}`, which has no layout"));
        };
        let mut sites = Vec::new();
        for f in &layout.fields {
            let (off, elem, lanes) = self.field_location(at, p, element, &f.name, None, true)?;
            if lanes > 1 {
                return self.not_yet(
                    at,
                    format!(
                        "the vector field `{}` of `{sname}` moved with the whole struct",
                        f.name
                    ),
                );
            }
            let width = i128::from(byte_size(elem).unwrap_or(1));
            let places = (0..i128::from(f.count.max(1)))
                .map(|k| {
                    let at = ScalarExpr::Add(
                        Box::new(off.clone()),
                        Box::new(ScalarExpr::ConstInt(k * width, E::I64)),
                    );
                    (Self::raw_place(p, at, elem), elem)
                })
                .collect();
            sites.push(Site {
                name: f.name.clone(),
                places,
            });
        }
        Ok(sites)
    }

    /// A pointer-to-struct local that moves is not lifted: one declared inside a loop body, or re-pointed after its declaration.
    fn refuse_moving_pointer_local(&mut self, pd: Node<'_>, (name, sname): (&str, &str)) -> R<()> {
        if in_loop_body(pd) {
            return self.not_yet(
                pd,
                format!("the pointer `{name}` to `{sname}` declared inside a loop body"),
            );
        }
        if self.assigned.contains(name) {
            return self.not_yet(
                pd,
                format!(
                    "the pointer `{name}` to `{sname}`, which is re-pointed after its declaration"
                ),
            );
        }
        Ok(())
    }

    /// `S* p = param + k;`, `const S* row = x + r * n;`: a pointer local to the whole struct, fixed at its declaration, that starts at
    /// a pointer parameter whose layout the caller stated plus a count of whole elements (`k * size`, nothing else). It names the
    /// same byte buffer, so `p[i]`, `*p` and `p->f` go through the layout route exactly as the parameter's do and the write guard
    /// counts their stores. A pointer that is re-pointed after its declaration, one with no value, one that starts anywhere else, and
    /// a pointer to a pointer decline by name.
    pub(super) fn struct_pointer_local(
        &mut self,
        sname: &str,
        pd: Node<'_>,
        value: Option<Node<'_>>,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let Some(id) = pd
            .child_by_field_name("declarator")
            .filter(|i| i.kind() == "identifier")
        else {
            return self.not_yet(
                pd,
                format!("a pointer to a pointer to the struct `{sname}`"),
            );
        };
        let name = text(id, self.src).to_string();
        let Some(v) = value else {
            return self.not_yet(
                pd,
                format!("the pointer `{name}` to `{sname}` declared without a value"),
            );
        };
        self.refuse_moving_pointer_local(pd, (&name, sname))?;
        let Some(p) = self
            .ptr_expr(v)?
            .filter(|p| p.strukt.as_deref() == Some(sname))
        else {
            return self.not_yet(
                v,
                format!(
                    "a pointer to `{sname}` that is not a laid-out parameter plus an element offset"
                ),
            );
        };
        self.bind_pointer_local(id, p, out);
        Ok(())
    }

    /// Count a store the layout route emits, so the write guard knows it from any other route into the same buffer.
    fn note_layout_store(&mut self, place: &Place) {
        if let Place::Raw { buffer, .. } = place {
            *self.layout_stores.entry(*buffer).or_default() += 1;
        }
    }

    /// `S v = y[i];`, `v = *y;`, `d[0] = s[1];` (the right side): the struct at `n` read into a fresh instance of `sname`, or `None`
    /// when `n` is not an element of a laid-out struct pointer.
    pub(super) fn layout_struct_read(
        &mut self,
        n: Node<'_>,
        sname: &str,
        out: &mut Vec<Stmt>,
    ) -> R<Option<Rc<StructInst>>> {
        let Some((p, element)) = self.layout_element(n)? else {
            return Ok(None);
        };
        if p.strukt.as_deref() != Some(sname) {
            return self.not_yet(
                n,
                format!("a `{sname}` read from a pointer to another struct"),
            );
        }
        if self.may_write(n) {
            return self.not_yet(
                n,
                "a struct read through an element expression with a side effect",
            );
        }
        let inst = self.new_struct(sname, "read", n, out)?;
        let sites = self.layout_sites(n, &p, element, sname)?;
        for (name, sym) in &inst.fields {
            let Some(site) = sites.iter().find(|s| &s.name == name) else {
                return self.not_yet(
                    n,
                    format!("the field `{name}` of `{sname}`, which its layout does not give"),
                );
            };
            self.read_field(n, name, sym, site, out)?;
        }
        Ok(Some(inst))
    }

    /// The value of one laid-out field into the instance's field `sym`.
    fn read_field(
        &mut self,
        at: Node<'_>,
        name: &str,
        sym: &Sym,
        site: &Site,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        match sym {
            Sym::Scalar(local, t, _) if site.places.len() == 1 && site.places[0].1 == *t => {
                let value = self.load_at(site.places[0].0.clone(), *t);
                self.flush(out);
                out.push(Stmt::Assign {
                    local: *local,
                    value,
                });
            }
            Sym::Alloc(alloc, e) if self.static_count(*alloc) == Some(site.places.len()) => {
                for (k, (place, elem)) in site.places.iter().enumerate() {
                    if elem != e {
                        return self.not_yet(
                            at,
                            format!("the field `{name}`, whose layout type is not its member type"),
                        );
                    }
                    let value = self.load_at(place.clone(), *elem);
                    self.flush(out);
                    out.push(Stmt::Store {
                        place: Place::Alloc {
                            alloc: *alloc,
                            index: ScalarExpr::ConstInt(k as i128, E::I32),
                        },
                        value,
                    });
                }
            }
            _ => {
                return self.not_yet(at, format!("the field `{name}` moved with the whole struct (a scalar, or an array of scalars of the layout's size, only)"));
            }
        }
        Ok(())
    }

    fn static_count(&self, alloc: u32) -> Option<usize> {
        match self.allocs[alloc as usize].extent {
            Extent::Static(n) => usize::try_from(n).ok(),
            _ => None,
        }
    }

    /// `y[i] = v;`, `*y = v;`, `d[i] = s[j];` and `y[i].f = e;`, `y[i].f op= e;`, `y[i].f[k] = e;`: stores through the layout.
    /// `false` when the target is not laid out, so the ordinary route takes it.
    pub(super) fn layout_store(
        &mut self,
        lhs: Node<'_>,
        op: &str,
        rhs: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<bool> {
        if let Some((p, element)) = self.layout_element(lhs)? {
            self.store_whole(lhs, (p, element), op, rhs, out)?;
            return Ok(true);
        }
        let Some((fe, index)) = member_access(lhs) else {
            return Ok(false);
        };
        let (Some(obj), Some(field)) = (
            fe.child_by_field_name("argument"),
            fe.child_by_field_name("field"),
        ) else {
            return Ok(false);
        };
        let Some((p, element)) = self.struct_object(obj)? else {
            return Ok(false);
        };
        if self.may_write(lhs) {
            return self.not_yet(
                lhs,
                "a store to a struct member through an element expression with a side effect",
            );
        }
        let (off, elem, lanes) =
            self.field_location(lhs, &p, element, text(field, self.src), index, false)?;
        if lanes > 1 {
            return self.not_yet(lhs, "a store to a vector field (store its lanes)");
        }
        let place = Self::raw_place(&p, off, elem);
        self.note_layout_store(&place);
        self.assign_place((place, elem), lhs, op, rhs, out)?;
        Ok(true)
    }

    /// The whole struct at `lhs` set from `rhs`: a laid-out element or a struct value, copied field by field.
    fn store_whole(
        &mut self,
        lhs: Node<'_>,
        (p, element): (PtrVal, Option<Node<'_>>),
        op: &str,
        rhs: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        if !op.is_empty() {
            return self.not_yet(lhs, "a compound assignment to a whole struct");
        }
        if self.may_write(lhs) {
            return self.not_yet(
                lhs,
                "a struct store through an element expression with a side effect",
            );
        }
        let sname = p.strukt.clone().unwrap_or_default();
        let src = self.struct_value(rhs, &sname, out)?;
        let sites = self.layout_sites(lhs, &p, element, &sname)?;
        for (name, sym) in &src.fields {
            let Some(site) = sites.iter().find(|s| &s.name == name) else {
                return self.not_yet(
                    lhs,
                    format!("the field `{name}` of `{sname}`, which its layout does not give"),
                );
            };
            self.store_field(lhs, name, sym, site, out)?;
        }
        Ok(())
    }

    /// One field of an instance stored at its layout places.
    fn store_field(
        &mut self,
        at: Node<'_>,
        name: &str,
        sym: &Sym,
        site: &Site,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        match sym {
            Sym::Scalar(local, t, _) if site.places.len() == 1 && site.places[0].1 == *t => {
                let place = site.places[0].0.clone();
                self.note_layout_store(&place);
                out.push(Stmt::Store {
                    place,
                    value: ScalarExpr::Local(*local),
                });
            }
            Sym::Alloc(alloc, e) if self.static_count(*alloc) == Some(site.places.len()) => {
                for (k, (place, elem)) in site.places.iter().enumerate() {
                    if elem != e {
                        return self.not_yet(
                            at,
                            format!("the field `{name}`, whose layout type is not its member type"),
                        );
                    }
                    let tmp = self.new_local(*elem);
                    out.push(Stmt::Load {
                        local: tmp,
                        place: Place::Alloc {
                            alloc: *alloc,
                            index: ScalarExpr::ConstInt(k as i128, E::I32),
                        },
                    });
                    self.note_layout_store(place);
                    out.push(Stmt::Store {
                        place: place.clone(),
                        value: ScalarExpr::Local(tmp),
                    });
                }
            }
            _ => {
                return self.not_yet(at, format!("the field `{name}` moved with the whole struct (a scalar, or an array of scalars of the layout's size, only)"));
            }
        }
        Ok(())
    }
}
