// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Local references** (`T& r = x;`, `auto& e = a[i];`, `const T& c = v;`): the name is bound to the referent itself, as a `T&`
//! parameter is, so a write through either is seen through both. A `const T&` of something with no storage of that type binds a
//! copy, as C++ binds a temporary (ROADMAP U19).

use super::*;
use crate::kernel_body::declarations::is_shared;

impl<'s, 't> Walker<'s, 't> {
    /// `None` when no declarator of `n` is a reference.
    pub(super) fn reference_declaration(
        &mut self,
        n: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> Option<R<()>> {
        let mut c = n.walk();
        let decls: Vec<_> = n.children_by_field_name("declarator", &mut c).collect();
        let is_reference = |d: &Node<'_>| {
            d.child_by_field_name("declarator")
                .is_some_and(|i| i.kind() == "reference_declarator")
        };
        if !decls.iter().any(is_reference) {
            return None;
        }
        Some(decls.into_iter().try_for_each(|d| {
            if !is_reference(&d) {
                return self.not_yet(d, "a reference and a value declared together");
            }
            self.local_reference(n, d, out)
        }))
    }

    fn local_reference(&mut self, n: Node<'_>, d: Node<'_>, out: &mut Vec<Stmt>) -> R<()> {
        let id = d
            .child_by_field_name("declarator")
            .and_then(|r| r.named_child(0))
            .filter(|i| i.kind() == "identifier");
        let (Some(id), Some(value)) = (id, d.child_by_field_name("value")) else {
            return self.not_yet(d, "a reference declarator of an unexpected shape");
        };
        if is_shared(n, self.src) {
            return self.not_yet(n, "a `__shared__` reference");
        }
        let ty = self.referent_type(n, value)?;
        let name = text(id, self.src).to_string();
        let constant = has_const(n, self.src);
        let found = match self.local_of_type(value, ty) {
            Some(Sym::Scalar(_, _, fixed)) if fixed != Fixed::No && !constant => None,
            Some(s) => Some(s),
            None => self.element_of_type(value, ty, out)?,
        };
        if let Some(sym) = found {
            self.scopes
                .last_mut()
                .expect("a scope is open")
                .insert(name, sym);
            return Ok(());
        }
        if !constant {
            return self.not_yet(
                value,
                "a reference to something that is not a local or memory element of its type",
            );
        }
        let (e, et) = self.expr(value)?;
        let boolean = self.declared_bool(n);
        let init = self.convert_c(e, (et, ty), boolean, value)?;
        let local = self.new_local(ty);
        if boolean {
            self.bools.locals.insert(local);
        }
        self.flush(out);
        out.push(Stmt::Let { local, init });
        self.scopes
            .last_mut()
            .expect("a scope is open")
            .insert(name, Sym::Scalar(local, ty, Fixed::No));
        Ok(())
    }

    /// The type a reference refers to: the declared one, or for `auto&` the initialiser's.
    fn referent_type(&mut self, n: Node<'_>, value: Node<'_>) -> R<E> {
        let t = n.child_by_field_name("type");
        if t.is_none_or(|t| text(t, self.src) != "auto") {
            return self.type_of(t, n);
        }
        // read only to learn the type: what it queued is dropped, the binding reads it again
        let (hoisted, locals) = (self.hoisted.len(), self.locals.len());
        let (_, ty) = self.expr(value)?;
        self.hoisted.truncate(hoisted);
        self.locals.truncate(locals);
        Ok(ty)
    }
}
