// SPDX-License-Identifier: MIT OR Apache-2.0
//! Constant arrays at file scope (ROADMAP U19): `static const float W[3] = {..};`. Each one the kernel reaches becomes a private
//! array filled from its initialiser before the body runs. Only `const`/`constexpr` arrays: without it a `__constant__` or
//! `__device__` array is the host's to overwrite, and its initialiser says nothing.

use super::*;
use std::collections::HashMap;
use unpopped::exec::MemorySpace;

impl<'s, 't> Walker<'s, 't> {
    /// Binds every constant file-scope array `kernel` reaches, appending the statements that fill them to `out`. An array this
    /// cannot build is left unbound, so its use declines.
    pub(super) fn bind_global_arrays(&mut self, kernel: Node<'t>, out: &mut Vec<Stmt>) {
        // a private array needs a launch, as a local one does
        let (Some(root), Some(_)) = (self.root, self.launch) else {
            return;
        };
        for declaration in namespaces::reached_constants(root, kernel, self.src) {
            let (allocs, statements) = (self.allocs.len(), out.len());
            if self.bind_global_array(declaration, out).is_none() {
                self.allocs.truncate(allocs);
                self.bools.allocs.retain(|&a| (a as usize) < allocs);
                out.truncate(statements);
                self.hoisted.clear();
            }
        }
    }

    /// One declaration, if it is a constant array with an initialiser list.
    fn bind_global_array(&mut self, n: Node<'t>, out: &mut Vec<Stmt>) -> Option<()> {
        let mut c = n.walk();
        let constant = n.children(&mut c).any(|k| {
            k.kind() == "type_qualifier" && matches!(text(k, self.src), "const" | "constexpr")
        });
        let d = n.child_by_field_name("declarator")?;
        let array = d.child_by_field_name("declarator")?.kind() == "array_declarator";
        if !constant || !array || d.kind() != "init_declarator" {
            return None;
        }
        let ty = self.type_of(n.child_by_field_name("type"), n).ok()?;
        // the initialiser sees file scope only
        let saved = std::mem::replace(&mut self.scopes, vec![HashMap::new()]);
        let built =
            self.array_declarator(d, (ty, MemorySpace::Private, 1), "a file-scope array", out);
        let scope = std::mem::replace(&mut self.scopes, saved);
        built.ok()?;
        self.flush(out);
        for (name, sym) in scope.into_iter().flatten() {
            self.globals.insert(name, sym);
        }
        Some(())
    }
}
