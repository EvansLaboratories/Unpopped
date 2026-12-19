// SPDX-License-Identifier: MIT OR Apache-2.0
//! A call with explicit template arguments that the source rewrite left alone (ROADMAP U19): `tile_load_row_major<256>(tile,
//! src, stride)` where the template's remaining type parameters are deduced from the arguments and its body names them inside
//! a `<...>` list (`tile_can_vec4<Tile, SrcT>()`), which no text rewrite can instantiate before the types are known. The
//! walker inlines the template with the written arguments bound to its leading parameters and the rest deduced.

use super::*;

impl<'t> Walker<'_, 't> {
    /// For each parameter bound to a struct, the struct's static members under the parameter's name (`TileT::rows` for the
    /// instance `PadTile__t0::rows`). Returns the functions to give back afterwards; `None` when nothing was added.
    pub(super) fn bind_struct_members(
        &mut self,
        bindings: &[(String, String)],
    ) -> Option<std::collections::HashMap<String, Node<'t>>> {
        let statics = super::methods::static_members(&self.methods, self.src);
        let named: Vec<_> = bindings
            .iter()
            .filter_map(|(p, ty)| {
                let target = self.resolve_alias_text(ty);
                let own = format!("{}::", target.rsplit("::").next()?.trim());
                statics
                    .iter()
                    .any(|(k, _)| k.starts_with(&own))
                    .then(|| (p.clone(), own))
            })
            .collect();
        if named.is_empty() {
            return None;
        }
        let saved = self.functions.clone();
        for (p, own) in named {
            let prefix = format!("{p}::");
            self.functions.retain(|k, _| !k.starts_with(&prefix));
            for (key, f) in &statics {
                if let Some(member) = key.strip_prefix(&own) {
                    self.functions.insert(format!("{prefix}{member}"), *f);
                }
            }
        }
        Some(saved)
    }

    /// Whether `name` is `f<args>` (or `ns::f<args>`) of a function this source defines.
    pub(super) fn names_explicit_template(&self, name: &str) -> bool {
        name.split_once('<').is_some_and(|(base, _)| {
            base.rsplit("::")
                .next()
                .is_some_and(|short| self.defines(short.trim()))
        })
    }

    /// The template `name` (written `f<args>` or `ns::f<args>`) a call names, with its written arguments held for
    /// [`Self::deduce_template`] to bind; `None` when `name` has no `<...>` or no such template is defined.
    pub(super) fn explicit_template_target(
        &mut self,
        call: Node<'_>,
        name: &str,
    ) -> Option<Node<'t>> {
        let base = name.split('<').next()?.trim();
        if base.len() == name.len() {
            return None;
        }
        let short = base.rsplit("::").next()?;
        let func = *self.functions.get(short)?;
        let mut f = call.child_by_field_name("function")?;
        while f.kind() == "qualified_identifier" {
            f = f.child_by_field_name("name")?;
        }
        if f.kind() != "template_function" {
            return None;
        }
        let args = f.child_by_field_name("arguments")?;
        let mut c = args.walk();
        self.explicit_args = args
            .named_children(&mut c)
            .map(|a| text(a, self.src).trim().to_string())
            .collect();
        Some(func)
    }
}
