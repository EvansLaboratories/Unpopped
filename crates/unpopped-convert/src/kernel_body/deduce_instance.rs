// SPDX-License-Identifier: MIT OR Apache-2.0
//! **U38**: deduction through a class-template parameter. `template <size_t n> void f(vec_t<float, n>& v)` called with a
//! `vec_t<float, 128>` deduces `n` as 128: the argument is a struct made from that class template, and its arguments are
//! matched against the parameter's. A pattern argument that is neither a template parameter nor the argument given (`int`
//! against `float`, `n * 2`) deduces nothing from that parameter.

use super::class_templates::{canonical_arg, template_args};
use super::templates::TParam;
use super::{R, Walker, text};
use tree_sitter::Node;
use unpopped_vocab::ElementKind as E;

/// A template call being deduced: the template's parameters, the function's parameters and the call's arguments.
pub(super) type Call<'a, 't> = (&'a [TParam], &'a [Node<'t>], &'a [Node<'t>]);

impl Walker<'_, '_> {
    /// What `param` is bound to by the parameter `p` (`vec_t<T, n>&`) taking the argument `a`; `None` when `p` is no such
    /// parameter, `a` no instance of its class template, or the two do not match.
    pub(super) fn instance_argument(
        &self,
        p: Node<'_>,
        a: Node<'_>,
        param: &str,
        params: &[TParam],
    ) -> Option<String> {
        let ty = p
            .child_by_field_name("type")
            .filter(|t| t.kind() == "template_type")?;
        let declarator = p.child_by_field_name("declarator")?;
        if !matches!(declarator.kind(), "identifier" | "reference_declarator") {
            return None;
        }
        let (class, given) = self.class_uses.get(&self.struct_spelling(a)?)?;
        let pattern = template_args(ty.child_by_field_name("arguments")?, self.src);
        if text(ty.child_by_field_name("name")?, self.src) != class || pattern.len() != given.len()
        {
            return None;
        }
        let mut bound: Option<&String> = None;
        for (pat, giv) in pattern.iter().zip(given) {
            if pat == param {
                if bound.is_some_and(|b| canonical_arg(b) != canonical_arg(giv)) {
                    return None;
                }
                bound = Some(giv);
            } else if !params.iter().any(|t| t.name == *pat)
                && canonical_arg(pat) != canonical_arg(giv)
            {
                return None;
            }
        }
        bound.cloned()
    }

    /// The instance struct the argument `a` is, when the parameter `p` is written as its class template (`vec_t<T, n>&`):
    /// the parameter is then a parameter of that struct.
    pub(super) fn instance_struct(&self, p: Node<'_>, a: Node<'_>) -> Option<String> {
        let ty = p
            .child_by_field_name("type")
            .filter(|t| t.kind() == "template_type")?;
        let sname = self.struct_spelling(a)?;
        let (class, _) = self.class_uses.get(&sname)?;
        (text(ty.child_by_field_name("name")?, self.src) == class).then_some(sname)
    }

    /// The value and type of the non-type parameter `param`, deduced from the class-template parameters that name it; two
    /// different values decline.
    pub(super) fn deduce_value(
        &mut self,
        call: Node<'_>,
        name: &str,
        param: &TParam,
        (params, formals, args): Call<'_, '_>,
    ) -> R<Option<(i64, E)>> {
        let mut deduced = None;
        for (p, &a) in formals.iter().zip(args) {
            let Some(written) = self.instance_argument(*p, a, &param.name, params) else {
                continue;
            };
            let Some(v) = self.constant_text(&written, call)? else {
                return Ok(None);
            };
            if deduced.is_some_and(|was| was != v) {
                return self.not_yet(call, format!("`{name}` with conflicting deductions"));
            }
            deduced = Some(v);
        }
        Ok(deduced.map(|v| (v, self.ctype(&param.ty).unwrap_or(E::I32))))
    }
}
