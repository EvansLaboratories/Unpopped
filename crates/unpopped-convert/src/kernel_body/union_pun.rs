// SPDX-License-Identifier: MIT OR Apache-2.0
//! A VALUE read through a union: `U<A, B>{ .a = v }.b` (ROADMAP U19, census wall: the bit-pattern helpers `reinterpret_as_uint` /
//! `reinterpret_as_fp` of a CUDA header, which the Ozaki splitter calls). The union has scalar members of ONE size, the braced
//! temporary writes one member by designator, and the member read is another: the bits of `v`, read as that member's type.
//! That is a `Bitcast`, the same node `__double_as_longlong` lifts to. **Narrow on purpose:** the temporary form only; every
//! member a scalar of the same size; no union variable, no array or struct member, no pointer to a union. Each other shape
//! keeps its old decline by name.

use super::pointer::byte_size;
use super::{R, Walker, text};
use tree_sitter::Node;
use unpopped::ir::ScalarExpr;
use unpopped_vocab::ElementKind as E;

/// A union template's parameter names and its members as `(name, type text)`.
struct UnionDef {
    params: Vec<String>,
    members: Vec<(String, String)>,
}

impl<'s, 't> Walker<'s, 't> {
    /// `U<..>{ .a = v }.b` as the bits of `v` read as `b`; `None` when `n` is not that shape (the caller then declines as before).
    pub(super) fn union_pun(&mut self, n: Node<'_>) -> R<Option<(ScalarExpr, E)>> {
        let (Some(a), Some(read)) = (
            n.child_by_field_name("argument"),
            n.child_by_field_name("field"),
        ) else {
            return Ok(None);
        };
        if a.kind() != "compound_literal_expression" {
            return Ok(None);
        }
        let Some((union_name, args)) = a.child_by_field_name("type").map(|t| self.type_head(t))
        else {
            return Ok(None);
        };
        let Some(def) = self.find_union(&union_name) else {
            return Ok(None);
        };
        let Some((written, value)) = self.single_designated(a) else {
            return self.not_yet(
                n,
                "a union temporary that does not write exactly one member by designator",
            );
        };
        let kinds = match self.union_member_kinds(&def, &args) {
            Ok(k) => k,
            Err(why) => return self.not_yet(n, why),
        };
        let kind_of = |m: &str| kinds.iter().find(|(name, _)| name == m).map(|(_, k)| *k);
        let (Some(to_write), Some(to_read)) = (kind_of(&written), kind_of(text(read, self.src)))
        else {
            return self.not_yet(n, "a union member the union does not declare");
        };
        let (v, vt) = self.expr(value)?;
        if vt != to_write {
            return self.not_yet(
                value,
                format!(
                    "a union member written with a value of another type ({vt:?} into {to_write:?})"
                ),
            );
        }
        let bits = if to_write == to_read {
            v
        } else {
            ScalarExpr::Bitcast(Box::new(v), to_read)
        };
        Ok(Some((bits, to_read)))
    }

    /// Whether the template argument list `args` lies inside the type of a union temporary (`U<T, typename X<T>::type>{ .a = v }`)
    /// of a union the file defines: its parameters are read through the binding, as `union_pun` does, so it does not stop deduction.
    pub(super) fn is_union_temporary_type(&self, args: Node<'_>) -> bool {
        let mut up = args.parent();
        while let Some(n) = up {
            if n.kind() == "template_type"
                && n.parent()
                    .is_some_and(|p| p.kind() == "compound_literal_expression")
            {
                let mut root = n;
                while let Some(p) = root.parent() {
                    root = p;
                }
                return n
                    .child_by_field_name("name")
                    .is_some_and(|i| self.find_union_in(root, text(i, self.src)).is_some());
            }
            up = n.parent();
        }
        false
    }

    /// The name and the template arguments (as text) of a type node: `medium<double, unsigned long long>` or `U`.
    fn type_head(&self, t: Node<'_>) -> (String, Vec<String>) {
        if t.kind() != "template_type" {
            return (text(t, self.src).trim().to_string(), Vec::new());
        }
        let name = t
            .child_by_field_name("name")
            .map(|i| text(i, self.src).to_string())
            .unwrap_or_default();
        let mut c = t.walk();
        let args = t
            .child_by_field_name("arguments")
            .map(|l| {
                l.named_children(&mut c)
                    .map(|a| text(a, self.src).trim().to_string())
                    .collect()
            })
            .unwrap_or_default();
        (name, args)
    }

    /// The member named by the one designator of `{ .m = v }`, and `v`.
    fn single_designated<'n>(&self, lit: Node<'n>) -> Option<(String, Node<'n>)> {
        let list = lit.child_by_field_name("value")?;
        let mut c = list.walk();
        let pairs: Vec<_> = list.named_children(&mut c).collect();
        let [pair] = pairs.as_slice() else {
            return None;
        };
        if pair.kind() != "initializer_pair" {
            return None;
        }
        let d = pair.child_by_field_name("designator")?;
        let member = text(d, self.src).trim_start_matches('.').trim().to_string();
        Some((member, pair.child_by_field_name("value")?))
    }

    /// The definition of the union called `name` (a template or not), found in the tree being walked.
    fn find_union(&self, name: &str) -> Option<UnionDef> {
        self.find_union_in(self.root?, name)
    }

    /// The same, searching the tree under `root`.
    fn find_union_in(&self, root: Node<'_>, name: &str) -> Option<UnionDef> {
        let mut stack = vec![root];
        while let Some(n) = stack.pop() {
            if n.kind() == "union_specifier"
                && n.child_by_field_name("name")
                    .is_some_and(|i| text(i, self.src) == name)
                && let Some(body) = n.child_by_field_name("body")
            {
                return Some(UnionDef {
                    params: self.template_param_names(n),
                    members: self.union_members(body),
                });
            }
            let mut c = n.walk();
            stack.extend(n.children(&mut c));
        }
        None
    }

    fn template_param_names(&self, union: Node<'_>) -> Vec<String> {
        let Some(list) = union
            .parent()
            .filter(|p| p.kind() == "template_declaration")
            .and_then(|p| p.child_by_field_name("parameters"))
        else {
            return Vec::new();
        };
        let mut c = list.walk();
        list.named_children(&mut c)
            .filter_map(|p| {
                let mut c2 = p.walk();
                p.named_children(&mut c2)
                    .find(|k| k.kind() == "type_identifier")
                    .map(|k| text(k, self.src).to_string())
            })
            .collect()
    }

    fn union_members(&self, body: Node<'_>) -> Vec<(String, String)> {
        let mut c = body.walk();
        body.named_children(&mut c)
            .filter(|f| f.kind() == "field_declaration")
            .filter_map(|f| {
                let ty = text(f.child_by_field_name("type")?, self.src)
                    .trim()
                    .to_string();
                let name = text(f.child_by_field_name("declarator")?, self.src).to_string();
                Some((name, ty))
            })
            .collect()
    }

    /// Each member's element kind, the template arguments substituted for the parameters; every member must be a scalar of one size.
    fn union_member_kinds(
        &self,
        def: &UnionDef,
        args: &[String],
    ) -> Result<Vec<(String, E)>, String> {
        let mut out: Vec<(String, E)> = Vec::new();
        for (member, ty) in &def.members {
            let spelled = match def.params.iter().position(|p| p == ty) {
                Some(i) => args
                    .get(i)
                    .ok_or_else(|| {
                        "a union template used with fewer arguments than parameters".to_string()
                    })?
                    .clone(),
                None => ty.clone(),
            };
            let kind = self
                .ctype(&spelled)
                .map_err(|_| format!("a union member of the non-scalar type `{spelled}`"))?;
            out.push((member.clone(), kind));
        }
        let sizes: Vec<_> = out.iter().map(|(_, k)| byte_size(*k)).collect();
        if sizes.iter().any(Option::is_none) || sizes.windows(2).any(|w| w[0] != w[1]) {
            return Err("a union whose members are not scalars of one size".to_string());
        }
        Ok(out)
    }
}
