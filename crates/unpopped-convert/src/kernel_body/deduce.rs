// SPDX-License-Identifier: MIT OR Apache-2.0
//! **U19**: a function template called without `<...>` (`add(p + i, v)`). Only the narrow case is deduced: every template
//! parameter is a `typename` that some `T*` parameter names, so its type is the argument pointer's pointee. An explicit
//! specialisation of the same name for that type would be the function C++ calls, so it declines.

use super::{R, Walker, text};
use tree_sitter::Node;

impl<'s, 't> Walker<'s, 't> {
    /// The `(parameter, type spelling)` bindings of this call; empty when `func` is no template, or is not deducible here (the
    /// body then declines at its first use of the parameter, as before).
    pub(super) fn deduce_template(
        &mut self,
        call: Node<'_>,
        func: Node<'t>,
        name: &str,
    ) -> R<Vec<(String, String)>> {
        let Ok(Some((_, params))) = super::templates::params_of(func, self.src) else {
            return Ok(Vec::new());
        };
        let Some(plist) = super::inline::callee_params(func) else {
            return Ok(Vec::new());
        };
        let args = self.call_args(call);
        let mut cursor = plist.walk();
        let formals: Vec<_> = plist
            .named_children(&mut cursor)
            .filter(|p| p.kind() != "comment")
            .collect();
        let mut found = Vec::new();
        for t in &params {
            if !t.is_type {
                return Ok(Vec::new());
            }
            let mut spelled: Option<&'static str> = None;
            for (p, &a) in formals.iter().zip(&args) {
                let is_t_pointer = p
                    .child_by_field_name("declarator")
                    .is_some_and(|d| d.kind() == "pointer_declarator")
                    && p.child_by_field_name("type")
                        .is_some_and(|ty| text(ty, self.src) == t.name);
                if !is_t_pointer {
                    continue;
                }
                // reading the pointer only to learn its type: what it hoisted is dropped, the binding reads it again
                let hoisted = self.hoisted.len();
                let ptr = self.ptr_expr(a)?;
                self.hoisted.truncate(hoisted);
                let Some(ptr) = ptr.filter(|p| p.lanes == 1 && p.strukt.is_none()) else {
                    return Ok(Vec::new());
                };
                let Some(s) = c_spelling(ptr.pointee) else {
                    return Ok(Vec::new());
                };
                if spelled.is_some_and(|was| was != s) {
                    return self.not_yet(call, format!("`{name}` with conflicting deductions"));
                }
                spelled = Some(s);
            }
            let Some(s) = spelled else {
                return Ok(Vec::new());
            };
            found.push((t.name.clone(), s.to_string()));
        }
        if let Some(why) = self.deduction_hazard(func, name, &found) {
            return self.not_yet(call, format!("`{name}` deduced, with {why}"));
        }
        Ok(found)
    }
}

impl<'s, 't> Walker<'s, 't> {
    /// What would make binding the parameters differ from what C++ calls: another plain function of the name (preferred over
    /// the template), an explicit specialisation for the deduced types, or a body that names a template with the parameter
    /// (the specialisation of THAT template was not chosen for it).
    fn deduction_hazard(
        &self,
        func: Node<'_>,
        name: &str,
        found: &[(String, String)],
    ) -> Option<&'static str> {
        if found.is_empty() {
            return None;
        }
        let mut stack = vec![func];
        while let Some(n) = stack.pop() {
            if matches!(n.kind(), "template_argument_list")
                && found
                    .iter()
                    .any(|(t, _)| words(text(n, self.src)).any(|w| w == t))
            {
                return Some("a template argument in its body naming the parameter");
            }
            let mut c = n.walk();
            stack.extend(n.children(&mut c));
        }
        let mut stack = vec![self.root?];
        while let Some(n) = stack.pop() {
            let mut c = n.walk();
            stack.extend(n.children(&mut c));
            if n.kind() != "function_definition" || n == func {
                continue;
            }
            let Some(id) = n
                .child_by_field_name("declarator")
                .and_then(|d| d.child_by_field_name("declarator"))
            else {
                continue;
            };
            if id.kind() == "identifier" && text(id, self.src) == name {
                return Some("another function of that name");
            }
            if id.kind() != "template_function"
                || id
                    .child_by_field_name("name")
                    .is_none_or(|i| text(i, self.src) != name)
            {
                continue;
            }
            let Some(args) = id.child_by_field_name("arguments") else {
                continue;
            };
            let mut c = args.walk();
            let same = args
                .named_children(&mut c)
                .zip(found)
                .all(|(a, (_, s))| self.ctype(text(a, self.src).trim()).ok() == self.ctype(s).ok());
            if same {
                return Some("an explicit specialisation for the deduced types");
            }
        }
        None
    }
}

fn words(s: &str) -> impl Iterator<Item = &str> {
    s.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
}

impl<'s, 't> Walker<'s, 't> {
    /// The definition C++ would call among the overloads of `name`: the one whose pointer parameters all have the pointee type of
    /// the argument given. Any other difference (a scalar parameter's type, a reference) is not read, so two survivors decline.
    pub(super) fn pick_overload(
        &mut self,
        call: Node<'_>,
        name: &str,
        first: Node<'t>,
    ) -> R<Node<'t>> {
        let Some(set) = self.overloads.get(name).cloned() else {
            return Ok(first);
        };
        let args = self.call_args(call);
        let mut fits = Vec::new();
        for def in set {
            let Some(plist) = super::inline::callee_params(def) else {
                continue;
            };
            let mut cursor = plist.walk();
            let formals: Vec<_> = plist
                .named_children(&mut cursor)
                .filter(|p| p.kind() != "comment")
                .collect();
            if formals.len() != args.len() {
                continue;
            }
            let mut ok = true;
            for (p, &a) in formals.iter().zip(&args) {
                let is_ptr = p
                    .child_by_field_name("declarator")
                    .is_some_and(|d| d.kind() == "pointer_declarator");
                if !is_ptr {
                    continue;
                }
                let hoisted = self.hoisted.len();
                let ptr = self.ptr_expr(a)?;
                self.hoisted.truncate(hoisted);
                let formal = self.type_of(p.child_by_field_name("type"), *p).ok();
                ok &= match (ptr, formal) {
                    (Some(ptr), Some(f)) => ptr.pointee == f && ptr.lanes == 1,
                    _ => false,
                };
            }
            if ok {
                fits.push(def);
            }
        }
        if fits.len() > 1 {
            fits = self.exact_scalars(&args, fits)?;
        }
        match fits.as_slice() {
            [one] => Ok(*one),
            [] => self.not_yet(call, format!("`{name}`: no overload fits the arguments")),
            _ => self.not_yet(call, format!("`{name}`: more than one overload fits")),
        }
    }

    /// Of the overloads that fit by their pointers, those whose scalar parameters have exactly the type of the argument given
    /// (an arithmetic conversion is not ranked here, so a call that needs one finds none). An argument is typed only when
    /// evaluating it cannot change anything (no assignment, update or call to a function of this source).
    fn exact_scalars(&mut self, args: &[Node<'_>], fits: Vec<Node<'t>>) -> R<Vec<Node<'t>>> {
        let mut types = Vec::new();
        for &a in args {
            if self.has_effects(a) {
                return Ok(fits);
            }
            let (nl, nh) = (self.locals.len(), self.hoisted.len());
            let t = self.expr(a).map(|(_, t)| t);
            self.locals.truncate(nl);
            self.hoisted.truncate(nh);
            types.push(t.ok());
        }
        let mut out = Vec::new();
        for def in fits {
            let Some(plist) = super::inline::callee_params(def) else {
                continue;
            };
            let mut cursor = plist.walk();
            let formals: Vec<_> = plist
                .named_children(&mut cursor)
                .filter(|p| p.kind() != "comment")
                .collect();
            let exact = formals.iter().zip(&types).all(|(p, at)| {
                let d = p.child_by_field_name("declarator");
                if d.is_some_and(|d| d.kind() == "pointer_declarator") {
                    return true;
                }
                let ft = self.type_of(p.child_by_field_name("type"), *p).ok();
                ft.is_some() && ft == *at
            });
            if exact {
                out.push(def);
            }
        }
        Ok(out)
    }

    fn has_effects(&self, n: Node<'_>) -> bool {
        let mut stack = vec![n];
        while let Some(x) = stack.pop() {
            let bad = match x.kind() {
                "assignment_expression" | "update_expression" | "lambda_expression" => true,
                "call_expression" => x
                    .child_by_field_name("function")
                    .is_none_or(|f| self.functions.contains_key(text(f, self.src))),
                _ => false,
            };
            if bad {
                return true;
            }
            let mut c = x.walk();
            stack.extend(x.children(&mut c));
        }
        false
    }
}

/// The C spelling of an element type a pointer can have, for the types where it is unambiguous.
fn c_spelling(e: unpopped_vocab::ElementKind) -> Option<&'static str> {
    use unpopped_vocab::ElementKind as E;
    Some(match e {
        E::F32 => "float",
        E::F64 => "double",
        E::I32 => "int",
        E::U32 => "unsigned int",
        _ => return None,
    })
}
