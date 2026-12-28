// SPDX-License-Identifier: MIT OR Apache-2.0
//! **U19**: a function template called without `<...>` (`add(p + i, v)`). Only the narrow cases are deduced: every template
//! parameter is a `typename` named by some `T*` parameter (the argument pointer's pointee) or some `T`/`T&` parameter given a
//! name or a literal whose C++ type is certain. An explicit specialisation of the same name for the deduced types is the
//! function C++ calls, so it is the one inlined, where exactly one is in the template's namespace and the types are ones
//! that have a single C++ spelling; otherwise it declines.

use super::{R, Sym, Walker, text};
use std::collections::HashMap;
use tree_sitter::Node;
use unpopped::kernel::Stmt;
use unpopped_vocab::ElementKind as E;

/// What one written template argument binds its parameter to.
enum Explicit {
    Type(String),
    Value(i64, E),
}

/// What a call without `<...>` deduced.
#[derive(Default)]
pub(super) struct Deduced<'t> {
    /// The `(parameter, type spelling)` bindings to hold while the template's body is inlined.
    pub(super) bindings: Vec<(String, String)>,
    /// The explicit specialisation to inline instead of the template.
    pub(super) specialisation: Option<Node<'t>>,
    /// The non-type parameters the call wrote explicitly (`f<256>(..)`), each with the value it is bound to.
    pub(super) constants: Vec<(String, i64, E)>,
}

/// The parameters of a function definition, comments left out (none when it has no parameter list).
/// The template declaration that makes `def` a function template, if one does.
fn template_of(def: Node<'_>) -> Option<Node<'_>> {
    def.parent().filter(|p| p.kind() == "template_declaration")
}

fn formals_of(def: Node<'_>) -> Vec<Node<'_>> {
    let Some(plist) = super::inline::callee_params(def) else {
        return Vec::new();
    };
    let mut cursor = plist.walk();
    plist
        .named_children(&mut cursor)
        .filter(|p| p.kind() != "comment")
        .collect()
}

/// `T x`, `T& x`, `const T& x`: not a pointer and not an array.
fn is_value_param(p: Node<'_>) -> bool {
    p.child_by_field_name("declarator")
        .is_some_and(|d| matches!(d.kind(), "identifier" | "reference_declarator"))
}

/// The type of a decimal literal: `3`, `3u`, `3.0f`, `3.0`. Other forms (hex, long suffixes, exponents) are not read.
pub(super) fn literal_spelling(t: &str) -> Option<&'static str> {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let point = |s: &str| {
        s.split_once('.')
            .is_some_and(|(a, b)| digits(a) && (b.is_empty() || digits(b)))
    };
    if digits(t) {
        return t.parse::<i32>().ok().map(|_| "int");
    }
    if let Some(u) = t.strip_suffix(['u', 'U']) {
        return (digits(u) && u.parse::<u32>().is_ok()).then_some("unsigned int");
    }
    if let Some(f) = t.strip_suffix(['f', 'F']) {
        return point(f).then_some("float");
    }
    point(t).then_some("double")
}

fn is_pointer_param(p: Node<'_>) -> bool {
    p.child_by_field_name("declarator")
        .is_some_and(|d| d.kind() == "pointer_declarator")
}

impl<'s, 't> Walker<'s, 't> {
    /// What this call deduces; empty when `func` is no template, or is not deducible here (the body then declines at its first
    /// use of the parameter, as before).
    pub(super) fn deduce_template(
        &mut self,
        call: Node<'_>,
        func: Node<'t>,
        name: &str,
    ) -> R<Deduced<'t>> {
        // the leading `<...>` the call wrote (`f<256>(tile, src)`): those parameters are bound, the rest deduced
        let explicit = std::mem::take(&mut self.explicit_args);
        let Ok(Some((_, params))) = super::templates::params_of(func, self.src) else {
            return Ok(Deduced::default());
        };
        let (formals, args) = (formals_of(func), self.call_args(call));
        if explicit.len() > params.len() {
            return self.not_yet(
                call,
                format!("`{name}` with more template arguments than parameters"),
            );
        }
        let Some((found, constants)) =
            self.deduce_parameters(call, name, &params, &explicit, (&formals, &args))?
        else {
            return Ok(Deduced::default());
        };
        let base = name.split('<').next().unwrap_or(name).trim();
        // written arguments name only some parameters: a specialisation of the name could be the one C++ calls, and its
        // arguments cannot be matched against the deduced types alone
        if (!explicit.is_empty() || !constants.is_empty()) && self.has_specialisation(base) {
            return self.not_yet(
                call,
                format!("`{name}` with an explicit specialisation the deduced types could pick"),
            );
        }
        match self.deduction_choice(func, base, &found) {
            Err(why) => self.not_yet(call, format!("`{name}` deduced, with {why}")),
            Ok(Some(spec)) => Ok(Deduced {
                bindings: Vec::new(),
                specialisation: Some(spec),
                constants,
            }),
            Ok(None) => Ok(Deduced {
                bindings: found,
                specialisation: None,
                constants,
            }),
        }
    }

    /// A member template runs only with every template parameter bound (an unbound one would read whatever the caller calls by
    /// that name), and only when no explicit specialisation of the member could be the function C++ calls.
    pub(super) fn check_member_template(
        &self,
        call: Node<'_>,
        func: Node<'t>,
        name: &str,
        deduced: &Deduced<'t>,
    ) -> R<()> {
        if template_of(func).is_none() {
            return Ok(());
        }
        let member = name.rsplit("::").next().unwrap_or(name);
        if self
            .root
            .is_some_and(|r| super::methods::has_member_specialisation(r, self.src, member))
        {
            return self.not_yet(
                call,
                format!("`{name}`, which has an explicit specialisation"),
            );
        }
        let bound = deduced.bindings.len() + deduced.constants.len();
        match super::templates::params_of(func, self.src) {
            Ok(Some((_, params))) if params.len() == bound => Ok(()),
            _ => self.not_yet(
                call,
                format!("`{name}`, whose template parameters the call does not all bind"),
            ),
        }
    }

    /// Binds each template parameter: from the written `<...>` where there is one, else deduced from the arguments.
    /// `None` when a parameter cannot be bound, so the call is not a template call this deduces.
    fn deduce_parameters(
        &mut self,
        call: Node<'_>,
        name: &str,
        params: &[super::templates::TParam],
        explicit: &[String],
        (formals, args): (&[Node<'_>], &[Node<'_>]),
    ) -> R<Option<(Vec<(String, String)>, Vec<(String, i64, E)>)>> {
        let mut found = Vec::new();
        let mut constants = Vec::new();
        for (i, t) in params.iter().enumerate() {
            if let Some(written) = explicit.get(i) {
                match self.explicit_argument(call, name, (t, written))? {
                    Explicit::Type(ty) => found.push((t.name.clone(), ty)),
                    Explicit::Value(v, ty) => constants.push((t.name.clone(), v, ty)),
                }
                continue;
            }
            if !t.is_type {
                match self.deduce_value(call, name, t, (params, formals, args))? {
                    Some((v, ty)) => constants.push((t.name.clone(), v, ty)),
                    None => return Ok(None),
                }
                continue;
            }
            match self.deduce_one(call, name, t, (params, formals, args))? {
                Some(s) => found.push((t.name.clone(), s)),
                None => return Ok(None),
            }
        }
        Ok(Some((found, constants)))
    }

    /// Whether the source has an explicit specialisation (`template <> ... f<..>(..)`) of the function template `base`.
    fn has_specialisation(&self, base: &str) -> bool {
        let short = base.rsplit("::").next().unwrap_or(base).trim();
        let mut stack: Vec<Node<'t>> = self.root.into_iter().collect();
        while let Some(n) = stack.pop() {
            let mut c = n.walk();
            stack.extend(n.children(&mut c));
            if n.kind() != "function_definition" {
                continue;
            }
            let id = n
                .child_by_field_name("declarator")
                .and_then(|d| d.child_by_field_name("declarator"));
            if let Some(id) = id
                && id.kind() == "template_function"
                && id
                    .child_by_field_name("name")
                    .is_some_and(|i| text(i, self.src) == short)
            {
                return true;
            }
        }
        false
    }

    /// What one written template argument binds its parameter to: a type read through the aliases, or an integer literal.
    fn explicit_argument(
        &mut self,
        call: Node<'_>,
        name: &str,
        (param, written): (&super::templates::TParam, &str),
    ) -> R<Explicit> {
        if param.is_type {
            return Ok(Explicit::Type(self.resolve_alias_text(written)));
        }
        let Some(v) = self.constant_text(written, call)? else {
            return self.not_yet(
                call,
                format!("`{name}` with the template argument `{written}`, which is not an integer constant"),
            );
        };
        Ok(Explicit::Value(v, self.ctype(&param.ty).unwrap_or(E::I32)))
    }

    /// The type one `typename` parameter is deduced to: the pointee of the argument for each `T*` parameter that names it
    /// (`None` when no such parameter, or an argument that is not a plain scalar pointer); two different pointees decline.
    fn deduce_one(
        &mut self,
        call: Node<'_>,
        name: &str,
        param: &super::templates::TParam,
        (params, formals, args): super::deduce_instance::Call<'_, '_>,
    ) -> R<Option<String>> {
        let mut spelled: Option<String> = None;
        for (p, &a) in formals.iter().zip(args) {
            let through_class = self.instance_argument(*p, a, &param.name, params);
            if through_class.is_none()
                && p.child_by_field_name("type")
                    .is_none_or(|ty| text(ty, self.src) != param.name)
            {
                continue;
            }
            let s = if let Some(s) = through_class {
                s
            } else if is_pointer_param(*p) {
                let Some(s) = self.pointee_spelling(a)? else {
                    return Ok(None);
                };
                s.to_string()
            } else if is_value_param(*p)
                && let Some(s) = self.vector_spelling(a)
            {
                s
            } else if is_value_param(*p)
                && let Some(s) = self
                    .certain_spelling(a)
                    .or_else(|| self.element_spelling(a))
            {
                s.to_string()
            } else if is_value_param(*p)
                && let Some(s) = self.struct_spelling(a)
            {
                s
            } else {
                continue;
            };
            if spelled.as_ref().is_some_and(|was| *was != s) {
                return self.not_yet(call, format!("`{name}` with conflicting deductions"));
            }
            spelled = Some(s);
        }
        Ok(spelled)
    }

    /// The C++ type of what the pointer argument `a` points at, when it is a plain scalar pointer.
    fn pointee_spelling(&mut self, a: Node<'_>) -> R<Option<&'static str>> {
        // reading the pointer only to learn its type: what it hoisted is dropped, the binding reads it again
        let hoisted = self.hoisted.len();
        let ptr = self.ptr_expr(a)?;
        self.hoisted.truncate(hoisted);
        Ok(ptr
            .filter(|p| p.lanes == 1 && p.strukt.is_none())
            .and_then(|p| c_spelling(p.pointee)))
    }

    /// The C++ type of an argument that reads one element (`x[i]`): exactly the element's type. `None` when reading it could
    /// change anything, or for a `bool`.
    fn element_spelling(&mut self, a: Node<'_>) -> Option<&'static str> {
        if a.kind() != "subscript_expression" || self.has_effects(a) {
            return None;
        }
        // only the type is wanted: what the read hoisted is dropped, the binding reads it again
        let (locals, hoisted) = (self.locals.len(), self.hoisted.len());
        let read = self.expr(a).map(|(_, t)| t);
        let boolean = self.hoisted[hoisted..]
            .iter()
            .any(|s| matches!(s, Stmt::Load { place, .. } if self.is_bool_place(place)));
        self.locals.truncate(locals);
        self.hoisted.truncate(hoisted);
        read.ok().filter(|_| !boolean).and_then(c_spelling)
    }

    /// The C++ type of an argument that is a scalar name, a literal, a `bool` or a parenthesised or arithmetic combination of
    /// those, where the walker's type is exactly it: `None` for anything else, or a type with no C spelling here.
    fn certain_spelling(&self, a: Node<'_>) -> Option<&'static str> {
        match a.kind() {
            "number_literal" => literal_spelling(text(a, self.src)),
            "true" | "false" => Some("bool"),
            "parenthesized_expression" => self.certain_spelling(a.named_child(0)?),
            "binary_expression" => {
                let op = text(a.child_by_field_name("operator")?, self.src);
                let l = self.certain_spelling(a.child_by_field_name("left")?)?;
                let r = self.certain_spelling(a.child_by_field_name("right")?)?;
                arithmetic_type(op, l, r)
            }
            "identifier" => match self.lookup(text(a, self.src))? {
                Sym::Scalar(local, _, _) if self.bools.locals.contains(&local) => Some("bool"),
                Sym::Scalar(_, e, _) => c_spelling(e),
                Sym::VecAlloc(alloc, e, 1) if !self.bools.allocs.contains(&alloc) => c_spelling(e),
                Sym::Element(place, e) if !self.is_bool_place(&place) => c_spelling(e),
                _ => None,
            },
            _ => None,
        }
    }

    /// The function C++ calls for these deduced types: an explicit specialisation (`Some`) or the template itself (`None`).
    /// An error names what would make binding the parameters differ from it: another plain function of the name (preferred
    /// over the template), a specialisation that cannot be picked here, or a body that names a template with the parameter
    /// (the specialisation of THAT template was not chosen for it).
    fn deduction_choice(
        &self,
        func: Node<'_>,
        name: &str,
        found: &[(String, String)],
    ) -> Result<Option<Node<'t>>, &'static str> {
        if found.is_empty() {
            return Ok(None);
        }
        let mut specialisations = Vec::new();
        let mut stack: Vec<Node<'t>> = self.root.into_iter().collect();
        while let Some(n) = stack.pop() {
            let mut c = n.walk();
            stack.extend(n.children(&mut c));
            // a member template and a free function of one name do not compete
            if n.kind() != "function_definition"
                || n == func
                || super::tree::in_struct(n) != super::tree::in_struct(func)
            {
                continue;
            }
            let id = n
                .child_by_field_name("declarator")
                .and_then(|d| d.child_by_field_name("declarator"));
            let Some(id) = id else { continue };
            if self.is_specialisation_for(id, name, found) {
                specialisations.push(n);
            } else if id.kind() == "identifier"
                && text(id, self.src) == name
                // a plain function of the name is an overload: `pick_overload` has ranked it against the template already
                && !self.overloads.contains_key(name)
            {
                return Err("another function of that name");
            }
        }
        if let [spec] = specialisations[..]
            && found.iter().all(|(_, s)| has_one_spelling(s))
            && super::namespaces::path(spec, self.src) == super::namespaces::path(func, self.src)
        {
            return Ok(Some(spec));
        }
        if !specialisations.is_empty() {
            return Err("an explicit specialisation for the deduced types");
        }
        if self.body_names_parameter(func, found) {
            return Err("a template argument in its body naming the parameter");
        }
        Ok(None)
    }

    /// Whether `id` declares an explicit specialisation of `name` for exactly the deduced types.
    fn is_specialisation_for(&self, id: Node<'_>, name: &str, found: &[(String, String)]) -> bool {
        let named = id
            .child_by_field_name("name")
            .is_some_and(|i| text(i, self.src) == name);
        let args = id.child_by_field_name("arguments");
        let Some(args) = args.filter(|_| named && id.kind() == "template_function") else {
            return false;
        };
        let args = super::templates::list_entries(args);
        args.len() == found.len()
            && args
                .iter()
                .zip(found)
                .all(|(a, (_, s))| self.ctype(text(*a, self.src).trim()).ok() == self.ctype(s).ok())
    }

    /// Whether a template argument list in `func` names one of the deduced parameters (`helper<T>(x)`). A keyword cast's
    /// (`static_cast<T>`) does not count: it has no specialisations, and the walker reads its type through the binding.
    fn body_names_parameter(&self, func: Node<'_>, found: &[(String, String)]) -> bool {
        // the BODY only: a trait in the signature (`typename same_size_uint<T>::type`) is read through the binding
        let mut stack: Vec<_> = func.child_by_field_name("body").into_iter().collect();
        while let Some(n) = stack.pop() {
            if n.kind() == "template_argument_list"
                && !n.parent().is_some_and(|p| self.is_keyword_cast(p))
                && !self.is_union_temporary_type(n)
                && !self.is_defined_template_call(n)
                && found
                    .iter()
                    .any(|(t, _)| words(text(n, self.src)).any(|w| w == t))
            {
                return true;
            }
            let mut c = n.walk();
            stack.extend(n.children(&mut c));
        }
        false
    }

    /// Whether the template argument list `n` is the explicit arguments of a call to a function template this source defines
    /// (`tile_can_vec4<Tile, SrcT>()`): the walker binds those through the aliases and picks any specialisation itself
    /// (`explicit_call.rs`), so it does not need this guard.
    fn is_defined_template_call(&self, n: Node<'_>) -> bool {
        let named = |kind: &str| {
            n.parent()
                .filter(|p| p.kind() == kind)
                .and_then(|p| p.child_by_field_name("name"))
                .map(|i| {
                    text(i, self.src)
                        .rsplit("::")
                        .next()
                        .unwrap_or_default()
                        .trim()
                })
        };
        // `std::is_same<T, U>` is read through the aliases (`type_traits.rs`)
        named("template_function").is_some_and(|f| self.defines(f))
            || named("template_type").is_some_and(|t| t == "is_same")
            || named("template_function").is_some_and(|t| t == "is_same_v")
    }

    /// Whether `n` is the `static_cast<..>` of a call (or the `reinterpret_cast` or `const_cast` one).
    fn is_keyword_cast(&self, n: Node<'_>) -> bool {
        let name = n.child_by_field_name("name").map(|i| text(i, self.src));
        n.kind() == "template_function"
            && matches!(
                name,
                Some("static_cast" | "reinterpret_cast" | "const_cast")
            )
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
        let args = self.call_args(call);
        self.pick_method(call, name, first, (&args, false))
    }

    /// [`Self::pick_overload`] with the arguments already in hand; `templates_only` when the call wrote `<...>`.
    pub(super) fn pick_method(
        &mut self,
        call: Node<'_>,
        name: &str,
        first: Node<'t>,
        (args, templates_only): (&[Node<'_>], bool),
    ) -> R<Node<'t>> {
        let Some(mut set) = self.overloads.get(name).cloned() else {
            return Ok(first);
        };
        if templates_only {
            set.retain(|def| template_of(*def).is_some());
        }
        let mut fits = Vec::new();
        for def in set {
            if formals_of(def).len() == args.len() && self.fits_pointers(def, args)? {
                fits.push(def);
            }
        }
        if fits.len() > 1 {
            fits = self.exact_scalars(args, fits)?;
        }
        match fits.as_slice() {
            [one] => Ok(*one),
            [] => self.not_yet(call, format!("`{name}`: no overload fits the arguments")),
            _ => self.not_yet(call, format!("`{name}`: more than one overload fits")),
        }
    }

    /// Whether every pointer parameter of `def` has the pointee type of its argument.
    fn fits_pointers(&mut self, def: Node<'_>, args: &[Node<'_>]) -> R<bool> {
        let mut ok = true;
        for (p, &a) in formals_of(def).iter().zip(args) {
            if !is_pointer_param(*p) {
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
        Ok(ok)
    }

    /// Of the overloads that fit by their pointers, those C++ ranks first for the scalar arguments: the plain functions whose
    /// scalar parameters have exactly the types given, else the templates that match them by deducing their parameters (an
    /// arithmetic conversion is not ranked here, so a call that needs one finds none). An argument is typed only when evaluating
    /// it cannot change anything (no assignment, update or call to a function of this source).
    fn exact_scalars(&mut self, args: &[Node<'_>], fits: Vec<Node<'t>>) -> R<Vec<Node<'t>>> {
        let mut types = Vec::new();
        let mut structs = Vec::new();
        let mut vectors = Vec::new();
        for &a in args {
            if self.has_effects(a) {
                return Ok(fits);
            }
            // a struct value (a struct local or parameter, by name) is typed by its struct
            let sname = (a.kind() == "identifier")
                .then(|| match self.lookup(text(a, self.src)) {
                    Some(Sym::Struct(inst)) => Some(inst.sname.clone()),
                    _ => None,
                })
                .flatten();
            structs.push(sname.clone());
            // a vector value (`__half2`, `float4`) is typed by its element type and lane count
            let shape = self.vector_shape_of(a);
            vectors.push(shape);
            if sname.is_some() || shape.is_some() {
                types.push(None);
                continue;
            }
            let (nl, nh) = (self.locals.len(), self.hoisted.len());
            let t = self.expr(a).map(|(_, t)| t);
            self.locals.truncate(nl);
            self.hoisted.truncate(nh);
            types.push(t.ok());
        }
        let (templates, plain): (Vec<_>, Vec<_>) = fits
            .into_iter()
            .partition(|def| template_of(*def).is_some());
        let exact: Vec<_> = plain
            .into_iter()
            .filter(|def| self.matches_exactly(*def, (&types, &structs, &vectors)))
            .collect();
        if !exact.is_empty() {
            return Ok(exact);
        }
        Ok(templates
            .into_iter()
            .filter(|def| self.matches_exactly(*def, (&types, &structs, &vectors)))
            .collect())
    }

    /// Whether each scalar parameter of `def` takes its argument with no conversion: it has the argument's type, or it is a type
    /// parameter of the template that every argument given to it agrees on. A struct argument (`structs`) is taken by a parameter
    /// written with the struct's name, or by a type parameter every struct argument given to it names alike.
    fn matches_exactly(
        &mut self,
        def: Node<'_>,
        (types, structs, vectors): (&[Option<E>], &[Option<String>], &[Option<(E, u8)>]),
    ) -> bool {
        let generic = template_of(def).map_or_else(Vec::new, |t| self.type_parameters(t));
        let mut deduced: HashMap<&str, E> = HashMap::new();
        let mut deduced_structs: HashMap<&str, &str> = HashMap::new();
        formals_of(def)
            .iter()
            .zip(types)
            .zip(structs)
            .zip(vectors)
            .all(|(((p, at), st), shape)| {
                let d = p.child_by_field_name("declarator");
                if d.is_some_and(|d| d.kind() == "pointer_declarator") {
                    return true;
                }
                // a vector is taken only by a parameter written with a vector type of its shape
                if shape.is_some() {
                    return self.vector_parameter(*p) == *shape;
                }
                let written = p.child_by_field_name("type");
                if let Some(name) =
                    written.and_then(|t| generic.iter().find(|g| **g == text(t, self.src)))
                {
                    if let Some(s) = st {
                        return !deduced.contains_key(name)
                            && *deduced_structs.entry(name).or_insert(s.as_str()) == s.as_str();
                    }
                    return !deduced_structs.contains_key(name)
                        && at.is_some_and(|at| *deduced.entry(name).or_insert(at) == at);
                }
                if let Some(s) = st {
                    return written.is_some_and(|t| text(t, self.src) == s.as_str());
                }
                let ft = self.type_of(written, *p).ok();
                ft.is_some() && ft == *at
            })
    }

    /// The type parameters (`typename T`, `class U`) of a template declaration.
    fn type_parameters(&self, template: Node<'_>) -> Vec<&'s str> {
        let Some(list) = template.child_by_field_name("parameters") else {
            return Vec::new();
        };
        let mut c = list.walk();
        list.named_children(&mut c)
            .filter(|p| p.kind() == "type_parameter_declaration")
            .filter_map(|p| p.named_child(0))
            .map(|n| text(n, self.src))
            .collect()
    }

    pub(super) fn has_effects(&self, n: Node<'_>) -> bool {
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

/// Whether `spelling` is the only C++ type that lifts to its element type. `long` and `long long`, and `char` and
/// `signed char`, are different types to C++ and one to the walker.
fn has_one_spelling(spelling: &str) -> bool {
    matches!(
        spelling,
        "float"
            | "double"
            | "int"
            | "unsigned int"
            | "short"
            | "unsigned short"
            | "unsigned char"
            | "__half"
            | "__nv_bfloat16"
    )
}

/// The C spelling of an element type a pointer can have, for the types where it is unambiguous.
/// The type of `l op r` for `+ - * /` (and `%` on integers) when both operands have the same type, or one is `float` or
/// `double` and the other is `int`, `float` or `double`: C++'s usual arithmetic conversions. `None` for every other pair
/// (a `bool`, a type narrower than `int`, mixed integer widths or signedness), where the type is not certain here.
pub(super) fn arithmetic_type(op: &str, l: &'static str, r: &'static str) -> Option<&'static str> {
    const WIDE: [&str; 4] = ["int", "unsigned int", "long long", "unsigned long long"];
    let float = |t: &str| t == "float" || t == "double";
    if !matches!(op, "+" | "-" | "*" | "/" | "%") {
        return None;
    }
    if l == r && (WIDE.contains(&l) || (float(l) && op != "%")) {
        return Some(l);
    }
    if op == "%" || !(float(l) || float(r)) {
        return None;
    }
    let ok = |t: &str| float(t) || t == "int";
    if !ok(l) || !ok(r) {
        return None;
    }
    Some(if l == "double" || r == "double" {
        "double"
    } else {
        "float"
    })
}

pub(super) fn c_spelling(e: unpopped_vocab::ElementKind) -> Option<&'static str> {
    use unpopped_vocab::ElementKind as E;
    Some(match e {
        E::F32 => "float",
        E::F64 => "double",
        E::I32 => "int",
        E::U32 => "unsigned int",
        E::I8 => "signed char",
        E::U8 => "unsigned char",
        E::I16 => "short",
        E::U16 => "unsigned short",
        E::I64 => "long long",
        E::U64 => "unsigned long long",
        E::F16 => "__half",
        E::Bf16 => "__nv_bfloat16",
        _ => return None,
    })
}
