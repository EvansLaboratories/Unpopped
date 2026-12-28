// SPDX-License-Identifier: MIT OR Apache-2.0
//! Vector declarations of the walker: brace lists, make_ calls, vector values, lane and member assignment (split out of `declarations.rs`, ROADMAP U39 slice C2).

use super::*;

impl<'s, 't> Walker<'s, 't> {
    /// A declaration whose type is a vector (`float4 v`, `float4* p`, `float4 d[N]`).
    pub(super) fn vector_typed_declaration(
        &mut self,
        n: Node<'_>,
        (elem, lanes): (E, u8),
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        if declares_pointer(n) {
            return self.pointer_declaration(n, elem, lanes, out);
        }
        if declares_array(n) {
            // `float4 d[N];`: N vectors, held as one allocation of N * lanes scalars read and written as vectors
            let space = if super::declarations::is_shared(n, self.src) {
                MemorySpace::Shared
            } else {
                MemorySpace::Private
            };
            return self.array_declaration(n, elem, space, lanes, out);
        }
        // vector lanes are scalarized into locals, which cannot model block-shared storage
        if super::declarations::is_shared(n, self.src) {
            return self.not_yet(n, "a `__shared__` vector that is not an array");
        }
        self.vector_declaration(n, (elem, lanes), out)
    }

    /// The vector type `auto v = e;` deduces, where `e` is one: a vector local, `make_<type>(...)` or a read of a vector in
    /// memory. `None` for anything else, or an `e` whose evaluation could change something (it is read again).
    pub(super) fn auto_vector_shape(&mut self, n: Node<'_>) -> Option<(E, u8)> {
        let value = n
            .child_by_field_name("declarator")?
            .child_by_field_name("value")?;
        self.vector_shape_of(value)
    }

    /// The vector shape of `value`, under the limits of [`Self::auto_vector_shape`].
    pub(super) fn vector_shape_of(&mut self, value: Node<'_>) -> Option<(E, u8)> {
        match value.kind() {
            "identifier" => match self.lookup(text(value, self.src))? {
                Sym::Vector(_, e, k) | Sym::VecAlloc(_, e, k) | Sym::VecElement(_, e, k) => {
                    (k > 1).then_some((e, k))
                }
                _ => None,
            },
            "call_expression" => value
                .child_by_field_name("function")
                .and_then(|f| text(f, self.src).strip_prefix("make_"))
                .and_then(vector_type),
            "subscript_expression" | "pointer_expression" if !self.has_effects(value) => {
                // only the type is wanted: what the probe emitted is dropped, the declaration reads the value
                let (locals, hoisted) = (self.locals.len(), self.hoisted.len());
                let target = self.vector_target(value).ok().flatten();
                self.locals.truncate(locals);
                self.hoisted.truncate(hoisted);
                target.map(|(p, _)| (p.pointee, p.lanes))
            }
            _ => None,
        }
    }

    /// `float4 v = make_float4(a, b, c, d);` or `float4 v = w;`: one scalar local per lane.
    pub(super) fn vector_declaration(
        &mut self,
        n: Node<'_>,
        (elem, lanes): (E, u8),
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let mut c = n.walk();
        let decls: Vec<_> = n.children_by_field_name("declarator", &mut c).collect();
        for d in decls {
            let (id, value) = match d.kind() {
                "init_declarator" => (
                    d.child_by_field_name("declarator"),
                    d.child_by_field_name("value"),
                ),
                _ => (Some(d), None),
            };
            let Some(id) = id else {
                return self.not_yet(d, "a vector local declarator of an unexpected shape");
            };
            if id.kind() != "identifier" {
                return self.not_yet(id, format!("a `{}` declarator", id.kind()));
            }
            let init = match value {
                Some(v) => self.vector_value(v, (elem, lanes))?,
                // `float4 v;` is indeterminate in C until written; like a scalar and a struct field it starts at zero (a
                // refinement: reading a lane before writing it is undefined in C)
                None => {
                    let zero = self.zero_of(elem, id)?;
                    vec![zero; usize::from(lanes)]
                }
            };
            self.flush(out);
            if self.address_taken(text(id, self.src)) {
                self.vector_alloc_declaration(text(id, self.src), (elem, lanes), init, out)?;
                continue;
            }
            let mut ls = [0u32; 4];
            for (k, v) in init.into_iter().enumerate() {
                ls[k] = self.new_local(elem);
                out.push(Stmt::Let {
                    local: ls[k],
                    init: v,
                });
            }
            self.scopes
                .last_mut()
                .expect("a scope is open")
                .insert(text(id, self.src).to_string(), Sym::Vector(ls, elem, lanes));
        }
        Ok(())
    }

    /// `float4 s = {a, b}`: the lanes in order, the rest zero (aggregate initialisation).
    pub(super) fn vector_brace_list(
        &mut self,
        n: Node<'_>,
        (elem, lanes): (E, u8),
    ) -> R<Vec<ScalarExpr>> {
        let mut c = n.walk();
        let els: Vec<_> = n
            .named_children(&mut c)
            .filter(|e| e.kind() != "comment")
            .collect();
        if els.len() > usize::from(lanes) {
            return self.not_yet(
                n,
                format!("{} initialisers for a vector of {lanes} lanes", els.len()),
            );
        }
        let mut xs = Vec::new();
        for e in els {
            let (v, t) = self.expr(e)?;
            xs.push(self.convert(v, t, elem, e)?);
        }
        while xs.len() < usize::from(lanes) {
            xs.push(self.zero_of(elem, n)?);
        }
        Ok(xs)
    }

    /// The lanes of `make_<type>(a, b, ...)`, each converted to the element type.
    pub(super) fn vector_make_args(
        &mut self,
        n: Node<'_>,
        callee: &str,
        (elem, lanes): (E, u8),
    ) -> R<Vec<ScalarExpr>> {
        let args = self.call_args(n);
        if args.len() != usize::from(lanes) {
            return self.not_yet(n, format!("`{callee}` with {} argument(s)", args.len()));
        }
        let mut xs = Vec::new();
        for a in args {
            let (v, t) = self.expr(a)?;
            xs.push(self.convert(v, t, elem, a)?);
        }
        Ok(xs)
    }

    /// A vector local of the same type, by name.
    fn vector_local(&mut self, n: Node<'_>, (elem, lanes): (E, u8)) -> R<Vec<ScalarExpr>> {
        match self.vector_named(text(n, self.src)) {
            Some(Sym::Vector(ls, e, k)) if (e, k) == (elem, lanes) => Ok(ls[..usize::from(k)]
                .iter()
                .map(|l| ScalarExpr::Local(*l))
                .collect()),
            _ => self.not_yet(
                n,
                "a vector value that is not a vector local of the same type",
            ),
        }
    }

    /// A vector-typed value as its lane expressions: `make_<type>(lanes...)` or another vector local of the same type.
    pub(super) fn vector_value(
        &mut self,
        n: Node<'_>,
        (elem, lanes): (E, u8),
    ) -> R<Vec<ScalarExpr>> {
        if let Some(v) = self.vector_value_derived(n, (elem, lanes))? {
            return Ok(v);
        }
        if n.kind() == "identifier" {
            return self.vector_local(n, (elem, lanes));
        }
        if let Some(v) = self.vector_load(n, (elem, lanes))? {
            return Ok(v);
        }
        if let Some(v) = self.layout_vector(n, (elem, lanes))? {
            return Ok(v);
        }
        if n.kind() == "initializer_list" {
            return self.vector_brace_list(n, (elem, lanes));
        }
        self.vector_value_composed(n, (elem, lanes))
    }

    /// A vector value read off a vector local, a conversion, a pack or an arithmetic form, if `n` is one.
    fn vector_value_derived(
        &mut self,
        n: Node<'_>,
        (elem, lanes): (E, u8),
    ) -> R<Option<Vec<ScalarExpr>>> {
        if n.kind() == "identifier"
            && let Some(Sym::VecAlloc(i, e, k)) = self.lookup(text(n, self.src))
            && (e, k) == (elem, lanes)
        {
            return Ok(Some(self.vecalloc_lanes(i, (e, k))));
        }
        if let Some(v) = self.vector_convert(n, (elem, lanes))? {
            return Ok(Some(v));
        }
        if let Some(v) = self.vector_pack(n, (elem, lanes))? {
            return Ok(Some(v));
        }
        if let Some(v) = self.vector_arith(n, (elem, lanes))? {
            return Ok(Some(v));
        }
        Ok(None)
    }

    /// A vector value spelled as complex lanes, a composition or `make_<type>(...)`.
    fn vector_value_composed(&mut self, n: Node<'_>, (elem, lanes): (E, u8)) -> R<Vec<ScalarExpr>> {
        if let Some(v) = self.complex_lanes(n, (elem, lanes))? {
            return Ok(v);
        }
        if let Some(v) = self.composed_vector(n, (elem, lanes))? {
            return Ok(v);
        }
        let callee = (n.kind() == "call_expression")
            .then(|| n.child_by_field_name("function").map(|f| text(f, self.src)))
            .flatten();
        let Some(callee) = callee
            .filter(|c| c.starts_with("make_") && vector_type(&c[5..]) == Some((elem, lanes)))
        else {
            return self.not_yet(
                n,
                "a vector value that is neither `make_<type>(...)` nor a vector local",
            );
        };
        self.vector_make_args(n, callee, (elem, lanes))
    }

    /// The symbol a vector read of `name` sees: a vector bound to memory is loaded now, into fresh lanes.
    pub(super) fn vector_named(&mut self, name: &str) -> Option<Sym> {
        let sym = self.lookup(name);
        let Some(Sym::VecElement(places, elem, lanes)) = sym else {
            return sym;
        };
        let mut ls = [0u32; 4];
        for (l, place) in ls.iter_mut().zip(places.iter()) {
            *l = self.new_local(elem);
            let place = place.clone();
            self.hoisted.push(Stmt::Load { local: *l, place });
        }
        Some(Sym::Vector(ls, elem, lanes))
    }

    /// `v = make_float4(...)` or `v = w`. Every lane value is computed into a temporary first, so `v = make_float2(v.y, v.x)`
    /// reads the old lanes.
    pub(super) fn assign_vector(
        &mut self,
        ls: [u32; 4],
        shape: (E, u8),
        op: &str,
        rhs: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        if !op.is_empty() {
            if self.vector_compound(Sym::Vector(ls, shape.0, shape.1), op, rhs, out)? {
                return Ok(());
            }
            return self.not_yet(
                rhs,
                "a compound assignment to a whole vector (operators on vector types are not C)",
            );
        }
        let values = self.vector_value(rhs, shape)?;
        self.flush(out);
        let mut temps = Vec::new();
        for v in values {
            let t = self.new_local(shape.0);
            out.push(Stmt::Let { local: t, init: v });
            temps.push(t);
        }
        for (k, t) in temps.into_iter().enumerate() {
            out.push(Stmt::Assign {
                local: ls[k],
                value: ScalarExpr::Local(t),
            });
        }
        Ok(())
    }

    /// `v.x = e` (and `v.x += e`): an assignment to that lane's local.
    /// `d[i].x = e` (and `+=`): the lane read, combined, written back.
    pub(super) fn store_vector_lane(
        &mut self,
        place: Place,
        elem: E,
        (lhs, op, rhs): (Node<'_>, &str, Node<'_>),
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let (r, rt) = self.expr(rhs)?;
        let value = if op.is_empty() {
            self.convert(r, rt, elem, rhs)?
        } else {
            let local = self.new_local(elem);
            self.hoisted.push(Stmt::Load {
                local,
                place: place.clone(),
            });
            self.compound(ScalarExpr::Local(local), elem, op, (r, rt), lhs)?
        };
        self.flush(out);
        out.push(Stmt::Store { place, value });
        Ok(())
    }

    pub(super) fn assign_member(
        &mut self,
        lhs: Node<'_>,
        op: &str,
        rhs: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        if let Some(m) = self.resolve_member(lhs)? {
            return self.assign_struct_member(m, lhs, op, rhs, out);
        }
        let (Some(a), Some(f)) = (
            lhs.child_by_field_name("argument"),
            lhs.child_by_field_name("field"),
        ) else {
            return self.not_yet(lhs, "a member assignment of an unexpected shape");
        };
        if let Some((place, elem)) = self.vector_lane_place(a, f)? {
            return self.store_vector_lane(place, elem, (lhs, op, rhs), out);
        }
        // the vector may itself be a field of a struct (`v.head.y = e`)
        let vector = if a.kind() == "field_expression" {
            self.resolve_member(a)?
        } else {
            self.lookup(text(a, self.src))
        };
        let Some(Sym::Vector(ls, elem, lanes)) = vector else {
            return self.not_yet(
                lhs,
                "an assignment to a member of something that is not a vector local",
            );
        };
        let Some(i) = lane_of(text(f, self.src), lanes) else {
            return self.not_yet(
                f,
                format!(
                    "the member `{}` of a {lanes}-lane vector",
                    text(f, self.src)
                ),
            );
        };
        let local = ls[usize::from(i)];
        let (r, rt) = self.expr(rhs)?;
        let value = self.compound(ScalarExpr::Local(local), elem, op, (r, rt), lhs)?;
        self.flush(out);
        out.push(Stmt::Assign { local, value });
        Ok(())
    }
}
