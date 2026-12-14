// SPDX-License-Identifier: MIT OR Apache-2.0
//! C's `bool`, which the walker holds as a byte (`U8`). A conversion **to** `bool` is `!= 0`, not a truncation, so the walker
//! records which locals, allocations and buffers the source declared `bool` and normalises every value that goes into one.

use super::*;
use unpopped::kernel::Place;

/// What the source declared `bool`, by id.
#[derive(Default)]
pub(super) struct Bools {
    pub(super) locals: HashSet<u32>,
    pub(super) allocs: HashSet<u32>,
    pub(super) buffers: HashSet<u32>,
    /// Pointer arrays declared `bool* a[N]`, by IR pointer-array id.
    pub(super) pointer_arrays: HashSet<u32>,
    /// Whether the pointer the last pointer place went through points to `bool`.
    pub(super) through_pointer: bool,
    /// Whether the function being inlined returns `bool`.
    pub(super) returning: bool,
}

impl<'s, 't> Walker<'s, 't> {
    /// Whether a written type name is `bool`, through the aliases in scope.
    pub(super) fn is_bool_name(&self, written: &str) -> bool {
        let name = written.split_whitespace().collect::<Vec<_>>().join(" ");
        self.resolve_alias_text(&name) == "bool"
    }

    /// Whether the declaration (or parameter, or field) that `n` is part of has the type `bool`.
    pub(super) fn declared_bool(&self, n: Node<'_>) -> bool {
        std::iter::successors(Some(n), |x| x.parent())
            .find_map(|x| x.child_by_field_name("type"))
            .is_some_and(|t| self.is_bool_name(text(t, self.src)))
    }

    /// Records which of a plain parameter list's positions are declared `bool` (a `bool*` is a buffer of them).
    pub(super) fn mark_bool_parameters(&mut self, plist: Node<'_>) {
        let mut c = plist.walk();
        let declared = plist
            .named_children(&mut c)
            .filter(|p| p.kind() != "comment");
        for (i, p) in (0u32..).zip(declared) {
            if self.declared_bool(p) {
                self.bools.buffers.insert(i);
            }
        }
    }

    /// Whether a store through `place` writes a `bool` element. For a pointer place this is the pointer's own type, not the
    /// memory's (`(unsigned char*)flags` stores bytes), so ask right after the place is resolved.
    pub(super) fn is_bool_place(&self, place: &Place) -> bool {
        match place {
            Place::Logical { buffer, .. } => self.bools.buffers.contains(buffer),
            Place::Alloc { alloc, .. } => self.bools.allocs.contains(alloc),
            Place::Raw { .. } | Place::AllocRaw { .. } | Place::Ptr { .. } => {
                self.bools.through_pointer
            }
            _ => false,
        }
    }

    /// Whether the C type of the initialiser `v`, lowered to `e`, is `bool`: what `auto` deduces.
    pub(super) fn deduces_bool(&self, v: Node<'_>, e: Option<&ScalarExpr>) -> bool {
        let inner = |k: Option<Node<'_>>| k.is_some_and(|k| self.deduces_bool(k, e));
        let operator = || {
            v.child_by_field_name("operator")
                .map_or("", |o| text(o, self.src))
        };
        match v.kind() {
            "true" | "false" => true,
            "parenthesized_expression" => inner(v.named_child(0)),
            "comma_expression" => inner(v.child_by_field_name("right")),
            "binary_expression" => matches!(
                operator(),
                "==" | "!=" | "<" | ">" | "<=" | ">=" | "&&" | "||" | "and" | "or" | "not_eq"
            ),
            "unary_expression" => matches!(operator(), "!" | "not"),
            // the arms are not lowered apart, so only what their source says counts
            "conditional_expression" => ["consequence", "alternative"].iter().all(|arm| {
                v.child_by_field_name(arm)
                    .is_some_and(|a| self.deduces_bool(a, None))
            }),
            "cast_expression" | "compound_literal_expression" => v
                .child_by_field_name("type")
                .is_some_and(|t| self.is_bool_name(text(t, self.src))),
            "identifier" if self.lookup(text(v, self.src)).is_none() => {
                super::namespaces::resolve(&self.consts, text(v, self.src), v, self.src)
                    .ok()
                    .flatten()
                    .and_then(|k| self.consts.get(k))
                    .is_some_and(|(t, _)| self.is_bool_name(t))
            }
            "identifier" => matches!(
                self.lookup(text(v, self.src)),
                Some(Sym::Scalar(l, ..)) if self.bools.locals.contains(&l)
            ),
            "call_expression" if self.casts_to_bool(v) => true,
            _ => e.is_some_and(|e| self.holds_bool(e)),
        }
    }

    /// `bool(x)` or `static_cast<bool>(x)`.
    fn casts_to_bool(&self, call: Node<'_>) -> bool {
        call.child_by_field_name("function").is_some_and(|f| {
            let f = text(f, self.src);
            let named = f
                .strip_prefix("static_cast<")
                .and_then(|t| t.strip_suffix('>'));
            self.is_bool_name(named.unwrap_or(f))
        })
    }

    /// Whether `e` is a local that holds a `bool`, or one just loaded from `bool` storage.
    fn holds_bool(&self, e: &ScalarExpr) -> bool {
        let ScalarExpr::Local(local) = e else {
            return false;
        };
        self.bools.locals.contains(local)
            || self.hoisted.iter().any(
                |s| matches!(s, Stmt::Load { local: l, place } if l == local && self.is_bool_place(place)),
            )
    }

    /// `e` of type `from` as the C type that `to` stands for; `boolean` says that type is `bool`.
    pub(super) fn convert_c(
        &self,
        e: ScalarExpr,
        (from, to): (E, E),
        boolean: bool,
        at: Node<'_>,
    ) -> R<ScalarExpr> {
        if boolean {
            self.truth_byte(e, from, at)
        } else {
            self.convert(e, from, to, at)
        }
    }

    /// `(bool)e`: `e != 0` as a byte.
    pub(super) fn truth_byte(&self, e: ScalarExpr, et: E, at: Node<'_>) -> R<ScalarExpr> {
        // `e != 0` is the compute type's 1 or 0 (a comparison), cast to a byte. Not a `Select` of two byte
        // constants: an integer `Select` with a float-typed condition passes `check_kernel` but the oracle
        // refuses it ("comparison of a non-integer operand").
        let zero = self.zero_of(et, at)?;
        let nonzero = ScalarExpr::Binary(BinaryOp::CmpNe, Box::new(e), Box::new(zero));
        // the comparison is 0 or 1 at the compute type: from a float it narrows to a byte exactly, from an integer it
        // wraps (the oracle's integer evaluator reads only a wrapping cast)
        let int_compute = int_range(self.compute).is_some();
        Ok(ScalarExpr::Cast(
            Box::new(nonzero),
            CastSpec {
                to: E::U8,
                round: if int_compute {
                    RoundMode::NearestEven
                } else {
                    RoundMode::TowardZero
                },
                sat: if int_compute {
                    Saturation::Wrap
                } else {
                    Saturation::Clamp
                },
            },
        ))
    }
}
