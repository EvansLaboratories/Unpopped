// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`++`/`--` on something other than a plain scalar local**: a buffer or array element, `*p`, a struct member, a vector lane,
//! a scalar kept in memory (ROADMAP U19). The target is named once, so an index with its own side effect runs once.

use super::*;
use crate::kernel_body::pointer::byte_size;

/// What an increment updates.
enum Stepped {
    Local(u32),
    Memory(Place),
}

/// A target, its type, and whether that type is `bool`.
type Target = (Stepped, E, bool);

impl<'s, 't> Walker<'s, 't> {
    /// The target of `x++` when it is not a plain scalar local; `None` for a name the local path serves (or declines).
    fn step_target(&mut self, arg: Node<'_>) -> R<Option<Target>> {
        match arg.kind() {
            "parenthesized_expression" => match arg.named_child(0) {
                Some(inner) => self.step_target(inner),
                None => Ok(None),
            },
            "identifier" => Ok(match self.lookup(text(arg, self.src)) {
                Some(Sym::VecAlloc(alloc, elem, 1)) => {
                    let place = Place::AllocRaw {
                        alloc,
                        byte_offset: ScalarExpr::ConstInt(0, E::I64),
                        elem,
                    };
                    Some(self.memory_target(place, elem))
                }
                Some(Sym::Element(place, elem)) => Some(self.memory_target((*place).clone(), elem)),
                _ => None,
            }),
            "subscript_expression" | "pointer_expression" => self.element_target(arg).map(Some),
            "field_expression" => self.member_target(arg).map(Some),
            other => self.not_yet(arg, format!("an increment of a `{other}`")),
        }
    }

    fn memory_target(&self, place: Place, elem: E) -> Target {
        let boolean = self.is_bool_place(&place);
        (Stepped::Memory(place), elem, boolean)
    }

    fn element_target(&mut self, arg: Node<'_>) -> R<Target> {
        let base = arg.child_by_field_name("argument");
        let pointers = base.is_some_and(|a| {
            a.kind() == "identifier"
                && matches!(self.lookup(text(a, self.src)), Some(Sym::PtrArray(..)))
        });
        if arg.kind() == "subscript_expression" && pointers {
            return self.not_yet(arg, "a pointer array element moved in place");
        }
        if self.vector_target(arg)?.is_some() {
            return self.not_yet(
                arg,
                "an increment of a vector in memory (operators on vector types are not C)",
            );
        }
        let (place, elem) = self.element_place(arg)?;
        Ok(self.memory_target(place, elem))
    }

    fn member_target(&mut self, arg: Node<'_>) -> R<Target> {
        if let Some(m) = self.resolve_member(arg)? {
            return match m {
                Sym::Scalar(local, ty, Fixed::No) => Ok(self.local_target(local, ty)),
                Sym::Element(place, ty) => Ok(self.memory_target((*place).clone(), ty)),
                _ => self.not_yet(
                    arg,
                    "an increment of a struct member that is not an assignable scalar",
                ),
            };
        }
        let (Some(a), Some(f)) = (
            arg.child_by_field_name("argument"),
            arg.child_by_field_name("field"),
        ) else {
            return self.not_yet(arg, "a member increment of an unexpected shape");
        };
        if let Some((place, elem)) = self.vector_lane_place(a, f)? {
            return Ok(self.memory_target(place, elem));
        }
        // the vector may itself be a field of a struct (`v.head.y++`)
        let vector = if a.kind() == "field_expression" {
            self.resolve_member(a)?
        } else {
            self.lookup(text(a, self.src))
        };
        if let Some(Sym::Vector(ls, elem, lanes)) = vector
            && let Some(i) = lane_of(text(f, self.src), lanes)
        {
            return Ok(self.local_target(ls[usize::from(i)], elem));
        }
        self.not_yet(
            arg,
            "an increment of a member of something that is not a struct or a vector",
        )
    }

    fn local_target(&self, local: u32, ty: E) -> Target {
        (
            Stepped::Local(local),
            ty,
            self.bools.locals.contains(&local),
        )
    }

    /// `target++` / `target--` (or prefix) for a target that is not a plain scalar local: the statements go to `out`, and the
    /// local returned holds the expression's value (the old one for the postfix form, the stored one for the prefix form).
    /// `None` when the target is a plain name, which the caller serves.
    pub(super) fn step_element(&mut self, n: Node<'_>, out: &mut Vec<Stmt>) -> R<Option<(u32, E)>> {
        let (Some(arg), Some(op)) = (
            n.child_by_field_name("argument"),
            n.child_by_field_name("operator"),
        ) else {
            return self.not_yet(n, "an increment of an unexpected shape");
        };
        let Some((target, ty, boolean)) = self.step_target(arg)? else {
            return Ok(None);
        };
        if int_range(ty).is_none() && !matches!(ty, E::F32 | E::F64) {
            return self.not_yet(arg, "an increment of something that is not a number");
        }
        if boolean {
            return self.not_yet(arg, "an increment of a `bool`");
        }
        let postfix = arg.start_byte() < op.start_byte();
        let sign = if text(op, self.src) == "++" { "+" } else { "-" };
        let (old, new) = self.emit_step((target, ty), sign, arg, out)?;
        Ok(Some((if postfix { old } else { new }, ty)))
    }

    /// Reads the target into `old`, steps it into `new`, writes `new` back; returns `(old, new)`.
    fn emit_step(
        &mut self,
        (target, ty): (Stepped, E),
        sign: &str,
        at: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> R<(u32, u32)> {
        // C adds `int` 1: to a narrower operand (the IR has no narrow integer leaf) and to a floating one
        let one_ty = if byte_size(ty).is_some_and(|s| s < 4) || int_range(ty).is_none() {
            E::I32
        } else {
            ty
        };
        let one = (ScalarExpr::ConstInt(1, one_ty), one_ty);
        let old = self.new_local(ty);
        let read = match &target {
            Stepped::Local(local) => Stmt::Let {
                local: old,
                init: ScalarExpr::Local(*local),
            },
            Stepped::Memory(place) => Stmt::Load {
                local: old,
                place: place.clone(),
            },
        };
        let (value, vt) = self.binary(sign, (ScalarExpr::Local(old), ty), one, at)?;
        let value = self.convert(value, vt, ty, at)?;
        let new = self.new_local(ty);
        self.flush(out);
        out.push(read);
        out.push(Stmt::Let {
            local: new,
            init: value,
        });
        out.push(match target {
            Stepped::Local(local) => Stmt::Assign {
                local,
                value: ScalarExpr::Local(new),
            },
            Stepped::Memory(place) => Stmt::Store {
                place,
                value: ScalarExpr::Local(new),
            },
        });
        Ok((old, new))
    }
}
