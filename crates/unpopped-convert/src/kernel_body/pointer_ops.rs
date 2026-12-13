// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pointer address-of and offset arithmetic of the walker (split out of `pointer.rs`, ROADMAP U39 slice C2).

use super::pointer::{PBase, PtrVal, byte_size};
use super::*;

impl<'s, 't> Walker<'s, 't> {
    /// `&p[i]` is `p + i`; `&x` of anything else is not modelled.
    pub(super) fn ptr_address_of(&mut self, n: Node<'_>) -> R<Option<PtrVal>> {
        let op = n.child_by_field_name("operator").map(|o| text(o, self.src));
        if op != Some("&") {
            return Ok(None);
        }
        if let Some(a) = n
            .child_by_field_name("argument")
            .filter(|a| a.kind() == "identifier")
            && let Some(Sym::VecAlloc(i, e, _)) = self.lookup(text(a, self.src))
        {
            return Ok(Some(PtrVal {
                base: PBase::Alloc(i),
                pointee: e,
                boolean: self.bools.allocs.contains(&i),
                lanes: 1,
                off: ScalarExpr::ConstInt(0, E::I64),
                strukt: None,
            }));
        }
        let arg = n
            .child_by_field_name("argument")
            .filter(|a| a.kind() == "subscript_expression");
        let Some(arg) = arg else {
            return self.not_yet(
                n,
                "the address of something that is not an array or pointer element `&p[i]`",
            );
        };
        if let Some(p) = self.nd_element_address(arg)? {
            return Ok(Some(p));
        }
        let (Some(base), Some(idx)) = (
            arg.child_by_field_name("argument"),
            arg.child_by_field_name("indices"),
        ) else {
            return self.not_yet(arg, "an index of an unexpected shape");
        };
        let Some(p) = self.ptr_expr(base)? else {
            return self.not_yet(
                arg,
                "the address of an element of something that is not a pointer or array",
            );
        };
        let i = idx.named_child(0).filter(|_| idx.named_child_count() == 1);
        let Some(i) = i else {
            return self.not_yet(idx, "an index with other than one subscript");
        };
        self.offset_by(p, i, false, n).map(Some)
    }

    /// `p` moved by `delta` elements of its pointee (negated for `-`).
    pub(super) fn offset_by(
        &mut self,
        mut p: PtrVal,
        delta: Node<'_>,
        negate: bool,
        at: Node<'_>,
    ) -> R<PtrVal> {
        // a pointer to a vector type (`float2*`) moves a whole vector (all its lanes) per element
        let step = match (p.strukt.as_deref(), byte_size(p.pointee)) {
            // a pointer to a laid-out struct moves by the layout's size
            (Some(s), _) => self.scaled_by(delta, self.layout_size(s), at)?,
            (None, Some(size)) => self.scaled_by(delta, size * i64::from(p.lanes), at)?,
            (None, None) => self.scaled(delta, p.pointee, at)?,
        };
        p.off = if negate {
            ScalarExpr::Sub(Box::new(p.off), Box::new(step))
        } else {
            ScalarExpr::Add(Box::new(p.off), Box::new(step))
        };
        Ok(p)
    }

    /// `index * sizeof(pointee)` as an `I64` expression.
    pub(super) fn scaled(&mut self, index: Node<'_>, pointee: E, at: Node<'_>) -> R<ScalarExpr> {
        let Some(size) = byte_size(pointee) else {
            return self.not_yet(at, format!("a pointer to {pointee:?} (no whole-byte size)"));
        };
        self.scaled_by(index, size, at)
    }

    /// `index * size` as an `I64` expression.
    pub(super) fn scaled_by(&mut self, index: Node<'_>, size: i64, at: Node<'_>) -> R<ScalarExpr> {
        let _ = at;
        let (i, it) = self.expr(index)?;
        if unpopped::types::int_range(it).is_none() {
            return self.outside(index, "a floating-point pointer offset");
        }
        let i = self.convert(i, it, E::I64, index)?;
        Ok(ScalarExpr::Mul(
            Box::new(i),
            Box::new(ScalarExpr::ConstInt(i128::from(size), E::I64)),
        ))
    }
}
