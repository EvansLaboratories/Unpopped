// SPDX-License-Identifier: MIT OR Apache-2.0
//! **An address kept as a buffer and an offset** (ROADMAP U115, `docs/design-u115-word-atomics.md`): the C idiom that
//! rounds a 16-bit element's address down to its 32-bit word.
//!
//! `uintptr_t a = reinterpret_cast<uintptr_t>(p);`, `(T*)(a & ~uintptr_t(3))` and `a & 2`, for a pointer `p` into one
//! buffer parameter the caller says is at least 4-byte aligned ([`super::LiftContext::with_buffer_alignment`]). The integer
//! itself never exists: `a` may only be masked in those two ways, so it cannot be stored, compared or returned, and every
//! other use declines. Without the claim the conversion is the general one (`pointer_values.rs`).

use super::pointer::{PBase, PtrVal};
use super::*;

/// The alignment a buffer needs for rounding its addresses down to a word to equal rounding its offsets down.
const WORD: u32 = 4;

impl<'s, 't> Walker<'s, 't> {
    /// The pointer whose address `v` is (`reinterpret_cast<uintptr_t>(p)` or `(uintptr_t)p`, `p` a plain name), when it
    /// points into a buffer the caller says is word aligned.
    pub(super) fn word_address(&mut self, v: Node<'_>) -> Option<PtrVal> {
        let (to, of) = match v.kind() {
            "cast_expression" => (
                text(v.child_by_field_name("type")?, self.src),
                v.child_by_field_name("value")?,
            ),
            "call_expression" => {
                let f = text(v.child_by_field_name("function")?, self.src);
                let to = f.strip_prefix("reinterpret_cast<")?.strip_suffix('>')?;
                let [of] = self.call_args(v)[..] else {
                    return None;
                };
                (to, of)
            }
            _ => return None,
        };
        if !matches!(self.ctype(to.trim()), Ok(E::U64 | E::I64)) || of.kind() != "identifier" {
            return None;
        }
        let p = self.pointer_named(text(of, self.src))?;
        let PBase::Buffer(b) = p.base else {
            return None;
        };
        let name = &self.params.get(b as usize)?.name;
        let aligned = *self.buffer_alignments.get(name)?;
        (aligned >= WORD && aligned % WORD == 0).then_some(p)
    }

    /// `n` without parentheses when it is `name & rhs` with `name` a kept address: the address and `rhs` without spaces.
    fn address_mask(&self, l: Node<'_>, r: Node<'_>) -> Option<(PtrVal, String)> {
        if l.kind() != "identifier" {
            return None;
        }
        let Some(Sym::Address(p)) = self.lookup(text(l, self.src)) else {
            return None;
        };
        let rhs: String = text(r, self.src).split_whitespace().collect();
        Some((p, rhs.replace("std::", "")))
    }

    /// `a & ~uintptr_t(3)` of a kept address: the same buffer at the offset rounded down to a word.
    pub(super) fn word_aligned_down(&self, mut n: Node<'_>) -> Option<PtrVal> {
        while n.kind() == "parenthesized_expression" {
            n = n.named_child(0)?;
        }
        if n.kind() != "binary_expression"
            || text(n.child_by_field_name("operator")?, self.src) != "&"
        {
            return None;
        }
        let (mut p, rhs) = self.address_mask(
            n.child_by_field_name("left")?,
            n.child_by_field_name("right")?,
        )?;
        if !matches!(rhs.as_str(), "~uintptr_t(3)" | "~(uintptr_t)3" | "~3") {
            return None;
        }
        let mask = ScalarExpr::ConstInt(-i128::from(WORD), E::I64);
        p.off = ScalarExpr::Binary(BinaryOp::BitAnd, Box::new(p.off), Box::new(mask));
        Some(p)
    }

    /// `a & 2` of a kept address: which half of its word the address is in.
    pub(super) fn word_half_bit(
        &mut self,
        l: Node<'_>,
        op: &str,
        r: Node<'_>,
    ) -> Option<R<(ScalarExpr, E)>> {
        if op != "&" {
            return None;
        }
        let (p, rhs) = self.address_mask(l, r)?;
        if !matches!(rhs.as_str(), "2" | "uintptr_t(2)" | "(uintptr_t)2") {
            return None;
        }
        let two = ScalarExpr::ConstInt(2, E::I64);
        let bit = ScalarExpr::Binary(BinaryOp::BitAnd, Box::new(p.off), Box::new(two));
        Some(self.convert(bit, E::I64, E::U64, l).map(|v| (v, E::U64)))
    }
}
