// SPDX-License-Identifier: MIT OR Apache-2.0
//! A NaN constant spelled by its bit pattern.
//!
//! The `NAN` macro leaves a NaN's sign and payload to the C implementation, so two
//! compilers may read the same constant as different bits. A C99 compound literal over a
//! union fixes them: the sign and payload an IR constant carries are the ones the program
//! sees. Every other constant keeps the shared decimal / `INFINITY` spelling.

use unpopped::backend::{Decline, DeclinedOp, Spelling, const_lit};

/// The spelling of a compute-dtype constant `v`; `f32` selects the 32-bit form.
///
/// An `f32` NaN is the 64-bit value narrowed, and it is declined by name when the narrowing
/// would lose payload bits (a signalling `f32` NaN widens to a quiet one, so the constant
/// cannot say which it was).
pub(crate) fn spell(v: f64, f32: bool) -> Spelling {
    if !v.is_nan() {
        return Spelling::Spelled(const_lit(v));
    }
    let bits = v.to_bits();
    if !f32 {
        return Spelling::Spelled(format!(
            "(union {{ unsigned long long u; double d; }}){{ 0x{bits:016x}ULL }}.d"
        ));
    }
    if bits & ((1 << 29) - 1) != 0 {
        return Spelling::Declined(Decline::UnsupportedOp {
            op: DeclinedOp::Constant,
            why: format!(
                "a float NaN constant (0x{bits:016x}) with payload bits below the float's width; \
                 only a quiet float NaN is spelled by bit pattern"
            ),
        });
    }
    let narrow =
        ((bits >> 32) as u32 & 0x8000_0000) | 0x7f80_0000 | ((bits >> 29) & 0x007f_ffff) as u32;
    Spelling::Spelled(format!(
        "(union {{ unsigned int u; float f; }}){{ 0x{narrow:08x}u }}.f"
    ))
}
