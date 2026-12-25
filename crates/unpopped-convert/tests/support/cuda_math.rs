// SPDX-License-Identifier: MIT OR Apache-2.0
//! The CUDA math-call tables the core used to ship (`unpopped::lift::{unary_fn, binary_fn}`, removed in I1 slice 2b), kept here so
//! the walkers' math-call tests keep their meaning: a test frontend supplies them through `Frontend::with_intrinsics`.
#![allow(dead_code)]

use unpopped::ir::{BinaryOp, UnaryOp};

/// CUDA unary math intrinsic → [`UnaryOp`], or `None` (unrecognized → residue).
///
/// `__expf` / `__logf` are deliberately absent: they are CUDA's fast-math
/// approximations, and the shared lowering spells `Exp`/`Log` as the accurate
/// `expf`/`logf`. Lifting them to `Exp`/`Log` would strip a numerics-changing
/// optimization silently (`docs/idiom-lifting-design.md` §2, rule 2), so they
/// refuse until an `Approx` qualifier can carry the source's choice.
pub(crate) fn cuda_unary(name: &str) -> Option<UnaryOp> {
    Some(match name {
        "expf" => UnaryOp::Exp,
        "logf" => UnaryOp::Log,
        "sqrtf" | "__fsqrt_rn" => UnaryOp::Sqrt,
        "rsqrtf" => UnaryOp::Rsqrt,
        "fabsf" | "fabs" | "abs" => UnaryOp::Abs,
        "tanhf" => UnaryOp::Tanh,
        "sinf" => UnaryOp::Sin,
        "cosf" => UnaryOp::Cos,
        "floorf" => UnaryOp::Floor,
        "ceilf" => UnaryOp::Ceil,
        "truncf" => UnaryOp::Trunc,
        "exp2f" => UnaryOp::Exp2,
        _ => return None,
    })
}

/// CUDA binary math intrinsic → [`BinaryOp`], or `None`. Note `fmaxf`/`fminf`
/// are IEEE NaN-**suppressing** ([`BinaryOp::FmaxIeee`]/`FminIeee`), distinct
/// from the NaN-propagating `Max`/`Min`.
pub(crate) fn cuda_binary(name: &str) -> Option<BinaryOp> {
    Some(match name {
        "fmaxf" | "fmax" => BinaryOp::FmaxIeee,
        "fminf" | "fmin" => BinaryOp::FminIeee,
        "pow" | "powf" => BinaryOp::Pow,
        "atan2f" => BinaryOp::Atan2,
        "copysignf" => BinaryOp::Copysign,
        _ => return None,
    })
}
