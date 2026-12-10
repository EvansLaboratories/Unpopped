// SPDX-License-Identifier: MIT OR Apache-2.0
//! The floating-point types that have a tangent, and typed constants. A tangent has the type of its value, and the IR
//! never converts implicitly, so every constant a derivative formula uses has to be made in that type.

use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr as E};
use unpopped::types::{Ty, infer_ty_in};
use unpopped_vocab::ElementKind;

use crate::{AutodiffError, Tangents};

/// Whether values of `k` are differentiated.
pub(crate) fn has_tangent(k: ElementKind) -> bool {
    use ElementKind as K;
    matches!(k, K::F16 | K::Bf16 | K::F32 | K::F64)
}

/// The conversion that carries a tangent to the float type `to`.
pub(crate) fn rounded(to: ElementKind) -> CastSpec {
    CastSpec {
        to,
        round: RoundMode::NearestEven,
        sat: Saturation::Wrap,
    }
}

impl Tangents {
    /// The type of the scalar float expression `e` of the original function.
    pub(crate) fn ty_of(&self, e: &E) -> Result<ElementKind, AutodiffError> {
        match infer_ty_in(e, self.compute, &self.tys) {
            Ok(Ty::Scalar(t)) => Ok(t),
            other => {
                let what = format!("an expression of type {other:?}");
                Err(AutodiffError::Unsupported(what))
            }
        }
    }

    /// The value `v` as an expression of type `ty`. `Const` has the compute type, so another type needs a conversion;
    /// an `F64` constant is spelled by its bits, because in an `F32` function a conversion would round it first.
    pub(crate) fn constant(&self, v: f64, ty: ElementKind) -> E {
        constant_in(self.compute, v, ty)
    }
}

/// The value `v` of float type `ty`, in a kernel whose compute type is `compute`.
pub(crate) fn constant_in(compute: ElementKind, v: f64, ty: ElementKind) -> E {
    if ty == compute {
        E::Const(v)
    } else if ty == ElementKind::F64 {
        let bits = E::ConstInt(i128::from(v.to_bits()), ElementKind::U64);
        E::Bitcast(Box::new(bits), ty)
    } else {
        E::Cast(Box::new(E::Const(v)), rounded(ty))
    }
}
