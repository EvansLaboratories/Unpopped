// SPDX-License-Identifier: MIT OR Apache-2.0
//! A math function on a `double` value in a kernel whose compute dtype is not F64. This emitter picks a `<math.h>` spelling from
//! the compute dtype, so it would print the `float` form (`sqrtf`, `fmaf`, `powf`) and narrow the value: it refuses instead.

use unpopped::ir::{BinaryOp, ScalarExpr, UnaryOp};
use unpopped::types::{self, Ty};
use unpopped_vocab::ElementKind;

/// Does `e` hold a `float`-spelled math operation whose value is F64?
pub(crate) fn narrows_a_double(e: &ScalarExpr, compute: ElementKind, locals: &[Ty]) -> bool {
    if compute == ElementKind::F64 {
        return false;
    }
    if is_math(e) && types::infer_ty_in(e, compute, locals) == Ok(Ty::Scalar(ElementKind::F64)) {
        return true;
    }
    let mut found = false;
    // the rewrite is discarded: `map_children` is the walk
    let _ = types::map_children::<()>(e, &mut |c| {
        found |= narrows_a_double(c, compute, locals);
        Ok(c.clone())
    });
    found
}

/// An operation spelled as a call whose name carries its precision. Negation and the comparisons are C operators.
fn is_math(e: &ScalarExpr) -> bool {
    match e {
        ScalarExpr::Unary(op, _) => *op != UnaryOp::Neg,
        ScalarExpr::Binary(op, ..) => !matches!(
            op,
            BinaryOp::CmpEq
                | BinaryOp::CmpNe
                | BinaryOp::CmpLt
                | BinaryOp::CmpLe
                | BinaryOp::CmpGt
                | BinaryOp::CmpGe
        ),
        ScalarExpr::Fma(..) => true,
        _ => false,
    }
}
