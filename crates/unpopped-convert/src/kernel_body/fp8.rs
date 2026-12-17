// SPDX-License-Identifier: MIT OR Apache-2.0
//! `__nv_cvt_fp8_to_halfraw(byte, __NV_E4M3)`: the exact widening of an OCP E4M3 byte to a half, as ONE `Cast` of the byte
//! reinterpreted as `Fp8E4M3FN` (a `Bitcast`, no arithmetic). Only the E4M3 format and only a byte argument lift; the narrowing
//! conversions (`__nv_cvt_float_to_fp8` and the like), the E5M2 format and the packed forms decline by name, as does everything
//! else of the `__nv_fp8` family. The lifted value is the half the intrinsic returns: `__half_raw` is read as a half.

use super::*;

impl<'s, 't> Walker<'s, 't> {
    /// `__nv_cvt_fp8_to_halfraw(x, __NV_E4M3)`; `None` when `name` is not that intrinsic.
    pub(super) fn fp8_widening(
        &mut self,
        call: Node<'_>,
        name: &str,
    ) -> Option<R<(ScalarExpr, E)>> {
        if name != "__nv_cvt_fp8_to_halfraw" {
            return None;
        }
        let args = self.call_args(call);
        let [x, format] = args.as_slice() else {
            return Some(self.not_yet(call, format!("`{name}` with {} argument(s)", args.len())));
        };
        Some((|| {
            if text(*format, self.src) != "__NV_E4M3" {
                return self.not_yet(
                    *format,
                    format!("`{name}` of a format other than `__NV_E4M3`"),
                );
            }
            let (byte, t) = self.expr(*x)?;
            if t != E::U8 {
                return self.not_yet(*x, format!("`{name}` of a {t:?} value (it takes a byte)"));
            }
            let fp8 = ScalarExpr::Bitcast(Box::new(byte), E::Fp8E4M3FN);
            let spec = CastSpec {
                to: E::F16,
                round: RoundMode::NearestEven,
                sat: Saturation::Wrap,
            };
            Ok((ScalarExpr::Cast(Box::new(fp8), spec), E::F16))
        })())
    }
}
