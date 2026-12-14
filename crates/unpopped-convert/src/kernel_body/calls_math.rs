// SPDX-License-Identifier: MIT OR Apache-2.0
//! The math, unary and binary intrinsic tables of the call walker (split out of `calls.rs`, ROADMAP U39 slice C2).

use super::*;

impl<'s, 't> Walker<'s, 't> {
    /// The type a math function computes at: the `f`-suffixed C names are `float`, the others take their argument's type.
    pub(super) fn math_type(name: &str, arg: E) -> E {
        let single = name.ends_with('f') && !matches!(name, "fabs" | "abs" | "erf" | "normcdf");
        if single && name != "__fsqrt_rn" {
            E::F32
        } else if super::int_range(arg).is_some() {
            // C promotes an integer argument of a `double` function to `double`
            E::F64
        } else {
            arg
        }
    }

    /// `fmaf(a, b, c)` in `float`; `fma(a, b, c)` in `float` when all three are, else in `double` (C++'s overloads).
    pub(super) fn fused_multiply_add(
        &mut self,
        n: Node<'_>,
        name: &str,
        args: &[Node<'_>],
    ) -> R<(ScalarExpr, E)> {
        let mut values = Vec::new();
        for a in args {
            values.push(self.expr(*a)?);
        }
        let single = name == "fmaf" || values.iter().all(|(_, t)| *t == E::F32);
        let to = if single { E::F32 } else { E::F64 };
        let mut converted = Vec::new();
        for ((v, t), a) in values.into_iter().zip(args) {
            converted.push(Box::new(self.convert(v, t, to, *a)?));
        }
        let mut it = converted.into_iter();
        let (Some(a), Some(b), Some(c)) = (it.next(), it.next(), it.next()) else {
            return self.not_yet(n, format!("`{name}` without three arguments"));
        };
        let e = ScalarExpr::Fma(a, b, c);
        let ty = self.ty_of(&e, n)?;
        Ok((e, ty))
    }

    /// A unary math function: the frontend's table, then the C library's other exact names (the `double` forms `exp`, `log`, `sqrt`,
    /// and the `f` and plain forms of `log1p`, `expm1`, `log2`, `log10`, the inverse and hyperbolic trigonometry, `cbrt`, `erf`, `erfc`,
    /// `lgamma`, and `rint`/`nearbyint`, which round to nearest even like `UnaryOp::Round`), and the libm set of U44: `round`/`roundf` is
    /// [`UnaryOp::RoundAway`] (ties **away** from zero, never `Round`, which is `rint`), with `erfinv`, `erfcinv`, `erfcx`, `normcdf`,
    /// `normcdfinv`, `tgamma`, `sinpi`, `cospi`, `j0`, `j1`, `y0`, `y1` and `cyl_bessel_i0`/`i1`. The fast-math `__sinf` family is not here (see `fast_math`).
    pub(super) fn unary_op(&self, name: &str) -> Option<UnaryOp> {
        if let Some(op) = (self.unary_fn)(name) {
            return Some(op);
        }
        let base = match name.strip_suffix('f') {
            Some(b) if !matches!(b, "" | "er" | "ab") => b,
            _ => name,
        };
        // a name that ends in `f` without being the single-precision form (`normcdf` is the `double` function) is tried whole
        if let Some(op) = Self::libm_unary(base).or_else(|| Self::libm_unary(name)) {
            return Some(op);
        }
        Some(match base {
            "exp" => UnaryOp::Exp,
            "log" => UnaryOp::Log,
            "sqrt" => UnaryOp::Sqrt,
            "rsqrt" => UnaryOp::Rsqrt,
            "tanh" => UnaryOp::Tanh,
            "sin" => UnaryOp::Sin,
            "cos" => UnaryOp::Cos,
            "floor" => UnaryOp::Floor,
            "ceil" => UnaryOp::Ceil,
            "trunc" => UnaryOp::Trunc,
            "exp2" => UnaryOp::Exp2,
            "expm1" => UnaryOp::Expm1,
            "log2" => UnaryOp::Log2,
            "log10" => UnaryOp::Log10,
            "log1p" => UnaryOp::Log1p,
            "sinh" => UnaryOp::Sinh,
            "cosh" => UnaryOp::Cosh,
            "tan" => UnaryOp::Tan,
            "asin" => UnaryOp::Asin,
            "acos" => UnaryOp::Acos,
            "atan" => UnaryOp::Atan,
            "asinh" => UnaryOp::Asinh,
            "acosh" => UnaryOp::Acosh,
            "atanh" => UnaryOp::Atanh,
            "cbrt" => UnaryOp::Cbrt,
            "erf" => UnaryOp::Erf,
            "erfc" => UnaryOp::Erfc,
            "lgamma" => UnaryOp::Lgamma,
            "rint" | "nearbyint" => UnaryOp::Round,
            _ => return None,
        })
    }

    /// The unary members added by U44, by their C names without the `f` suffix.
    pub(super) fn libm_unary(base: &str) -> Option<UnaryOp> {
        Some(match base {
            "round" => UnaryOp::RoundAway,
            "erfinv" => UnaryOp::Erfinv,
            "erfcinv" => UnaryOp::Erfcinv,
            "erfcx" => UnaryOp::Erfcx,
            "normcdf" => UnaryOp::Normcdf,
            "normcdfinv" => UnaryOp::Normcdfinv,
            "tgamma" => UnaryOp::Tgamma,
            "sinpi" => UnaryOp::Sinpi,
            "cospi" => UnaryOp::Cospi,
            "j0" => UnaryOp::J0,
            "j1" => UnaryOp::J1,
            "y0" => UnaryOp::Y0,
            "y1" => UnaryOp::Y1,
            "cyl_bessel_i0" => UnaryOp::CylBesselI0,
            "cyl_bessel_i1" => UnaryOp::CylBesselI1,
            _ => return None,
        })
    }

    pub(super) fn math_unary(
        &mut self,
        n: Node<'_>,
        name: &str,
        a: Node<'_>,
    ) -> R<(ScalarExpr, E)> {
        let Some(op) = self.unary_op(name) else {
            return self.not_yet(n, self.unexpanded_or(name, format!("a call to `{name}`")));
        };
        let (v, t) = self.expr(a)?;
        let at = Self::math_type(name, t);
        let v = self.convert(v, t, at, a)?;
        let e = ScalarExpr::Unary(op, Box::new(v));
        let ty = self.ty_of(&e, n)?;
        Ok((e, ty))
    }

    /// A two-argument math function: the frontend's table, then the C library's exact `fmod` (`RemTrunc`, sign of the dividend),
    /// `atan2`, `copysign` and `nextafter`, each in its `f` and plain spelling.
    pub(super) fn binary_op(&self, name: &str) -> Option<BinaryOp> {
        if let Some(op) = (self.binary_fn)(name) {
            return Some(op);
        }
        let base = name.strip_suffix('f').unwrap_or(name);
        Some(match base {
            // U44: `ldexp`, `scalbn` and `scalbln` take an `int` exponent, which `math_binary` converts to the float type as a `Cast`
            // from the integer (the form `check_kernel` accepts); `jn` and `yn` carry their integer order the same way
            "hypot" => BinaryOp::Hypot,
            "rhypot" => BinaryOp::Rhypot,
            "ldexp" | "scalbn" | "scalbln" => BinaryOp::Ldexp,
            "remainder" => BinaryOp::RemIeee,
            "fdim" => BinaryOp::Fdim,
            "jn" => BinaryOp::Jn,
            "yn" => BinaryOp::Yn,
            "fmod" => BinaryOp::RemTrunc,
            "atan2" => BinaryOp::Atan2,
            "copysign" => BinaryOp::Copysign,
            "nextafter" => BinaryOp::Nextafter,
            _ => return None,
        })
    }

    /// `__float_as_int(x)`, `__int_as_float(i)` and the `uint`, `double`/`longlong` forms: the same bits at the other type.
    pub(super) fn bitcast_intrinsic(
        &mut self,
        n: Node<'_>,
        name: &str,
    ) -> Option<R<(ScalarExpr, E)>> {
        let (from, to) = match name {
            "__float_as_int" => (E::F32, E::I32),
            "__float_as_uint" => (E::F32, E::U32),
            "__int_as_float" => (E::I32, E::F32),
            "__uint_as_float" => (E::U32, E::F32),
            "__double_as_longlong" => (E::F64, E::I64),
            "__longlong_as_double" => (E::I64, E::F64),
            "__ushort_as_half" => (E::U16, E::F16),
            "__half_as_ushort" => (E::F16, E::U16),
            "__short_as_half" => (E::I16, E::F16),
            "__half_as_short" => (E::F16, E::I16),
            "__ushort_as_bfloat16" => (E::U16, E::Bf16),
            "__bfloat16_as_ushort" => (E::Bf16, E::U16),
            "__short_as_bfloat16" => (E::I16, E::Bf16),
            "__bfloat16_as_short" => (E::Bf16, E::I16),
            _ => return None,
        };
        let args = self.call_args(n);
        let [a] = args.as_slice() else {
            return Some(self.not_yet(n, format!("`{name}` with {} argument(s)", args.len())));
        };
        Some((|| {
            let (v, t) = self.expr(*a)?;
            let v = self.convert(v, t, from, *a)?;
            Ok((ScalarExpr::Bitcast(Box::new(v), to), to))
        })())
    }

    pub(super) fn math_binary(
        &mut self,
        n: Node<'_>,
        name: &str,
        a: Node<'_>,
        b: Node<'_>,
    ) -> R<(ScalarExpr, E)> {
        let Some(op) = self.binary_op(name) else {
            return self.not_yet(n, self.unexpanded_or(name, format!("a call to `{name}`")));
        };
        let (x, xt) = self.expr(a)?;
        let (y, yt) = self.expr(b)?;
        let common = self.common_type(xt, yt, n)?;
        let at = Self::math_type(name, common);
        let x = self.convert(x, xt, at, a)?;
        let y = self.convert(y, yt, at, b)?;
        let e = ScalarExpr::Binary(op, Box::new(x), Box::new(y));
        let ty = self.ty_of(&e, n)?;
        Ok((e, ty))
    }
}
