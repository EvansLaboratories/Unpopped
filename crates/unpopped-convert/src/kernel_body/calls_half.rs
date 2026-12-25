// SPDX-License-Identifier: MIT OR Apache-2.0
//! The half, rounded, fast-math and conversion intrinsics of the call walker (split out of `calls.rs`, ROADMAP U39 slice C2).

use super::*;
use unpopped::ir::{ApproxSpelling, QualOp};

impl<'s, 't> Walker<'s, 't> {
    /// `__float2int_rn(x)` and the rest of the CUDA conversion intrinsics `__{float,double}2{int,uint,ll,ull}_{rn,rz,rd,ru}` and
    /// `__{int,uint,ll,ull}2{float,double,half,bfloat16}_{rn,rz,rd,ru}`, `__double2half` and `__double2bfloat16`: one
    /// [`ScalarExpr::Cast`] with the named rounding. Float to integer
    /// clamps to the integer's range (NaN gives 0), as the intrinsic does. `None` when `name` is not one.
    pub(super) fn convert_intrinsic(
        &mut self,
        call: Node<'_>,
        name: &str,
    ) -> Option<R<(ScalarExpr, E)>> {
        let (from, to, round) = conversion_intrinsic(name)?;
        let args = self.call_args(call);
        let [x] = args.as_slice() else {
            return Some(self.not_yet(call, format!("`{name}` with {} argument(s)", args.len())));
        };
        Some((|| {
            let (e, t) = self.expr(*x)?;
            let e = self.convert(e, t, from, *x)?;
            let sat = if int_range(to).is_some() {
                Saturation::Clamp
            } else {
                Saturation::Wrap
            };
            Ok((
                ScalarExpr::Cast(Box::new(e), CastSpec { to, round, sat }),
                to,
            ))
        })())
    }

    /// `__fadd_rn(a, b)` and the other rounding-named arithmetic intrinsics (`__f{add,sub,mul,div,rcp,sqrt,maf}_{rn,rz,rd,ru}`,
    /// and the double `__d{add,sub,mul,div,sqrt}_*` and `__fma_*`): the plain operation wrapped in `Qualified` with that rounding, which also keeps
    /// a compiler from contracting it. A direction the operation does not take (`__frcp_rz`) declines. `None` when `name` is not one.
    pub(super) fn rounded_arithmetic(
        &mut self,
        call: Node<'_>,
        name: &str,
    ) -> Option<R<(ScalarExpr, E)>> {
        let (op, ty, round) = rounded_intrinsic(name)?;
        if round != RoundMode::NearestEven && !op.takes_directed_round() {
            return Some(self.not_yet(
                call,
                format!("`{name}`: that operation takes no rounding but to nearest"),
            ));
        }
        let args = self.call_args(call);
        if args.len() != op.arity() {
            return Some(self.not_yet(call, format!("`{name}` with {} argument(s)", args.len())));
        }
        Some((|| {
            let mut v = Vec::new();
            for a in &args {
                let (e, t) = self.expr(*a)?;
                v.push(Box::new(self.convert(e, t, ty, *a)?));
            }
            let mut it = v.into_iter();
            let (a, b, c) = (it.next(), it.next(), it.next());
            let plain = match (op, a, b, c) {
                (QualOp::Add, Some(a), Some(b), _) => ScalarExpr::Add(a, b),
                (QualOp::Sub, Some(a), Some(b), _) => ScalarExpr::Sub(a, b),
                (QualOp::Mul, Some(a), Some(b), _) => ScalarExpr::Mul(a, b),
                (QualOp::Div, Some(a), Some(b), _) => ScalarExpr::Div(a, b),
                (QualOp::Fma, Some(a), Some(b), Some(c)) => ScalarExpr::Fma(a, b, c),
                (QualOp::Sqrt, Some(x), _, _) => ScalarExpr::Unary(UnaryOp::Sqrt, x),
                (QualOp::Recip, Some(x), _, _) => ScalarExpr::Unary(UnaryOp::Recip, x),
                _ => return self.not_yet(call, format!("`{name}`")),
            };
            let n = unpopped::ir::Numerics {
                round,
                ..unpopped::ir::Numerics::default()
            };
            Ok((ScalarExpr::Qualified(Box::new(plain), n), ty))
        })())
    }

    /// The CUDA fast-math intrinsics, written as the hardware sequences they are: `__expf(x)` is `ex2.approx(x * log2 e)`,
    /// `__exp10f` the same with `log2 10`, `__log2f` is `lg2.approx(x)`, `__logf` and `__log10f` scale that by `ln 2` and
    /// `log10 2`, `__powf(x, y)` is `ex2.approx(y * lg2.approx(x))`, `__fdividef(a, b)` an approximate divide, `__cosf(x)` an approximate cosine and `__sinf(x)` an approximate sine (each checked on `[-pi, pi]` only), `__tanf(x)` an approximate tangent (checked on `[-pi/4, pi/4]` only). Each single-node result is the oracle's `approx` node (within a few ulp of exact; `__powf` composes two and no bound is stated for it),
    /// which is the contract of the intrinsic. `None` when `name` is not one.
    pub(super) fn fast_math(&mut self, call: Node<'_>, name: &str) -> Option<R<(ScalarExpr, E)>> {
        let arity = match name {
            "__expf" | "__exp10f" | "__log2f" | "__logf" | "__log10f" | "__cosf" | "__sinf"
            | "__tanf" => 1,
            "__fdividef" | "__powf" => 2,
            _ => return None,
        };
        let args = self.call_args(call);
        if args.len() != arity {
            return Some(self.not_yet(call, format!("`{name}` with {} argument(s)", args.len())));
        }
        Some(self.fast_math_value(call, name, &args))
    }

    /// An `f32` constant: a `Const` is typed at the kernel's compute type, so in a `double` kernel it is cast to `f32`, as
    /// `number` does for `0.5f`, or the product with the `f32` argument is a type mismatch.
    fn f32_const(&self, x: f32, at: Node<'_>) -> R<Box<ScalarExpr>> {
        let e = ScalarExpr::Const(f64::from(x));
        Ok(Box::new(if self.compute == E::F32 {
            e
        } else {
            self.convert(e, self.compute, E::F32, at)?
        }))
    }

    /// Each argument evaluated and converted to `f32`, in order.
    fn f32_arguments(&mut self, args: &[Node<'_>]) -> R<Vec<ScalarExpr>> {
        let mut v = Vec::new();
        for a in args {
            let (e, t) = self.expr(*a)?;
            v.push(self.convert(e, t, E::F32, *a)?);
        }
        Ok(v)
    }

    /// One fast-math intrinsic over its f32 arguments: the oracle's `approx` node, within a few ulp of exact.
    pub(super) fn fast_math_value(
        &mut self,
        call: Node<'_>,
        name: &str,
        args: &[Node<'_>],
    ) -> R<(ScalarExpr, E)> {
        use std::f32::consts as k;
        let v = self.f32_arguments(args)?;
        // the node names the intrinsic it came from (ROADMAP U37)
        // `__powf` is two approximate nodes and no one of them is the intrinsic, so neither records a spelling
        let spelling = (name != "__powf").then(|| approx_spelling(name));
        let approx = || unpopped::ir::Numerics {
            approx: true,
            spelling,
            ..unpopped::ir::Numerics::default()
        };
        let c = |x: f32| self.f32_const(x, call);
        let un = |op, x: ScalarExpr| {
            ScalarExpr::Qualified(Box::new(ScalarExpr::Unary(op, Box::new(x))), approx())
        };
        let mut it = v.into_iter();
        let (a, b) = (it.next(), it.next());
        let e = match (name, a, b) {
            ("__expf", Some(x), _) => {
                un(UnaryOp::Exp2, ScalarExpr::Mul(Box::new(x), c(k::LOG2_E)?))
            }
            ("__exp10f", Some(x), _) => {
                un(UnaryOp::Exp2, ScalarExpr::Mul(Box::new(x), c(k::LOG2_10)?))
            }
            ("__log2f", Some(x), _) => un(UnaryOp::Log2, x),
            ("__cosf", Some(x), _) => un(UnaryOp::Cos, x),
            ("__sinf", Some(x), _) => un(UnaryOp::Sin, x),
            ("__tanf", Some(x), _) => un(UnaryOp::Tan, x),
            ("__logf", Some(x), _) => ScalarExpr::Mul(Box::new(un(UnaryOp::Log2, x)), c(k::LN_2)?),
            ("__log10f", Some(x), _) => {
                ScalarExpr::Mul(Box::new(un(UnaryOp::Log2, x)), c(k::LOG10_2)?)
            }
            // CUDA defines it as `__exp2f(y * __log2f(x))`, so a negative base is NaN as it is there
            ("__powf", Some(x), Some(y)) => un(
                UnaryOp::Exp2,
                ScalarExpr::Mul(Box::new(y), Box::new(un(UnaryOp::Log2, x))),
            ),
            ("__fdividef", Some(x), Some(y)) => ScalarExpr::Qualified(
                Box::new(ScalarExpr::Div(Box::new(x), Box::new(y))),
                approx(),
            ),
            _ => return self.not_yet(call, format!("`{name}`")),
        };
        Ok((e, E::F32))
    }

    /// The scalar half intrinsics `__habs`, `__hisnan`, `__hadd`, `__hsub`, `__hmul` and the comparisons `__heq`/`__hne`/`__hlt`/`__hle`/
    /// `__hgt`/`__hge`, on `half` or `__nv_bfloat16` values. Each works at f32 (widening a half is exact) and narrows the result back:
    /// for `+`, `-`, `*` the f32 result rounded to half equals the half operation's (a 24-bit significand is at least 2 * 11 + 2, so
    /// double rounding cannot differ); an f32 fma then a narrowing is not the fused half operation, so `__hfma` is worked at the 16-bit
    /// type. `None` when `name` is not one.
    pub(super) fn half_intrinsic(
        &mut self,
        call: Node<'_>,
        name: &str,
    ) -> Option<R<(ScalarExpr, E)>> {
        let arity = match name {
            "__habs" | "__hisnan" => 1,
            "__hadd" | "__hsub" | "__hmul" | "__heq" | "__hne" | "__hlt" | "__hle" | "__hgt"
            | "__hge" => 2,
            "__hfma" => 3,
            _ => return None,
        };
        let args = self.call_args(call);
        if args.len() != arity {
            return Some(self.not_yet(call, format!("`{name}` with {} argument(s)", args.len())));
        }
        if name == "__hfma" {
            return Some(self.half_fma(call, &args));
        }
        Some(self.half_intrinsic_value(call, name, &args))
    }

    /// `__hfma(a, b, c)`: an `Fma` of the 16-bit values themselves, so it rounds once at that type (never an f32 fma narrowed).
    fn half_fma(&mut self, call: Node<'_>, args: &[Node<'_>]) -> R<(ScalarExpr, E)> {
        let mut vals = Vec::new();
        for a in args {
            let (e, t) = self.expr(*a)?;
            if !matches!(t, E::F16 | E::Bf16) {
                return self.not_yet(
                    *a,
                    format!("`__hfma` of a {t:?} value (it takes a half or bfloat16)"),
                );
            }
            vals.push((e, t));
        }
        let Ok([(a, ta), (b, tb), (c, tc)]) = <[(ScalarExpr, E); 3]>::try_from(vals) else {
            return self.not_yet(call, "`__hfma` without three arguments");
        };
        if ta != tb || ta != tc {
            return self.not_yet(call, "`__hfma` of two different half types");
        }
        Ok((ScalarExpr::Fma(Box::new(a), Box::new(b), Box::new(c)), ta))
    }

    /// The `__h*` intrinsic's arguments widened to f32, and their common half type.
    pub(super) fn half_operands(
        &mut self,
        call: Node<'_>,
        name: &str,
        args: &[Node<'_>],
    ) -> R<(Vec<(ScalarExpr, E)>, E)> {
        let mut vals = Vec::new();
        let mut half = None;
        for a in args {
            let (e, t) = self.expr(*a)?;
            if !matches!(t, E::F16 | E::Bf16) {
                return self.not_yet(
                    *a,
                    format!("`{name}` of a {t:?} value (it takes a half or bfloat16)"),
                );
            }
            if half.is_some_and(|h| h != t) {
                return self.not_yet(call, format!("`{name}` of two different half types"));
            }
            half = Some(t);
            vals.push((self.convert(e, t, E::F32, *a)?, E::F32));
        }
        Ok((vals, half.expect("an intrinsic with an argument")))
    }

    /// One `__h*` intrinsic over its half arguments, computed in f32 and narrowed back where it yields a half.
    pub(super) fn half_intrinsic_value(
        &mut self,
        call: Node<'_>,
        name: &str,
        args: &[Node<'_>],
    ) -> R<(ScalarExpr, E)> {
        let (vals, half) = self.half_operands(call, name, args)?;
        let mut it = vals.into_iter();
        let (x, y) = (it.next().expect("one argument"), it.next());
        match (name, y) {
            ("__habs", None) => {
                let abs = ScalarExpr::Unary(UnaryOp::Abs, Box::new(x.0));
                Ok((self.convert(abs, E::F32, half, call)?, half))
            }
            ("__hisnan", None) => self.binary("!=", x.clone(), x, call),
            (op, Some(y)) => {
                let sym = match op {
                    "__hadd" => "+",
                    "__hsub" => "-",
                    "__hmul" => "*",
                    "__heq" => "==",
                    "__hne" => "!=",
                    "__hlt" => "<",
                    "__hle" => "<=",
                    "__hgt" => ">",
                    _ => ">=",
                };
                let r = self.binary(sym, x, y, call)?;
                if matches!(op, "__hadd" | "__hsub" | "__hmul") {
                    Ok((self.convert(r.0, E::F32, half, call)?, half))
                } else {
                    Ok(r)
                }
            }
            _ => self.not_yet(call, format!("`{name}`")),
        }
    }

    /// `__half2float(h)`, `__bfloat162float(b)` (exact widening) and `__float2half[_rn|_rz|_rd|_ru](f)`,
    /// `__float2bfloat16[_rn|_rz|_rd|_ru](f)` (the named rounding, nearest even when unnamed): one `Cast`. The widening takes only an argument of the 16-bit type it names (C would not compile any
    /// other); a narrowing overflows to infinity, as the intrinsic does. `None` when `name` is not one.
    pub(super) fn half_conversion(
        &mut self,
        call: Node<'_>,
        name: &str,
    ) -> Option<R<(ScalarExpr, E)>> {
        let (from, to, round) = half_cast_shape(name)?;
        let args = self.call_args(call);
        let [x] = args.as_slice() else {
            return Some(self.not_yet(call, format!("`{name}` with {} argument(s)", args.len())));
        };
        Some((|| {
            let (e, t) = self.expr(*x)?;
            if let Some(want) = from
                && t != want
            {
                return self.not_yet(*x, format!("`{name}` of a {t:?} value (it takes {want:?})"));
            }
            let e = if from.is_none() {
                self.convert(e, t, E::F32, *x)?
            } else {
                e
            };
            let spec = CastSpec {
                to,
                round,
                sat: Saturation::Wrap,
            };
            Ok((ScalarExpr::Cast(Box::new(e), spec), to))
        })())
    }

    /// The 2-byte lane type of a two-lane packed value: a bfloat162 local, a bfloat162 packing call, or an arithmetic call over one;
    /// a half2 otherwise.
    fn packed_elem(&mut self, n: Node<'_>) -> E {
        if n.kind() == "identifier" {
            return match self.vector_named(text(n, self.src)) {
                Some(Sym::Vector(_, E::Bf16, 2)) => E::Bf16,
                _ => E::F16,
            };
        }
        if n.kind() == "subscript_expression" {
            return self.element_lane_type(n);
        }
        let callee = n.child_by_field_name("function").map(|f| text(f, self.src));
        match callee {
            Some("__floats2bfloat162_rn" | "__halves2bfloat162") => E::Bf16,
            Some("__hadd2" | "__hsub2" | "__hmul2" | "__hfma2") => {
                match self.call_args(n).first() {
                    Some(a) => self.packed_elem(*a),
                    None => E::F16,
                }
            }
            _ => E::F16,
        }
    }

    /// The lane type of `p[i]` where `p` points at 2-lane 2-byte floats: `Bf16` for a `__nv_bfloat162*`, else `F16`.
    fn element_lane_type(&mut self, n: Node<'_>) -> E {
        let Some(base) = n.child_by_field_name("argument") else {
            return E::F16;
        };
        // only the type is wanted: what reading the pointer hoisted is dropped, the lane read makes it again
        let hoisted = self.hoisted.len();
        let ptr = self.ptr_expr(base);
        self.hoisted.truncate(hoisted);
        match ptr {
            Ok(Some(p)) if p.pointee == E::Bf16 && p.lanes == 2 => E::Bf16,
            _ => E::F16,
        }
    }

    /// `__low2half(h)`, `__high2half(h)` (a lane of a `half2`, as `half`) and `__low2float(h)`, `__high2float(h)` (as `float`).
    /// `None` when `name` is not one.
    pub(super) fn half2_lane(&mut self, call: Node<'_>, name: &str) -> Option<R<(ScalarExpr, E)>> {
        let (lane, to) = match name {
            "__low2half" => (0, E::F16),
            "__high2half" => (1, E::F16),
            "__low2bfloat16" => (0, E::Bf16),
            "__high2bfloat16" => (1, E::Bf16),
            "__low2float" => (0, E::F32),
            "__high2float" => (1, E::F32),
            _ => return None,
        };
        let args = self.call_args(call);
        let [x] = args.as_slice() else {
            return Some(self.not_yet(call, format!("`{name}` with {} argument(s)", args.len())));
        };
        Some((|| {
            // the 2-byte lane type is the argument's own
            let from = self.packed_elem(*x);
            let mut lanes = self.vector_value(*x, (from, 2))?;
            let v = lanes.swap_remove(lane);
            if to == from {
                return Ok((v, from));
            }
            let spec = CastSpec {
                to,
                round: RoundMode::NearestEven,
                sat: Saturation::Wrap,
            };
            Ok((ScalarExpr::Cast(Box::new(v), spec), to))
        })())
    }

    /// `isnan(x)`, `isinf(x)`, `isfinite(x)` on a float: `x != x`; `|x| == inf`; `x - x == 0` (NaN and infinity both make
    /// `x - x` not equal to zero). `None` when `name` is not one.
    pub(super) fn float_class(&mut self, call: Node<'_>, name: &str) -> Option<R<(ScalarExpr, E)>> {
        if !matches!(name, "isnan" | "isinf" | "isfinite") {
            return None;
        }
        let args = self.call_args(call);
        let [x] = args.as_slice() else {
            return Some(self.not_yet(call, format!("`{name}` with {} argument(s)", args.len())));
        };
        Some((|| {
            let (e, t) = self.expr(*x)?;
            if !matches!(t, E::F32 | E::F64) {
                return self.not_yet(
                    *x,
                    format!("`{name}` of a {t:?} value (it takes a float or double)"),
                );
            }
            let x2 = || (e.clone(), t);
            match name {
                "isnan" => self.binary("!=", x2(), x2(), call),
                "isinf" => {
                    let abs = ScalarExpr::Unary(UnaryOp::Abs, Box::new(e.clone()));
                    // a constant is of the kernel's compute type: converted to the operand's (`double` in a `float` kernel)
                    let inf = ScalarExpr::Const(f64::INFINITY);
                    let inf = self.convert(inf, self.compute, t, call)?;
                    self.binary("==", (abs, t), (inf, t), call)
                }
                _ => {
                    let diff = self.binary("-", x2(), x2(), call)?;
                    let zero = self.zero_of(t, call)?;
                    self.binary("==", diff, (zero, t), call)
                }
            }
        })())
    }
}

/// The source type a `half`/`bfloat16` conversion takes (`None` for a narrowing, which takes a `float`), its destination
/// and its rounding. The widenings are exact, so their rounding is never read.
fn half_cast_shape(name: &str) -> Option<(Option<E>, E, RoundMode)> {
    match name {
        "__half2float" => return Some((Some(E::F16), E::F32, RoundMode::NearestEven)),
        "__bfloat162float" => return Some((Some(E::Bf16), E::F32, RoundMode::NearestEven)),
        _ => {}
    }
    let (to, suffix) = match name.strip_prefix("__float2half") {
        Some(rest) => (E::F16, rest),
        None => (E::Bf16, name.strip_prefix("__float2bfloat16")?),
    };
    let round = match suffix {
        "" | "_rn" => RoundMode::NearestEven,
        "_rz" => RoundMode::TowardZero,
        "_rd" => RoundMode::TowardNegInf,
        "_ru" => RoundMode::TowardPosInf,
        _ => return None,
    };
    Some((None, to, round))
}

/// The source type, destination type and rounding of a CUDA conversion intrinsic name.
pub(crate) fn conversion_intrinsic(name: &str) -> Option<(E, E, RoundMode)> {
    let rest = name.strip_prefix("__")?;
    // no rounding in the name: to nearest even, in one step from the double
    match rest {
        "double2half" => return Some((E::F64, E::F16, RoundMode::NearestEven)),
        "double2bfloat16" => return Some((E::F64, E::Bf16, RoundMode::NearestEven)),
        _ => {}
    }
    let (kinds, mode) = rest.rsplit_once('_')?;
    let round = match mode {
        "rn" => RoundMode::NearestEven,
        "rz" => RoundMode::TowardZero,
        "rd" => RoundMode::TowardNegInf,
        "ru" => RoundMode::TowardPosInf,
        _ => return None,
    };
    let (a, b) = kinds.split_once('2')?;
    let ty = |s: &str| {
        Some(match s {
            "float" => E::F32,
            "double" => E::F64,
            "int" => E::I32,
            "uint" => E::U32,
            "ll" => E::I64,
            "ull" => E::U64,
            _ => return None,
        })
    };
    let from = ty(a)?;
    // an integer to a 16-bit float (`__int2bfloat16_rn`): one rounding, from the integer
    let narrow = match b {
        "half" => Some(E::F16),
        "bfloat16" => Some(E::Bf16),
        _ => None,
    };
    if let Some(to) = narrow {
        return int_range(from).is_some().then_some((from, to, round));
    }
    let to = ty(b)?;
    // exactly one side is a float
    (matches!(from, E::F32 | E::F64) != matches!(to, E::F32 | E::F64)).then_some((from, to, round))
}

/// The operation, element type and rounding of a rounding-named arithmetic intrinsic (`__fadd_rn`, `__fmul_rz`, `__fmaf_rd`).
pub(crate) fn rounded_intrinsic(name: &str) -> Option<(QualOp, E, RoundMode)> {
    let rest = name.strip_prefix("__")?;
    let (stem, mode) = rest.rsplit_once('_')?;
    let round = match mode {
        "rn" => RoundMode::NearestEven,
        "rz" => RoundMode::TowardZero,
        "rd" => RoundMode::TowardNegInf,
        "ru" => RoundMode::TowardPosInf,
        _ => return None,
    };
    let (op, ty) = match stem {
        "fadd" => (QualOp::Add, E::F32),
        "fsub" => (QualOp::Sub, E::F32),
        "fmul" => (QualOp::Mul, E::F32),
        "fdiv" => (QualOp::Div, E::F32),
        "frcp" => (QualOp::Recip, E::F32),
        "fsqrt" => (QualOp::Sqrt, E::F32),
        "fmaf" => (QualOp::Fma, E::F32),
        // the double names (ROADMAP U43b): the six operations the checker takes at f64
        "dadd" => (QualOp::Add, E::F64),
        "dsub" => (QualOp::Sub, E::F64),
        "dmul" => (QualOp::Mul, E::F64),
        "ddiv" => (QualOp::Div, E::F64),
        "dsqrt" => (QualOp::Sqrt, E::F64),
        "fma" => (QualOp::Fma, E::F64),
        _ => return None,
    };
    Some((op, ty, round))
}

/// The spelling an approximate fast-math node records: the intrinsic it came from.
pub(crate) fn approx_spelling(name: &str) -> ApproxSpelling {
    match name {
        "__expf" => ApproxSpelling::Expf,
        "__exp10f" => ApproxSpelling::Exp10f,
        "__log2f" => ApproxSpelling::Log2f,
        "__logf" => ApproxSpelling::Logf,
        "__log10f" => ApproxSpelling::Log10f,
        "__cosf" => ApproxSpelling::Cosf,
        "__sinf" => ApproxSpelling::Sinf,
        "__tanf" => ApproxSpelling::Tanf,
        _ => ApproxSpelling::Fdividef,
    }
}
