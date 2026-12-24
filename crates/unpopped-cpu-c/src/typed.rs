// SPDX-License-Identifier: MIT OR Apache-2.0
//! The cpu_c spellings of [`ScalarExpr::Cast`](unpopped::ir::ScalarExpr::Cast) and
//! [`ScalarExpr::Bitcast`](unpopped::ir::ScalarExpr::Bitcast).
//!
//! Spelled only where plain C99 can honour the requested semantics exactly. A C cast
//! has the host's default rounding (to nearest even) and, for float to integer, is
//! undefined outside the destination range; so:
//!
//! - **rounding**: a conversion that cannot be exact is spelled for `RoundMode::NearestEven` by the C cast, and for
//!   `TowardZero`, `TowardNegInf` and `TowardPosInf` as the nearest-even result plus one exact correction step (plain C
//!   casts, a comparison and `nextafterf`; no `fesetround`, which is global state a kernel must not touch): `f32` or `f64`
//!   to `f16`, `bf16` or `f32`, and `i32`, `u32` or `i64` to `f32` (`i32` and `u32` to `f16` and `bf16` too). Float to
//!   integer is `trunc`, `floor`, `ceil` and `nearbyint`. Every other directed conversion declines by name.
//! - **saturation**: float to integer and integer `Clamp` go through the helpers in
//!   [`TYPED_HELPERS`], which clamp explicitly (NaN to 0), never by C's undefined
//!   behaviour.
//! - **bitcast**: a C99 compound-literal union, which is a defined reinterpretation
//!   (a pointer cast would break strict aliasing).
//!
//! The semantics being matched are the oracle's `cast_ref`, which is computed from
//! exact integers and IEEE bit patterns; `tests/cpu_end_to_end.rs` compiles and runs
//! these spellings against it.

use unpopped::backend::{Decline, DeclinedOp, LowerError, Spelling};
use unpopped::ir::{CastSpec, RoundMode, Saturation};
use unpopped::types::{int_range, is_cast_float, rounding_matters};
use unpopped_vocab::ElementKind;

/// C helpers a typed kernel carries (emitted only when the body has a `Cast` or
/// `Bitcast`, so every untyped kernel is byte-identical to before).
pub(crate) const TYPED_HELPERS: &str = "\
static long long unp_sat_f2ll(double y, long long lo, long long hi) {
    if (y != y) return 0;
    if (y >= 9223372036854775808.0) return hi;
    if (y < -9223372036854775808.0) return lo;
    {
        long long v = (long long)y;
        return v > hi ? hi : (v < lo ? lo : v);
    }
}
static long long unp_clamp_ll(long long v, long long lo, long long hi) {
    return v > hi ? hi : (v < lo ? lo : v);
}
/* Integer division and shifts, total (docs/int-div-shift-semantics.md, PM ruling 2026-10-31): a zero
   divisor and MIN / -1 give the dividend; the shift count is read as unsigned bits modulo the width;
   << goes through the unsigned type so a negative or overflowing value is defined; >> of a negative
   is spelled arithmetic without relying on the implementation-defined C operator. The division is
   evaluated only when the guard passes (a select over both arms would divide by zero). */
static int unp_div_i32(int a, int b) {
    if (b == 0 || (a == -2147483647 - 1 && b == -1)) return a;
    return a / b;
}
static long long unp_div_i64(long long a, long long b) {
    if (b == 0 || (a == -9223372036854775807LL - 1 && b == -1)) return a;
    return a / b;
}
static unsigned int unp_div_u32(unsigned int a, unsigned int b) { return b == 0 ? a : a / b; }
static unsigned long long unp_div_u64(unsigned long long a, unsigned long long b) {
    return b == 0 ? a : a / b;
}
static int unp_shl_i32(int a, int c) { return (int)((unsigned int)a << ((unsigned int)c & 31u)); }
static int unp_shr_i32(int a, int c) {
    unsigned int k = (unsigned int)c & 31u;
    return a < 0 ? ~(~a >> k) : a >> k;
}
static long long unp_shl_i64(long long a, long long c) {
    return (long long)((unsigned long long)a << ((unsigned long long)c & 63ull));
}
static long long unp_shr_i64(long long a, long long c) {
    unsigned long long k = (unsigned long long)c & 63ull;
    return a < 0 ? ~(~a >> k) : a >> k;
}
static unsigned int unp_shl_u32(unsigned int a, unsigned int c) { return a << (c & 31u); }
static unsigned int unp_shr_u32(unsigned int a, unsigned int c) { return a >> (c & 31u); }
static unsigned long long unp_shl_u64(unsigned long long a, unsigned long long c) {
    return a << (c & 63ull);
}
static unsigned long long unp_shr_u64(unsigned long long a, unsigned long long c) {
    return a >> (c & 63ull);
}
";

/// The C type of a value in the typed table.
pub(crate) fn c_type(t: ElementKind) -> Option<&'static str> {
    Some(match t {
        ElementKind::F32 | ElementKind::F32Strict => "float",
        ElementKind::F64 => "double",
        ElementKind::I8 => "signed char",
        ElementKind::I16 => "short",
        ElementKind::I32 => "int",
        ElementKind::I64 => "long long",
        ElementKind::U8 => "unsigned char",
        ElementKind::U16 => "unsigned short",
        ElementKind::U32 => "unsigned int",
        ElementKind::U64 => "unsigned long long",
        _ => return None,
    })
}

/// Whether `spec` is a directed mode this lowering prints: the three with a reading of "the neighbour on the right side"
/// (not `NearestAway`).
fn directed_allowed(spec: CastSpec) -> bool {
    matches!(
        spec.round,
        RoundMode::TowardZero | RoundMode::TowardNegInf | RoundMode::TowardPosInf
    )
}

/// Pick the neighbour a directed `mode` wants from the nearest-even result: `down` and `up` are the expressions that
/// step it one place toward -inf and +inf when it landed on the far side of the exact value, and `x` is the exact source value.
fn by_mode(mode: RoundMode, x: &str, down: String, up: String) -> String {
    match mode {
        RoundMode::TowardNegInf => down,
        RoundMode::TowardPosInf => up,
        _ => format!("((({x}) > 0) ? {down} : {up})"),
    }
}

/// A `float` from `x` rounded in a directed mode: the nearest-even `float`, then one `nextafterf` step when it lies on
/// the far side of the exact source. No `fesetround`; the comparison is exact (a `double` holds any `float`, `int`
/// or `unsigned` source; a `long long` source is compared as an integer, guarding the one `float` above its range).
fn directed_to_f32(x: &str, from: ElementKind, mode: RoundMode) -> Option<String> {
    let y = format!("((float)({x}))");
    let (gt, lt) = match from {
        ElementKind::I64 => (
            format!("({y} >= 9223372036854775808.0f || (long long)({y}) > ({x}))"),
            format!("({y} < 9223372036854775808.0f && (long long)({y}) < ({x}))"),
        ),
        ElementKind::U64 => return None,
        _ => (
            format!("((double)({y}) > (double)({x}))"),
            format!("((double)({y}) < (double)({x}))"),
        ),
    };
    let down = format!("(({gt}) ? nextafterf({y}, -HUGE_VALF) : {y})");
    let up = format!("(({lt}) ? nextafterf({y}, HUGE_VALF) : {y})");
    Some(by_mode(mode, x, down, up))
}

/// The 16-bit pattern `enc(src)` (nearest even), stepped one place in magnitude when it lies on the far side of
/// `src`. `dec` reads a pattern back as a `float`; `src` is a `float` or `double` expression.
fn directed_to_narrow(src: &str, enc: &str, dec: &str, mode: RoundMode) -> String {
    let r = format!("{enc}({src})");
    let back = format!("((double){dec}({r}))");
    let exact = format!("((double)({src}))");
    let (neg, pos) = (format!("({r} + 1u)"), format!("({r} - 1u)"));
    let toward_down = format!("(({r} & 0x8000u) ? {neg} : {pos})");
    let toward_up = format!("(({r} & 0x8000u) ? {pos} : {neg})");
    let down = format!("(({back} > {exact}) ? {toward_down} : {r})");
    let up = format!("(({back} < {exact}) ? {toward_up} : {r})");
    format!("((unsigned short)({}))", by_mode(mode, src, down, up))
}

fn decline(op: DeclinedOp, why: String) -> Result<Spelling, LowerError> {
    Ok(Spelling::Declined(Decline::UnsupportedOp { op, why }))
}

/// A signed 64-bit literal that is also valid for `i64::MIN` in C.
fn ll(v: i128) -> String {
    if v == i128::from(i64::MIN) {
        "(-9223372036854775807LL - 1)".to_string()
    } else {
        format!("{v}LL")
    }
}

/// Spell `Cast(x)` from `from` per `spec`, or decline.
pub(crate) fn cpu_cast(
    x: String,
    from: ElementKind,
    spec: CastSpec,
) -> Result<Spelling, LowerError> {
    let to = spec.to;
    if unpopped::types::is_subbyte_int(from) || unpopped::types::is_subbyte_int(to) {
        return cpu_subbyte_cast(x, from, to);
    }
    if crate::narrow::is_narrow(from) || crate::narrow::is_narrow(to) {
        return cpu_narrow_cast(x, from, spec);
    }
    // The conversion helpers (`unp_clamp_ll`, `unp_sat_f2ll`) are `long long` based, which
    // cannot hold a `u64` above `i64::MAX` or its range: decline rather than approximate.
    if from == ElementKind::U64 || to == ElementKind::U64 {
        return decline(
            DeclinedOp::Cast,
            format!("cpu_c has no exact conversion helper for the u64 Cast {from:?} -> {to:?}"),
        );
    }
    let (Some(_), Some(to_c)) = (c_type(from), c_type(to)) else {
        return decline(
            DeclinedOp::Cast,
            format!("cpu_c has no C type for the Cast {from:?} -> {to:?}"),
        );
    };
    if rounding_matters(from, to)
        && !(is_cast_float(from) && !is_cast_float(to))
        && spec.round != RoundMode::NearestEven
        && !(directed_allowed(spec)
            && spec.sat != Saturation::ClampFinite
            && matches!(to, ElementKind::F32 | ElementKind::F32Strict))
    {
        return decline(
            DeclinedOp::Cast,
            format!(
                "cpu_c spells an inexact {from:?} -> {to:?} conversion only for RoundMode::\
                 NearestEven (the host default; a directed mode would need fesetround, which is \
                 global state), got {:?}",
                spec.round
            ),
        );
    }
    let spelled = match (is_cast_float(from), is_cast_float(to)) {
        // float -> float
        (true, true) => {
            if spec.sat == Saturation::ClampFinite && from == ElementKind::F64 && to != from {
                // Clamp BEFORE narrowing so an overflowing or infinite input lands on the
                // largest finite f32; NaN passes through. f32::MAX as a double literal.
                let m = "3.4028234663852886e+38";
                format!(
                    "(({to_c})(({x}) != ({x}) ? ({x}) : (({x}) > {m} ? {m} : \
                     (({x}) < -{m} ? -{m} : ({x})))))"
                )
            } else if spec.round != RoundMode::NearestEven && rounding_matters(from, to) {
                directed_to_f32(&x, from, spec.round).expect("the decline above admits only f32")
            } else {
                format!("(({to_c})({x}))")
            }
        }
        // float -> integer: round per mode, then saturate with NaN to 0
        (true, false) => {
            let (lo, hi) = int_range(to).expect("table checked");
            let rnd = match spec.round {
                RoundMode::TowardZero => "trunc",
                RoundMode::NearestEven => "nearbyint",
                RoundMode::TowardNegInf => "floor",
                RoundMode::TowardPosInf => "ceil",
                // C `round`: nearest, ties away from zero.
                RoundMode::NearestAway => "round",
                other => {
                    return decline(
                        DeclinedOp::Cast,
                        format!("cpu_c has no spelling for the rounding mode {other:?}"),
                    );
                }
            };
            format!(
                "(({to_c})unp_sat_f2ll({rnd}((double)({x})), {}, {}))",
                ll(lo),
                ll(hi)
            )
        }
        // integer -> float: exact, round-to-nearest-even, or a directed mode (checked above)
        (false, true) if spec.round != RoundMode::NearestEven && rounding_matters(from, to) => {
            directed_to_f32(&x, from, spec.round).expect("the decline above admits only f32")
        }
        (false, true) => format!("(({to_c})({x}))"),
        // integer -> integer
        (false, false) => match spec.sat {
            Saturation::Clamp => {
                let (lo, hi) = int_range(to).expect("table checked");
                format!(
                    "(({to_c})unp_clamp_ll((long long)({x}), {}, {}))",
                    ll(lo),
                    ll(hi)
                )
            }
            // Two's-complement truncation: every C compiler targeted here wraps an
            // out-of-range signed conversion (C23 makes it the rule).
            _ => format!("(({to_c})({x}))"),
        },
    };
    Ok(Spelling::Spelled(spelled))
}

/// Spell a `Cast` with an `F16` or `Bf16` endpoint (ROADMAP U14) through the codec of `cfamily::half_helpers`: a narrow
/// source is decoded to a `float` exactly, a narrow destination is encoded from a `float`, rounded once to nearest even.
/// A source that reaches `float` exactly (`F32`, a narrow float, an integer of 16 bits or fewer) is encoded from the
/// `float`; an `F64` or a 32/64-bit integer would round twice through it, so it is encoded from a `double` instead
/// (`narrow::exact_store_fn`, ROADMAP U26). Overflow goes to infinity
/// (`Saturation::Wrap`); `ClampFinite` and a directed mode of a 64-bit integer source decline.
fn cpu_narrow_cast(x: String, from: ElementKind, spec: CastSpec) -> Result<Spelling, LowerError> {
    use crate::narrow::{is_narrow, load_fn, store_fn};
    let to = spec.to;
    if let Some(enc) = store_fn(to).filter(|_| is_narrow(to)) {
        if spec.sat != Saturation::Wrap {
            return decline(
                DeclinedOp::Cast,
                format!(
                    "cpu_c spells a Cast to {to:?} only with Saturation::Wrap (overflow to infinity), got {:?}",
                    spec.sat
                ),
            );
        }
        let directed = rounding_matters(from, to) && spec.round != RoundMode::NearestEven;
        let wide_int = matches!(from, ElementKind::I64 | ElementKind::U64);
        if directed && !(directed_allowed(spec) && !wide_int) {
            return decline(
                DeclinedOp::Cast,
                format!(
                    "cpu_c spells {from:?} -> {to:?} only for RoundMode::NearestEven, got {:?}",
                    spec.round
                ),
            );
        }
        let as_float = match (load_fn(from), from) {
            (Some(dec), _) => format!("{dec}({x})"),
            (None, ElementKind::F32) => x,
            (None, ElementKind::I8 | ElementKind::I16 | ElementKind::U8 | ElementKind::U16) => {
                format!("((float)({x}))")
            }
            // a source `float` cannot hold exactly: round once, from a `double`
            (
                None,
                ElementKind::F64
                | ElementKind::I32
                | ElementKind::U32
                | ElementKind::I64
                | ElementKind::U64,
            ) => {
                let exact = crate::narrow::exact_store_fn(to).unwrap_or(enc);
                let dec = load_fn(to).unwrap_or_default();
                return Ok(Spelling::Spelled(if directed {
                    directed_to_narrow(&format!("(double)({x})"), exact, dec, spec.round)
                } else {
                    format!("{exact}((double)({x}))")
                }));
            }
            _ => {
                return decline(
                    DeclinedOp::Cast,
                    format!("cpu_c has no spelling for the Cast {from:?} -> {to:?}"),
                );
            }
        };
        if directed {
            let dec = load_fn(to).unwrap_or_default();
            return Ok(Spelling::Spelled(directed_to_narrow(
                &as_float, enc, dec, spec.round,
            )));
        }
        return Ok(Spelling::Spelled(format!("{enc}({as_float})")));
    }
    let Some(dec) = load_fn(from) else {
        return decline(
            DeclinedOp::Cast,
            format!("cpu_c has no C type for the Cast {from:?} -> {to:?}"),
        );
    };
    cpu_cast(format!("{dec}({x})"), ElementKind::F32, spec)
}

/// Spell a `Cast` with a sub-byte endpoint (the checker allows only `Saturation::Wrap` and an integer on the other side).
/// A sub-byte local already holds its widened value, so widening is the plain C conversion; narrowing wraps modulo 16 (4-bit) or 4 (2-bit).
fn cpu_subbyte_cast(x: String, from: ElementKind, to: ElementKind) -> Result<Spelling, LowerError> {
    let spelled = match to {
        ElementKind::I4 => format!("((signed char)(((((long long)({x})) + 8) & 15) - 8))"),
        ElementKind::U4 => format!("((unsigned char)(((long long)({x})) & 15))"),
        ElementKind::I2 => format!("((signed char)(((((long long)({x})) + 2) & 3) - 2))"),
        ElementKind::U2 => format!("((unsigned char)(((long long)({x})) & 3))"),
        _ => match c_type(to) {
            Some(c) if unpopped::types::is_cast_int(to) => format!("(({c})({x}))"),
            _ => {
                return decline(
                    DeclinedOp::Cast,
                    format!("cpu_c has no C type for the Cast {from:?} -> {to:?}"),
                );
            }
        },
    };
    Ok(Spelling::Spelled(spelled))
}

/// Spell `Bitcast(x)` from `from` to `to`, or decline.
pub(crate) fn cpu_bitcast(
    x: String,
    from: ElementKind,
    to: ElementKind,
) -> Result<Spelling, LowerError> {
    // a narrow float is its 16-bit pattern in C (`base::ctype`), so a bitcast to or from one is the pattern itself
    let c = |t| match t {
        ElementKind::F16 | ElementKind::Bf16 => Some("unsigned short"),
        t => c_type(t),
    };
    let (Some(from_c), Some(to_c)) = (c(from), c(to)) else {
        return decline(
            DeclinedOp::Bitcast,
            format!("cpu_c has no C type for the Bitcast {from:?} -> {to:?}"),
        );
    };
    Ok(Spelling::Spelled(format!(
        "((union {{ {from_c} a; {to_c} b; }}){{ ({x}) }}).b"
    )))
}

/// Spell `ConstInt(v, t)`: the exact value, converted from a `long long` literal so
/// no literal is ever outside its C type's range or ambiguous about signedness.
pub(crate) fn cpu_const_int(v: i128, t: ElementKind) -> Result<Spelling, LowerError> {
    let Some(c) = c_type(t).filter(|_| unpopped::types::is_cast_int(t)) else {
        return decline(
            DeclinedOp::Integer,
            format!("cpu_c has no C type for the integer constant of type {t:?}"),
        );
    };
    // a `long long` literal ends at `i64::MAX`; a larger `U64` value takes the unsigned suffix
    let literal = if v > i128::from(i64::MAX) {
        format!("{v}ULL")
    } else {
        ll(v)
    };
    Ok(Spelling::Spelled(format!("(({c})({literal}))")))
}

/// Spell an integer-typed operation (`Add`/`Sub`/`Mul`/`Min`/`Max`/`Select`/comparison)
/// over `operands` of type `t`; `compute` is the kernel's float type (a comparison's
/// result).
///
/// `Add`/`Sub`/`Mul` wrap in two's complement at the type's width: signed overflow is
/// undefined in C, so each operand is widened to an UNSIGNED type of at least `int`
/// width (`unsigned long long` for 64-bit, `unsigned int` otherwise), the operation is
/// done there, where overflow is defined, and the result is converted back, which
/// every compiler targeted here defines as modular (C23 makes it the rule). Widening
/// to `unsigned int`, never leaving a narrow type to promote to a signed `int`, is what
/// keeps `u16 * u16` from overflowing `int`.
pub(crate) fn cpu_int_op(
    op: unpopped::backend::IntOp,
    t: ElementKind,
    operands: &[String],
    compute: ElementKind,
) -> Result<Spelling, LowerError> {
    use unpopped::backend::IntOp;
    let Some(c) = c_type(t).filter(|_| unpopped::types::is_cast_int(t)) else {
        return decline(
            DeclinedOp::Integer,
            format!("cpu_c has no C type for integer arithmetic at {t:?}"),
        );
    };
    let wide = if unpopped::types::typed_bits(t) == Some(64) {
        "unsigned long long"
    } else {
        "unsigned int"
    };
    let (one, zero) = match compute {
        ElementKind::F64 => ("1.0", "0.0"),
        // An integer compute dtype's comparison is the integer 1/0.
        ElementKind::I32 | ElementKind::I64 | ElementKind::U32 | ElementKind::U64 => ("1", "0"),
        _ => ("1.0f", "0.0f"),
    };
    let arith = |sym: &str| {
        format!(
            "(({c})(({wide})({}) {sym} ({wide})({})))",
            operands[0], operands[1]
        )
    };
    let spelled = match op {
        IntOp::Add => arith("+"),
        IntOp::Sub => arith("-"),
        IntOp::Mul => arith("*"),
        IntOp::Min => format!(
            "(({c})(({a}) < ({b}) ? ({a}) : ({b})))",
            a = operands[0],
            b = operands[1]
        ),
        IntOp::Max => format!(
            "(({c})(({a}) > ({b}) ? ({a}) : ({b})))",
            a = operands[0],
            b = operands[1]
        ),
        // The condition is any scalar, tested against zero in its own type (a float
        // condition's NaN is true and -0.0 false, as in the float `Select`).
        IntOp::Select => format!(
            "(({c})(({}) != 0 ? ({}) : ({})))",
            operands[0], operands[1], operands[2]
        ),
        IntOp::Cmp(b) => {
            let sym = match b {
                unpopped::ir::BinaryOp::CmpEq => "==",
                unpopped::ir::BinaryOp::CmpNe => "!=",
                unpopped::ir::BinaryOp::CmpLt => "<",
                unpopped::ir::BinaryOp::CmpLe => "<=",
                unpopped::ir::BinaryOp::CmpGt => ">",
                unpopped::ir::BinaryOp::CmpGe => ">=",
                other => {
                    return decline(
                        DeclinedOp::Integer,
                        format!("cpu_c has no integer form of {other:?}"),
                    );
                }
            };
            format!(
                "(({}) {sym} ({}) ? {one} : {zero})",
                operands[0], operands[1]
            )
        }
        // the kernel layer's integer `Div`, shifts and bitwise operators off the compute type (U19, pm-kernels option A):
        // `Div`, `Shl` and `Shr` through the total helpers (32- and 64-bit types; a narrower one declines by name below),
        // the bitwise operators as C operators (an in-range result of two in-range operands stays in range)
        IntOp::Div => return int_helper_call("div", operands[0].clone(), operands[1].clone(), t),
        IntOp::Shl => return int_helper_call("shl", operands[0].clone(), operands[1].clone(), t),
        IntOp::Shr => return int_helper_call("shr", operands[0].clone(), operands[1].clone(), t),
        IntOp::BitAnd => format!("(({c})(({}) & ({})))", operands[0], operands[1]),
        IntOp::BitOr => format!("(({c})(({}) | ({})))", operands[0], operands[1]),
        IntOp::BitXor => format!("(({c})(({}) ^ ({})))", operands[0], operands[1]),
        other => {
            return decline(
                DeclinedOp::Integer,
                format!("cpu_c has no spelling for the integer operation {other:?}"),
            );
        }
    };
    Ok(Spelling::Spelled(spelled))
}

/// Is `t` an integer the kernel emitter computes in (the dtypes `cpu_int_op` wraps at)?
pub(crate) fn is_int_compute(t: ElementKind) -> bool {
    matches!(
        t,
        ElementKind::I32 | ElementKind::I64 | ElementKind::U32 | ElementKind::U64
    )
}

/// An infix `+ - *` over an integer COMPUTE dtype: wrapping, through the unsigned type
/// ([`cpu_int_op`]), and `/` through the total helper (`unp_div_*`: a zero divisor and `MIN / -1` give
/// the dividend, as the kernel interpreter does).
pub(crate) fn cpu_int_arith(
    op: unpopped::ir::ArithOp,
    a: String,
    b: String,
    t: ElementKind,
) -> Result<Spelling, LowerError> {
    use unpopped::backend::IntOp;
    use unpopped::ir::ArithOp;
    let iop = match op {
        ArithOp::Add => IntOp::Add,
        ArithOp::Sub => IntOp::Sub,
        ArithOp::Mul => IntOp::Mul,
        ArithOp::Div => return int_helper_call("div", a, b, t),
        other => {
            return decline(
                DeclinedOp::Integer,
                format!("cpu_c has no integer spelling for the infix {other:?}"),
            );
        }
    };
    cpu_int_op(iop, t, &[a, b], t)
}

/// A call of the total integer helper `unp_{name}_{type}` ([`TYPED_HELPERS`]) for `Div`, `Shl` or `Shr`.
fn int_helper_call(
    name: &str,
    a: String,
    b: String,
    t: ElementKind,
) -> Result<Spelling, LowerError> {
    let ty = match t {
        ElementKind::I32 => "i32",
        ElementKind::I64 => "i64",
        ElementKind::U32 => "u32",
        ElementKind::U64 => "u64",
        other => {
            return decline(
                DeclinedOp::Integer,
                format!("cpu_c has no integer {name} at {other:?}"),
            );
        }
    };
    Ok(Spelling::Spelled(format!("unp_{name}_{ty}({a}, {b})")))
}

/// A non-infix binary over an integer COMPUTE dtype: `Max`/`Min`/comparisons through
/// [`cpu_int_op`], the bitwise `& | ^` as C operators, and `<<` / `>>` through the total helpers
/// (`unp_shl_*` / `unp_shr_*`: the count modulo the width, defined for a negative or overflowing
/// value). The logical ops decline.
pub(crate) fn cpu_int_binary(
    op: unpopped::ir::BinaryOp,
    a: String,
    b: String,
    t: ElementKind,
) -> Result<Spelling, LowerError> {
    use unpopped::backend::IntOp;
    use unpopped::ir::BinaryOp;
    let iop = match op {
        BinaryOp::Max => IntOp::Max,
        BinaryOp::Min => IntOp::Min,
        o if o.is_cmp() => IntOp::Cmp(o),
        BinaryOp::BitAnd => return Ok(Spelling::Spelled(format!("({a} & {b})"))),
        BinaryOp::BitOr => return Ok(Spelling::Spelled(format!("({a} | {b})"))),
        BinaryOp::BitXor => return Ok(Spelling::Spelled(format!("({a} ^ {b})"))),
        BinaryOp::Shl => return int_helper_call("shl", a, b, t),
        BinaryOp::Shr => return int_helper_call("shr", a, b, t),
        other => {
            return decline(
                DeclinedOp::Integer,
                format!("cpu_c has no integer-compute spelling for {other:?}"),
            );
        }
    };
    cpu_int_op(iop, t, &[a, b], t)
}
