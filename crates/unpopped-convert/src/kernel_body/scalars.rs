// SPDX-License-Identifier: MIT OR Apache-2.0
//! The scalar, literal and C-type helpers of the walker (split out of `kernel_body.rs`, ROADMAP U39 slice C2).

use super::*;

/// The lane type and count of a CUDA vector type name (`float4`, `int2`, `half2`, `__half2`, `__nv_bfloat162`, ...). A `__half2` or
/// `__nv_bfloat162` is two 2-byte lanes, held as two scalar lanes like any other vector.
pub(crate) fn vector_type(t: &str) -> Option<(E, u8)> {
    let (base, n) = t.split_at(t.len().checked_sub(1)?);
    let lanes: u8 = n.parse().ok().filter(|k| matches!(k, 2 | 4))?;
    let elem = match base {
        "float" => E::F32,
        "double" => E::F64,
        "int" => E::I32,
        "uint" => E::U32,
        "half" | "__half" => E::F16,
        "__nv_bfloat16" => E::Bf16,
        _ => return None,
    };
    Some((elem, lanes))
}

/// The lane a member name selects in a `lanes`-lane vector (`x`, `y`, then `z`, `w` for four).
pub(crate) fn lane_of(member: &str, lanes: u8) -> Option<u8> {
    let i = match member {
        "x" => 0,
        "y" => 1,
        "z" => 2,
        "w" => 3,
        _ => return None,
    };
    (i < lanes).then_some(i)
}

/// Whether a declaration declares a pointer (`T* p = ...`).
pub(crate) fn declares_pointer(n: Node<'_>) -> bool {
    let mut c = n.walk();
    n.children_by_field_name("declarator", &mut c).any(|d| {
        let inner = if d.kind() == "init_declarator" {
            d.child_by_field_name("declarator")
        } else {
            Some(d)
        };
        inner.is_some_and(|i| i.kind() == "pointer_declarator")
    })
}

/// Whether a declaration declares an array (`T a[N]`, with or without an initializer).
pub(crate) fn declares_array(n: Node<'_>) -> bool {
    let mut c = n.walk();
    n.children_by_field_name("declarator", &mut c).any(|d| {
        let inner = if d.kind() == "init_declarator" {
            d.child_by_field_name("declarator")
        } else {
            Some(d)
        };
        inner.is_some_and(|i| i.kind() == "array_declarator")
    })
}

pub(crate) fn has_const(p: Node<'_>, src: &str) -> bool {
    let mut c = p.walk();
    p.children(&mut c)
        .any(|k| k.kind() == "type_qualifier" && text(k, src) == "const")
}

/// Every name that is the target of an assignment or an increment in `n`.
pub(crate) fn collect_assigned(n: Node<'_>, src: &str, out: &mut HashSet<String>) {
    let target = match n.kind() {
        "assignment_expression" => n.child_by_field_name("left"),
        "update_expression" => n.child_by_field_name("argument"),
        _ => None,
    };
    if let Some(t) = target.filter(|t| t.kind() == "identifier") {
        out.insert(text(t, src).to_string());
    }
    let mut c = n.walk();
    for k in n.named_children(&mut c) {
        collect_assigned(k, src, out);
    }
}

/// The element type of a C type name, or why there is none.
pub(crate) fn c_type(t: &str) -> Result<E, String> {
    // `std::int32_t` and `::size_t` are the `<cstdint>`/`<cstddef>` names; no other `std::` type is a scalar here
    let global = t.strip_prefix("::").unwrap_or(t);
    let name = global
        .strip_prefix("std::")
        .filter(|n| n.ends_with("_t"))
        .unwrap_or(global);
    Ok(match name {
        "float" => E::F32,
        "double" => E::F64,
        "int" | "signed" | "signed int" | "int32_t" => E::I32,
        "unsigned" | "unsigned int" | "uint32_t" | "uint" => E::U32,
        "short" | "signed short" | "int16_t" => E::I16,
        "unsigned short" | "uint16_t" => E::U16,
        "signed char" | "int8_t" => E::I8,
        "unsigned char" | "uint8_t" | "__nv_fp8_storage_t" => E::U8,
        "long long" | "long long int" | "signed long long" | "signed long long int" | "int64_t" => {
            E::I64
        }
        "unsigned long long"
        | "unsigned long long int"
        | "uint64_t"
        | "size_t"
        | "uintptr_t"
        | "std::uintptr_t" => E::U64,
        // a C `bool` is a byte holding 0 or 1 (an initialiser is normalised: any non-zero value is 1)
        "bool" => E::U8,
        "half" | "__half" | "__half_raw" => E::F16,
        "__nv_bfloat16" | "nv_bfloat16" => E::Bf16,
        "char" => return Err("`char` (its signedness is implementation-defined)".into()),
        "long" | "unsigned long" => {
            return Err(format!(
                "`{t}` (its width differs by ABI; spell it `long long` or `int64_t`)"
            ));
        }
        _ => return Err(format!("the type `{t}`")),
    })
}

pub(crate) enum Lit {
    Int(i128, E),
    Float(f64, E),
}

pub(crate) fn parse_literal(s: &str) -> Option<Lit> {
    let lower = s.to_ascii_lowercase();
    // a signed `number_literal` is C's unary minus on the literal: typed first, then negated in that type
    if let Some(rest) = lower.strip_prefix('-') {
        return Some(match parse_literal(rest)? {
            Lit::Int(v, t) => Lit::Int(wrapped(-v, t), t),
            Lit::Float(v, t) => Lit::Float(-v, t),
        });
    }
    if let Some(hex) = lower.strip_prefix("0x") {
        return parse_hex(hex);
    }
    if lower.contains('.') || lower.contains('e') {
        let (digits, ty) = match lower.strip_suffix('f') {
            Some(d) => (d, E::F32),
            None => (lower.as_str(), E::F64),
        };
        let v: f64 = digits.parse().ok()?;
        // an `f` literal is the nearest f32: keep exactly that value
        return Some(Lit::Float(
            if ty == E::F32 { f64::from(v as f32) } else { v },
            ty,
        ));
    }
    // a leading `0` makes an integer literal octal, typed as a hexadecimal one is
    if lower.len() > 1 && lower.starts_with('0') && lower.as_bytes()[1].is_ascii_digit() {
        return parse_radix(&lower[1..], 8);
    }
    let digits = lower.trim_end_matches(['u', 'l']);
    let suffix = &lower[digits.len()..];
    let v: i128 = digits.parse().ok()?;
    if v < i128::from(i64::MIN) || v > i128::from(u64::MAX) {
        return None;
    }
    let fits64 = i64::try_from(v).is_ok();
    let ty = match suffix {
        "" if i32::try_from(v).is_ok() => E::I32,
        "" if fits64 => E::I64,
        "u" if u32::try_from(v).is_ok() => E::U32,
        "u" => E::U64,
        "ll" | "l" if fits64 => E::I64,
        "ull" | "ul" | "lu" | "llu" => E::U64,
        _ => return None,
    };
    Some(Lit::Int(v, ty))
}

/// An unsuffixed integer literal used as a count, read as C++ reads it: `0x` is hexadecimal, `0b` binary, any other leading
/// `0` octal, and a `'` between two digits is ignored.
pub(crate) fn plain_count(t: &str) -> Option<u32> {
    let (digits, radix) = match t.get(..2) {
        Some("0x" | "0X") => (&t[2..], 16),
        Some("0b" | "0B") => (&t[2..], 2),
        _ if t.len() > 1 && t.starts_with('0') => (t, 8),
        _ => (t, 10),
    };
    // every run of digits between separators is non-empty, so a `'` always has a digit on both sides
    let well_formed = digits
        .split('\'')
        .all(|run| !run.is_empty() && run.chars().all(|c| c.is_digit(radix)));
    if !well_formed {
        return None;
    }
    u32::from_str_radix(&digits.replace('\'', ""), radix).ok()
}

/// `v` modulo the width of the integer type `t`.
pub(crate) fn wrapped(v: i128, t: E) -> i128 {
    match super::int_range(t) {
        Some((lo, hi)) => (v - lo).rem_euclid(hi - lo + 1) + lo,
        None => v,
    }
}

/// A hexadecimal integer literal (the digits after `0x`), typed as C types it: the first of `int`, `unsigned int`, `long long`,
/// `unsigned long long` that holds it (`u` skips the signed types, `l`/`ll` the 32-bit ones). A value above `u64::MAX` declines.
pub(crate) fn parse_hex(hex: &str) -> Option<Lit> {
    parse_radix(hex, 16)
}

fn parse_radix(text: &str, radix: u32) -> Option<Lit> {
    let digits = text.trim_end_matches(['u', 'l']);
    let suffix = &text[digits.len()..];
    if digits.is_empty() {
        return None;
    }
    let v = i128::from(u64::from_str_radix(digits, radix).ok()?);
    let fits32 = i32::try_from(v).is_ok();
    let fitsu32 = u32::try_from(v).is_ok();
    let fits64 = i64::try_from(v).is_ok();
    let ty = match suffix {
        "" if fits32 => E::I32,
        "" if fitsu32 => E::U32,
        "" if fits64 => E::I64,
        "" => E::U64,
        "u" if fitsu32 => E::U32,
        "u" | "ull" | "ul" | "lu" | "llu" => E::U64,
        "l" | "ll" if fits64 => E::I64,
        "l" | "ll" => E::U64,
        _ => return None,
    };
    Some(Lit::Int(v, ty))
}

/// C's integer promotion: anything narrower than `int` becomes `int`.
pub(crate) fn promote(t: E) -> E {
    match t {
        E::I8 | E::I16 | E::U8 | E::U16 | E::Bool => E::I32,
        other => other,
    }
}

pub(crate) fn int_rank(t: E) -> u32 {
    match t {
        E::I32 | E::U32 => 32,
        E::I64 | E::U64 => 64,
        _ => 0,
    }
}

pub(crate) fn is_unsigned(t: E) -> bool {
    matches!(t, E::U8 | E::U16 | E::U32 | E::U64)
}
