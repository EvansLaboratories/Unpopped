// SPDX-License-Identifier: MIT OR Apache-2.0
//! The value of a template argument written as a constant expression of literals, as C reads it (ROADMAP U77).

use super::class_templates::bare;
use super::scalars::plain_count;

/// The value of a template argument written as a literal or a constant expression of literals (`7`, `(-1)`, `true`, `0x10`,
/// `010`, `1 == 1`).
pub(super) fn value_of(x: &str) -> Option<i128> {
    let x = bare(x);
    // a typed parameter's value is substituted as `((unsigned)(7))`
    if let Some((cast, value)) = x.strip_prefix('(').and_then(|r| r.split_once(")("))
        && cast
            .chars()
            .all(|c| c.is_alphanumeric() || c == '_' || c == ':')
        && cast != "bool"
    {
        return value_of(value.strip_suffix(')')?);
    }
    // a decimal literal may be wider than `int`; a leading `0` is another base
    let digits = x.strip_prefix('-').unwrap_or(&x);
    if !digits.starts_with('0')
        && let Ok(v) = x.parse()
    {
        return Some(v);
    }
    match x.as_str() {
        "true" => Some(1),
        "false" => Some(0),
        s => fold_int(s),
    }
}

/// The binary operators, loosest first.
const LEVELS: &[&[&str]] = &[
    &["||"],
    &["&&"],
    &["==", "!="],
    &["<=", ">=", "<", ">"],
    &["+", "-"],
    &["*", "/", "%"],
];

/// The value of an `int` constant expression of integer literals, arithmetic, comparisons, `&&`, `||`, `!`, unary signs and
/// parentheses, as C evaluates it: every literal, operand and result must fit `int`, and `/`, `%` by zero have no value, so
/// anything else is `None` (the caller then leaves the use undecided, as for a name). The text has no whitespace.
fn fold_int(s: &str) -> Option<i128> {
    let mut rest = s;
    let v = binary(&mut rest, 0)?;
    rest.is_empty().then_some(v)
}

fn binary(rest: &mut &str, level: usize) -> Option<i128> {
    let Some(ops) = LEVELS.get(level) else {
        return unary(rest);
    };
    let mut v = binary(rest, level + 1)?;
    // `<<` and `>>` are not read: the leftover text declines the whole expression
    while let Some(op) = ops
        .iter()
        .find(|op| rest.starts_with(**op) && !rest.starts_with("<<") && !rest.starts_with(">>"))
    {
        *rest = &rest[op.len()..];
        let r = binary(rest, level + 1)?;
        v = fit(apply(op, v, r)?)?;
    }
    Some(v)
}

fn apply(op: &str, a: i128, b: i128) -> Option<i128> {
    Some(match op {
        "||" => i128::from(a != 0 || b != 0),
        "&&" => i128::from(a != 0 && b != 0),
        "==" => i128::from(a == b),
        "!=" => i128::from(a != b),
        "<=" => i128::from(a <= b),
        ">=" => i128::from(a >= b),
        "<" => i128::from(a < b),
        ">" => i128::from(a > b),
        "+" => a + b,
        "-" => a - b,
        "*" => a * b,
        "/" => a.checked_div(b)?,
        _ => a.checked_rem(b)?,
    })
}

fn unary(rest: &mut &str) -> Option<i128> {
    let first = rest.chars().next()?;
    if matches!(first, '-' | '+' | '!') {
        *rest = &rest[1..];
        let v = unary(rest)?;
        return fit(match first {
            '-' => -v,
            '!' => i128::from(v == 0),
            _ => v,
        });
    }
    if first == '(' {
        *rest = &rest[1..];
        let v = binary(rest, 0)?;
        *rest = rest.strip_prefix(')')?;
        return Some(v);
    }
    // a literal: every letter and digit that follows, so a suffix or a name declines in `plain_count`
    let end = rest
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '\'' || c == '_'))
        .unwrap_or(rest.len());
    let (token, tail) = rest.split_at(end);
    *rest = tail;
    if !token.starts_with(|c: char| c.is_ascii_digit()) {
        return None;
    }
    fit(i128::from(plain_count(token)?))
}

fn fit(v: i128) -> Option<i128> {
    i32::try_from(v).ok().map(i128::from)
}
