// SPDX-License-Identifier: MIT OR Apache-2.0
//! The directive and macro text helpers of the preprocessor: continuation joining, function-like macro expansion, `#define` and
//! `#if` handling (split out of `context.rs`, ROADMAP U39 slice C2).

use super::expr::{Expr, c_integer};
use super::{Defs, Frame, Unexpanded};
use std::collections::HashMap;

/// The directive that starts at line `start` of `lines`, with its backslash continuations joined into one, and the index of its last
/// physical line.
pub(super) fn join_directive(lines: &[&str], start: usize) -> (String, usize) {
    let mut joined = String::new();
    let mut last = start;
    loop {
        let body = lines[last].trim_end_matches(['\n', '\r']);
        let trimmed = body.trim_end();
        if trimmed.ends_with('\\') && last + 1 < lines.len() {
            joined.push_str(trimmed.trim_end_matches('\\'));
            joined.push(' ');
            last += 1;
        } else {
            joined.push_str(body);
            return (joined, last);
        }
    }
}

/// `line` with every character but the line ending replaced by a space.
pub(super) fn blank(line: &str) -> String {
    line.chars()
        .map(|c| if c == '\n' || c == '\r' { c } else { ' ' })
        .collect()
}

/// The deepest rescan of a macro's result (`Y` inside `Z`).
const MAX_MACRO_DEPTH: usize = 8;

/// `line` with each call of a known function-like macro replaced by its body, the parameters replaced by the arguments as written.
/// A call whose arguments do not close on the line, or with the wrong argument count, is left as it is (it declines at its use).
pub(super) fn expand_calls(
    line: &str,
    functions: &HashMap<String, (Vec<String>, String)>,
) -> String {
    if functions.is_empty() {
        return line.to_string();
    }
    expand_text(line, functions, 0)
}

pub(super) fn expand_text(
    text: &str,
    functions: &HashMap<String, (Vec<String>, String)>,
    depth: usize,
) -> String {
    let b = text.as_bytes();
    let is_word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < b.len() {
        if !is_word(b[i]) {
            let ch = text[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        let start = i;
        while i < b.len() && is_word(b[i]) {
            i += 1;
        }
        let word = &text[start..i];
        let mut j = i;
        while j < b.len() && (b[j] == b' ' || b[j] == b'\t') {
            j += 1;
        }
        let entry = functions.get(word);
        let callable = entry.is_some() && j < b.len() && b[j] == b'(' && depth < MAX_MACRO_DEPTH;
        if let (true, Some((params, body))) = (callable, entry)
            && let Some((args, end)) = call_arguments(text, j)
            && (args.len() == params.len() || (params.is_empty() && args == [String::new()]))
        {
            out.push_str(&substitute(body, params, &args, functions, depth));
            i = end;
            continue;
        }
        out.push_str(word);
    }
    out
}

/// The arguments of the call whose `(` is at `open`, split at top-level commas, and the offset after its `)`; `None` if it does not close.
pub(super) fn call_arguments(text: &str, open: usize) -> Option<(Vec<String>, usize)> {
    let mut depth = 0i32;
    let mut args = vec![String::new()];
    for (k, c) in text[open..].char_indices() {
        match c {
            '(' | '[' | '{' => {
                depth += 1;
                if depth > 1 {
                    args.last_mut()?.push(c);
                }
            }
            ')' | ']' | '}' => {
                depth -= 1;
                if depth == 0 {
                    let trimmed = args.iter().map(|a| a.trim().to_string()).collect();
                    return Some((trimmed, open + k + 1));
                }
                args.last_mut()?.push(c);
            }
            ',' if depth == 1 => args.push(String::new()),
            _ => args.last_mut()?.push(c),
        }
    }
    None
}

/// `body` with each whole-word parameter replaced by its argument, then rescanned for further macro calls.
pub(super) fn substitute(
    body: &str,
    params: &[String],
    args: &[String],
    functions: &HashMap<String, (Vec<String>, String)>,
    depth: usize,
) -> String {
    let is_word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut out = String::new();
    let mut word = String::new();
    for c in body.chars().chain(std::iter::once('\u{0}')) {
        if is_word(c) {
            word.push(c);
            continue;
        }
        if !word.is_empty() {
            match params.iter().position(|p| *p == word) {
                Some(k) => out.push_str(&args[k]),
                None => out.push_str(&word),
            }
            word.clear();
        }
        if c != '\u{0}' {
            out.push(c);
        }
    }
    expand_text(&out, functions, depth + 1)
}

/// One directive (the text after `#`); `true` if the line is kept verbatim (an active `#pragma`).
pub(super) fn handle(
    d: &str,
    active: bool,
    stack: &mut Vec<Frame>,
    (defs, unexpanded): (&mut Defs, &mut Unexpanded),
) -> Result<bool, String> {
    let kw: String = d.chars().take_while(|c| c.is_ascii_alphabetic()).collect();
    let rest = strip_body_comments(d[kw.len()..].trim());
    let rest = rest.as_str();
    match kw.as_str() {
        "if" | "ifdef" | "ifndef" => {
            let t = active && cond_truth(&kw, rest, defs)?;
            stack.push(Frame {
                taken: t,
                any: t,
                parent_active: active,
            });
        }
        "elif" => {
            let f = stack.last_mut().ok_or("an `#elif` with no `#if`")?;
            let t = f.parent_active && !f.any && Expr::new(rest, defs).value()? != 0;
            f.taken = t;
            f.any |= t;
        }
        "else" => {
            let f = stack.last_mut().ok_or("an `#else` with no `#if`")?;
            f.taken = f.parent_active && !f.any;
            f.any = true;
        }
        "endif" => {
            stack.pop().ok_or("an `#endif` with no `#if`")?;
        }
        "define" if active => define(rest, defs, unexpanded)?,
        "undef" if active => {
            defs.remove(rest.split_whitespace().next().unwrap_or(""));
        }
        "pragma" => return Ok(active),
        "include" | "define" | "undef" => {}
        _ if !active => {}
        other => return Err(format!("the preprocessor directive `#{other}`")),
    }
    Ok(false)
}

pub(super) fn cond_truth(kw: &str, rest: &str, defs: &Defs) -> Result<bool, String> {
    match kw {
        "ifdef" => Ok(defs.contains_key(rest.split_whitespace().next().unwrap_or(""))),
        "ifndef" => Ok(!defs.contains_key(rest.split_whitespace().next().unwrap_or(""))),
        _ => Ok(Expr::new(rest, defs).value()? != 0),
    }
}

/// `#define NAME`, `#define NAME <integer>`; a macro with parameters or a non-integer body declines.
pub(super) fn define(
    rest: &str,
    defs: &mut Defs,
    unexpanded: &mut Unexpanded,
) -> Result<(), String> {
    let name: String = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    let after = &rest[name.len()..];
    if after.starts_with('(') {
        unexpanded.push((name.clone(), format!("the function-like macro `{name}`")));
        defs.insert(name, None);
        return Ok(());
    }
    let v = after.trim();
    let value = if v.is_empty() {
        1
    } else if let Some(n) = c_integer(v).filter(|_| !has_typed_literal(v)) {
        n
    } else if let Some(n) = constant_body(v, defs).filter(|_| !has_typed_literal(v)) {
        n
    } else {
        unexpanded.push((
            name.clone(),
            format!("the macro `{name}` with the non-integer body `{v}`"),
        ));
        defs.insert(name, None);
        return Ok(());
    };
    unexpanded.retain(|(n, _)| *n != name);
    defs.insert(name, Some(value));
    Ok(())
}

/// A literal C does not type as `int` or a wider signed type: one with a `u` or `l` suffix, or a hex or octal one past `int`'s range
/// (`unsigned int`). C computes with it in that type, which a macro's untyped value cannot carry.
fn has_typed_literal(body: &str) -> bool {
    body.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|w| w.starts_with(|c: char| c.is_ascii_digit()))
        .any(|w| {
            w.ends_with(['u', 'U', 'l', 'L'])
                || (w.starts_with('0') && c_integer(w).is_some_and(|v| v > i64::from(i32::MAX)))
        })
}

/// The value of a macro body that is an integer expression over macros already defined (`(QK4_0 / (4 * QR4_0))`), or `None`.
/// A name that is not a known macro is not read as 0 here (it may be a constant variable, which the preprocessor does not see).
pub(super) fn constant_body(body: &str, defs: &Defs) -> Option<i64> {
    // only a body that is one parenthesised group: an unparenthesised `1 + 2` would regroup inside `N * 2` where it is used
    let inner = body.trim().strip_prefix('(')?.strip_suffix(')')?;
    let mut depth = 0i32;
    for c in inner.chars() {
        depth += i32::from(c == '(') - i32::from(c == ')');
        if depth < 0 {
            return None;
        }
    }
    if depth != 0 {
        return None;
    }
    let mut word = String::new();
    for c in body.chars().chain(std::iter::once(' ')) {
        if c.is_ascii_alphanumeric() || c == '_' {
            word.push(c);
            continue;
        }
        if !word.is_empty() {
            let starts_digit = word.chars().next().is_some_and(|d| d.is_ascii_digit());
            if !starts_digit && !matches!(defs.get(&word), Some(Some(_))) {
                return None;
            }
            word.clear();
        }
    }
    let mut expr = Expr::new(body, defs);
    let value = expr.value().ok()?;
    (!expr.wide).then_some(value)
}

/// The value of an integer constant expression of literals and operators only (`(128) / 4`, `2 * 8`): no name is read as a macro
/// or a constant. `None` for anything else (a name, a float, an unbalanced parenthesis).
pub(crate) fn literal_expression(text: &str) -> Option<i64> {
    constant_body(&format!("({})", text.trim()), &Defs::new())
}

/// A function qualifier a macro body may consist of.
pub(super) fn is_qualifier(w: &str) -> bool {
    matches!(
        w,
        "inline"
            | "__inline__"
            | "__forceinline__"
            | "__noinline__"
            | "__device__"
            | "__host__"
            | "__global__"
            | "static"
    )
}

/// `text` with every whole-identifier occurrence of a name in `names` replaced by spaces of the same length.
pub(super) fn blank_words(text: &str, names: &[String]) -> String {
    if names.is_empty() {
        return text.to_string();
    }
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if word(c) {
            let end = rest.find(|c: char| !word(c)).unwrap_or(rest.len());
            let (id, tail) = rest.split_at(end);
            if names.iter().any(|n| n == id) {
                out.extend(id.chars().map(|_| ' '));
            } else {
                out.push_str(id);
            }
            rest = tail;
        } else {
            out.push(c);
            rest = &rest[c.len_utf8()..];
        }
    }
    out
}

/// `text` with `__shared__` blanked (same length) where it follows the `*` of an initialised pointer (`int* __shared__ p = s;`).
/// `nvcc` 13.3 ignores the attribute there ("__declspec attributes ignored"), so `p` is a per-thread pointer. Every other
/// position stays for the walker to refuse.
pub(crate) fn blank_pointer_shared(text: &str) -> String {
    const WORD: &str = "__shared__";
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut out = String::with_capacity(text.len());
    let mut from = 0;
    for (at, _) in text.match_indices(WORD) {
        let end = at + WORD.len();
        let after = text[end..].trim_start();
        let name = after.find(|c: char| !word(c)).unwrap_or(after.len());
        let value = after[name..].trim_start();
        let initialised = name > 0 && value.starts_with('=') && !value.starts_with("==");
        if initialised
            && text[..at].trim_end().ends_with('*')
            && !after.starts_with(WORD)
            && text[end..].starts_with(char::is_whitespace)
        {
            out.push_str(&text[from..at]);
            out.push_str("          ");
            from = end;
        }
    }
    out.push_str(&text[from..]);
    out
}

/// A macro body with its comments removed, as C does it after splicing the continuation lines: a complete `/* ... */` is one space
/// (the code on both sides stays: `void* c, /* note; text */ void* s`), a `/*` that never closes and a `//` end the body (a `//`
/// comment runs to the end of the logical line), and a string or character literal is copied whole (`"http://x"` has no comment).
pub(super) fn strip_body_comments(s: &str) -> String {
    let mut out = String::new();
    let mut rest = s;
    while let Some(c) = rest.chars().next() {
        if rest.starts_with("/*") {
            match rest[2..].find("*/") {
                Some(end) => {
                    out.push(' ');
                    rest = &rest[2 + end + 2..];
                }
                None => break,
            }
        } else if rest.starts_with("//") {
            break;
        } else if c == '"' || c == '\'' {
            let mut len = c.len_utf8();
            let mut escaped = false;
            for d in rest[len..].chars() {
                len += d.len_utf8();
                if escaped {
                    escaped = false;
                } else if d == '\\' {
                    escaped = true;
                } else if d == c {
                    break;
                }
            }
            out.push_str(&rest[..len]);
            rest = &rest[len..];
        } else {
            out.push(c);
            rest = &rest[c.len_utf8()..];
        }
    }
    out.trim().to_string()
}

/// The body of `#define name <floating literal>` (with a sign, or in parentheses), else `None`.
pub(super) fn float_body(d: &str, name: &str) -> Option<String> {
    let rest = d.strip_prefix("define")?.trim_start().strip_prefix(name)?;
    if rest.starts_with('(') {
        return None;
    }
    let body = strip_body_comments(rest);
    let body = body.trim();
    let mut inner = body;
    while let Some(i) = inner.strip_prefix('(').and_then(|i| i.strip_suffix(')')) {
        inner = i.trim();
    }
    let literal = inner.strip_prefix('-').unwrap_or(inner).trim_start();
    matches!(
        crate::kernel_body::parse_literal(literal),
        Some(crate::kernel_body::Lit::Float(..))
    )
    .then(|| body.to_string())
}

/// `line` with each whole word naming a floating-literal macro replaced by its body, spaced so no tokens join. A line with a
/// string or character literal is left as it is (the name then declines at its use).
pub(super) fn expand_floats(line: &str, floats: &HashMap<String, String>) -> String {
    if floats.is_empty() || line.contains(['"', '\'']) {
        return line.to_string();
    }
    let is_word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    while let Some(start) = rest.find(is_word) {
        out.push_str(&rest[..start]);
        rest = &rest[start..];
        let end = rest.find(|c: char| !is_word(c)).unwrap_or(rest.len());
        match floats.get(&rest[..end]) {
            Some(body) => out.push_str(&format!(" {body} ")),
            None => out.push_str(&rest[..end]),
        }
        rest = &rest[end..];
    }
    out.push_str(rest);
    out
}
