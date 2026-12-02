// SPDX-License-Identifier: MIT OR Apache-2.0
//! What a CUDA source does not carry, given by the caller, and the preprocessor (ROADMAP U19 slice 5, pm-kernels Q7,
//! `docs/options-u19-slice5-decode-census.md`). A [`LiftContext`] holds the launch shape, the dynamic shared-memory size in bytes
//! (`extern __shared__ T a[];` is sized by the launch) and the integer macro definitions the source's `#if` and `#ifdef` read
//! (`__CUDACC_VER_MAJOR__`, `__CUDA_ARCH__`). Before parsing, [`preprocess`] keeps only the **active** branch of every conditional
//! (evaluating the condition over the caller's definitions and then the file's own `#define`s, in order) and blanks the rest,
//! directive lines included, to spaces: every byte offset and line number is unchanged, so a diagnostic still points at the
//! source line. A source that defines its own feature macros lifts as it would compile. A condition it cannot evaluate declines by name; a
//! function-like macro, or one with a non-integer body, is recorded and declines at its **use** (a file's unused macros never
//! stop a kernel: the census over Baracuda's real corpus, 2026-11-22, found 85% of kernels refused for a macro they never used). Only integer macros are modelled; `#include` is dropped, `#pragma` is kept.

use crate::KernelLiftError;
use macros::{
    blank, blank_words, expand_calls, handle, is_qualifier, join_directive, strip_body_comments,
};
use std::collections::HashMap;
use unpopped::exec::LaunchShape;

mod expr;
mod macros;
pub(super) use macros::literal_expression;

/// The launch shape, dynamic shared-memory size and macro definitions a lift assumes.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct LiftContext {
    /// The launch the kernel runs under; `None` for [`crate::lift_kernel`] (no builtins, no shared memory).
    pub launch: Option<LaunchShape>,
    /// Bytes of dynamic shared memory (`extern __shared__ T a[];`), `0` when the launch gives none.
    pub dynamic_shared_bytes: u32,
    /// Integer macro definitions, in addition to the source's own `#define`s.
    pub defines: Vec<(String, i64)>,
    /// Buffer parameters that are **null** in this lift (an optional buffer the launch does not bind): a null check on one is false.
    /// Every other buffer is non-null.
    pub null_buffers: Vec<String>,
    /// Template **type** arguments of the kernel (`T` is `float`), by parameter name (ROADMAP U19 census slice 1).
    pub type_args: Vec<(String, String)>,
    /// Template **non-type** arguments of the kernel (`N` is `128`, `kCausal` is `1`), by parameter name.
    pub const_args: Vec<(String, i64)>,
    /// Include files the caller supplies, by the exact name the source writes (`#include "baracuda_loss.cuh"` is `baracuda_loss.cuh`).
    pub includes: Vec<(String, String)>,
}

impl LiftContext {
    /// A context for a kernel that runs under `launch`, with no dynamic shared memory and no predefined macros.
    #[must_use]
    pub fn new(launch: LaunchShape) -> Self {
        Self {
            launch: Some(launch),
            dynamic_shared_bytes: 0,
            defines: Vec::new(),
            null_buffers: Vec::new(),
            type_args: Vec::new(),
            const_args: Vec::new(),
            includes: Vec::new(),
        }
    }

    /// The context of a kernel with no launch.
    pub(crate) fn without_launch() -> Self {
        Self {
            launch: None,
            dynamic_shared_bytes: 0,
            defines: Vec::new(),
            null_buffers: Vec::new(),
            type_args: Vec::new(),
            const_args: Vec::new(),
            includes: Vec::new(),
        }
    }

    /// With `bytes` of dynamic shared memory.
    #[must_use]
    pub fn with_dynamic_shared_bytes(mut self, bytes: u32) -> Self {
        self.dynamic_shared_bytes = bytes;
        self
    }

    /// With the buffer parameter `name` null (a `if (p && ...)` check on it is false).
    #[must_use]
    pub fn with_null_buffer(mut self, name: impl Into<String>) -> Self {
        self.null_buffers.push(name.into());
        self
    }

    /// With the kernel's template type parameter `name` instantiated as the C type `ty` (`with_type("T", "float")`). A parameter
    /// with a default and no argument takes its default; one with neither declines.
    #[must_use]
    pub fn with_type(mut self, name: impl Into<String>, ty: impl Into<String>) -> Self {
        self.type_args.push((name.into(), ty.into()));
        self
    }

    /// With the kernel's template non-type parameter `name` instantiated as `value` (`with_const("N", 128)`; a `bool` is `0` or `1`).
    #[must_use]
    pub fn with_const(mut self, name: impl Into<String>, value: i64) -> Self {
        self.const_args.push((name.into(), value));
        self
    }

    /// With the file `name` available to `#include "name"` (or `<name>`): its `text` is spliced where the directive is, after being
    /// preprocessed itself (so a header's own guards, `#pragma once`, conditionals and nested includes work). **Nothing is read
    /// from disk.** The name is matched exactly; the same name given twice with different text declines. A quoted include
    /// the caller did not supply is named in the decline of anything the file could have defined (a call, a type, a name).
    #[must_use]
    pub fn with_include(mut self, name: impl Into<String>, text: impl Into<String>) -> Self {
        self.includes.push((name.into(), text.into()));
        self
    }

    /// With the macro `name` defined as `value` (a flag such as `FOO` is `1`).
    #[must_use]
    pub fn with_define(mut self, name: impl Into<String>, value: i64) -> Self {
        self.defines.push((name.into(), value));
        self
    }
}

type Defs = HashMap<String, i64>;

/// One `#if` level: whether its current branch is taken, whether any branch was, and whether the enclosing code is active.
struct Frame {
    taken: bool,
    any: bool,
    parent_active: bool,
}

/// The macros the pass could not expand, by name, each with why (`the function-like macro `F``): a definition is recorded, never an
/// error, because most kernels never use most of a file's macros. The walker declines at a **use**.
pub(super) type Unexpanded = Vec<(String, String)>;

/// The deepest `#include` nesting spliced (a cycle with no guard reaches it and is named).
const MAX_INCLUDE_DEPTH: usize = 16;

/// Where one line of the preprocessed text came from: the file (`None` is the source being lifted) and its 1-based line there.
pub(super) type Origin = (Option<String>, usize);

/// What the preprocessor pass produced.
pub(super) struct Preprocessed {
    /// The source with every inactive region and directive (but an active `#pragma`) blanked to spaces, each supplied `#include`
    /// replaced by that file's own preprocessed text. For a source with no supplied include the offsets and line numbers equal the input's.
    pub(super) text: String,
    /// The macros it could not expand.
    pub(super) unexpanded: Unexpanded,
    /// Quoted includes (`#include "x.cuh"`) that were active and not supplied: the walker names them where it declines on
    /// something such a file could have defined. A `<system>` include is not listed (the toolchain's headers are modelled by the walker).
    pub(super) missing_includes: Vec<String>,
    /// One entry per line of `text`.
    pub(super) origins: Vec<Origin>,
    /// Object-like integer macros with ONE value over the whole preprocessed text (a `#define NAME <integer expression>` never
    /// redefined to another value, never `#undef`ed, not an empty flag), by name: what a use in code reads as. A caller's
    /// definition counts. A name redefined or removed is absent (a use declines).
    pub(super) macros: HashMap<String, i64>,
}

/// The pass's running state across the source and every file it splices.
struct Pass<'a> {
    includes: &'a [(String, String)],
    defs: Defs,
    unexpanded: Unexpanded,
    missing: Vec<String>,
    /// Files that said `#pragma once`: spliced at most once.
    once: Vec<String>,
    out: String,
    origins: Vec<Origin>,
    /// Object-like macros whose whole body is function qualifiers (`#define FLASHINFER_INLINE __forceinline__ __device__`): each use
    /// is blanked, as the qualifiers themselves are.
    quals: Vec<String>,
    /// Every macro's value history: `Some(v)` while one value only, `None` once redefined, removed or empty.
    history: HashMap<String, Option<i64>>,
    /// Function-like macros with a plain body (parameters, text): each call whose arguments sit on one line is replaced by the body.
    functions: HashMap<String, (Vec<String>, String)>,
}

/// Run the preprocessor over `src` with the caller's macro definitions and supplied include files.
///
/// # Errors
/// An `#if` that cannot be evaluated, an unbalanced conditional, or an include nest deeper than [`MAX_INCLUDE_DEPTH`].
pub(super) fn preprocess(
    src: &str,
    predefined: &[(String, i64)],
    includes: &[(String, String)],
) -> Result<Preprocessed, String> {
    let mut pass = Pass {
        includes,
        defs: predefined.iter().cloned().collect(),
        unexpanded: Vec::new(),
        missing: Vec::new(),
        once: Vec::new(),
        out: String::with_capacity(src.len()),
        origins: Vec::new(),
        quals: Vec::new(),
        history: predefined
            .iter()
            .map(|(n, v)| (n.clone(), Some(*v)))
            .collect(),
        functions: HashMap::new(),
    };
    pass.run(None, src, &mut Vec::new())?;
    Ok(Preprocessed {
        text: blank_words(&pass.out, &pass.quals),
        unexpanded: pass.unexpanded,
        missing_includes: pass.missing,
        origins: pass.origins,
        macros: pass
            .history
            .into_iter()
            .filter_map(|(n, v)| v.map(|v| (n, v)))
            .collect(),
    })
}

/// Where a preprocessor directive sits: its file, the source lines, the first and last physical line it spans, and its text with
/// continuations folded.
#[derive(Clone, Copy)]
struct DirectiveSite<'a> {
    file: Option<&'a str>,
    lines: &'a [&'a str],
    first: usize,
    last: usize,
    joined: &'a str,
}

impl Pass<'_> {
    fn emit(&mut self, line: &str, origin: (&Option<String>, usize)) {
        self.out.push_str(line);
        self.origins.push((origin.0.clone(), origin.1));
    }

    /// Note the macro a just-handled `#define`/`#undef` line `d` touched in its value history.
    fn record_macro(&mut self, d: &str) {
        let rest = d
            .trim_start_matches(|c: char| c.is_ascii_alphabetic())
            .trim_start();
        let name: String = rest
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if name.is_empty() {
            return;
        }
        let body = strip_body_comments(&rest[name.len()..]);
        let body = body.as_str();
        if d.starts_with("define")
            && !rest[name.len()..].starts_with('(')
            && !body.is_empty()
            && body.split_whitespace().all(is_qualifier)
        {
            self.quals.push(name.clone());
        }
        let now = if d.starts_with("define") && !body.is_empty() {
            self.defs.get(&name).copied()
        } else {
            None
        };
        let merged = match (self.history.get(&name), now) {
            (None, v) => v,
            (Some(Some(old)), Some(v)) if *old == v => Some(v),
            _ => None,
        };
        self.history.insert(name, merged);
    }

    /// A `#define NAME(params) body` with a plain body (no `#`/`##`, no variadic) is kept to expand its uses; a `#undef` drops one.
    /// `true` when the directive was a function-like definition taken here (the caller blanks the line).
    fn function_directive(&mut self, d: &str) -> bool {
        if let Some(r) = d.strip_prefix("undef") {
            self.functions.remove(r.trim());
            return false;
        }
        let Some(r) = d.strip_prefix("define") else {
            return false;
        };
        let r = r.trim_start();
        let name: String = r
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        let after = &r[name.len()..];
        if name.is_empty() || !after.starts_with('(') {
            return false;
        }
        let Some(close) = after.find(')') else {
            return false;
        };
        let params: Vec<String> = after[1..close]
            .split(',')
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect();
        let body = strip_body_comments(&after[close + 1..]);
        let plain = params
            .iter()
            .all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'))
            && !body.is_empty()
            && !body.contains('#')
            && !body.contains("...");
        if !plain {
            return false;
        }
        self.unexpanded.retain(|(n, _)| *n != name);
        self.defs.remove(&name);
        self.functions.insert(name, (params, body));
        true
    }

    /// A line ending, if the text so far does not end in one (a spliced file's last line may lack it).
    fn end_line(&mut self) {
        if !self.out.is_empty() && !self.out.ends_with('\n') {
            self.out.push('\n');
        }
    }

    /// One preprocessor directive spanning `lines[first..=last]` (`joined` is its text with continuations folded): an include, a
    /// `#pragma once`, a function-like macro, or a conditional/definition. Every physical line is emitted blank unless a plain
    /// kept single line.
    fn directive(
        &mut self,
        site: &DirectiveSite<'_>,
        active: bool,
        stack: &mut Vec<Frame>,
        chain: &mut Vec<String>,
    ) -> Result<(), String> {
        let (file, lines, first, last) = (site.file, site.lines, site.first, site.last);
        let origin = file.map(str::to_string);
        let line = lines[first];
        let at = (&origin, first + 1);
        let d = site.joined.trim_start()[1..].trim_start();
        let physical: Vec<(usize, &str)> = (first..=last).map(|i| (i, lines[i])).collect();
        let blank_all = |pass: &mut Self| {
            for (i, l) in &physical {
                pass.emit(&blank(l), (&origin, i + 1));
            }
        };
        if active && d.starts_with("include") {
            blank_all(self);
            self.include(d["include".len()..].trim(), chain)?;
            return Ok(());
        }
        if active
            && file.is_some()
            && d.starts_with("pragma")
            && d["pragma".len()..].trim() == "once"
        {
            self.once.push(file.unwrap_or_default().to_string());
            blank_all(self);
            return Ok(());
        }
        if active && self.function_directive(d) {
            blank_all(self);
            return Ok(());
        }
        let defs_unexp = (&mut self.defs, &mut self.unexpanded);
        let keep = handle(d, active, stack, defs_unexp)?;
        if active && (d.starts_with("define") || d.starts_with("undef")) {
            self.record_macro(d);
        }
        if keep && physical.len() == 1 {
            self.emit(line, at);
        } else {
            blank_all(self);
        }
        Ok(())
    }

    /// One file's lines. `chain` is the include path that reached it (for a cycle's message). The conditionals must balance within the file.
    fn run(
        &mut self,
        file: Option<&str>,
        src: &str,
        chain: &mut Vec<String>,
    ) -> Result<(), String> {
        let origin = file.map(str::to_string);
        let mut stack: Vec<Frame> = Vec::new();
        let lines: Vec<&str> = src.split_inclusive('\n').collect();
        let mut idx = 0;
        while idx < lines.len() {
            let line = lines[idx];
            let at = (&origin, idx + 1);
            let body = line.trim_end_matches(['\n', '\r']);
            let active = stack.iter().all(|f| f.taken);
            if !body.trim_start().starts_with('#') {
                self.emit(
                    &if active {
                        expand_calls(line, &self.functions)
                    } else {
                        blank(line)
                    },
                    at,
                );
                idx += 1;
                continue;
            }
            // a directive may continue over lines ending in a backslash (`#if defined(A) && \`): evaluate the joined text and blank
            // every physical line, so the line count is unchanged
            let (joined, last) = join_directive(&lines, idx);
            let first = idx;
            idx = last + 1;
            let site = DirectiveSite {
                file,
                lines: &lines,
                first,
                last,
                joined: &joined,
            };
            self.directive(&site, active, &mut stack, chain)?;
        }
        if stack.is_empty() {
            Ok(())
        } else {
            Err("an `#if` with no `#endif`".to_string())
        }
    }

    /// `#include "name"` or `<name>`: the supplied file's text spliced here, exactly once for a `#pragma once` file.
    fn include(&mut self, arg: &str, chain: &mut Vec<String>) -> Result<(), String> {
        let (name, quoted) = match (arg.strip_prefix('"'), arg.strip_prefix('<')) {
            (Some(r), _) => (r.split('"').next().unwrap_or(""), true),
            (_, Some(r)) => (r.split('>').next().unwrap_or(""), false),
            _ => return Ok(()),
        };
        let found: Vec<&(String, String)> =
            self.includes.iter().filter(|(n, _)| n == name).collect();
        let Some((_, text)) = found.first().copied() else {
            if quoted && !self.missing.iter().any(|m| m == name) {
                self.missing.push(name.to_string());
            }
            return Ok(());
        };
        if found.iter().any(|(_, t)| t != text) {
            return Err(format!(
                "the include `{name}` was supplied twice with different text"
            ));
        }
        if self.once.iter().any(|o| o == name) {
            return Ok(());
        }
        if chain.len() >= MAX_INCLUDE_DEPTH {
            return Err(format!(
                "the include depth limit ({MAX_INCLUDE_DEPTH}) was exceeded (a cycle with no guard?): {} -> {name}",
                chain.join(" -> ")
            ));
        }
        chain.push(name.to_string());
        let text = text.clone();
        // each file starts on its own line, and the line after it does too, whether or not it ends in a newline
        self.end_line();
        let r = self.run(Some(name), &text, chain);
        self.end_line();
        chain.pop();
        r
    }
}

/// A lift error as the caller should see it: its line is the **source's own** line (a line inside a spliced include is reported
/// at the `#include` that brought it in, with the file and line named in the text), and a decline on something a file the
/// caller did not supply could have defined (a call, a type, a name) names that file.
pub(super) fn report(e: KernelLiftError, pre: &Preprocessed) -> KernelLiftError {
    let place = |line: usize| -> (usize, Option<String>) {
        let Some(row) = line.checked_sub(1).filter(|r| *r < pre.origins.len()) else {
            return (line, None);
        };
        match &pre.origins[row] {
            (None, n) => (*n, None),
            (Some(f), n) => {
                let at = pre.origins[..row]
                    .iter()
                    .rev()
                    .find_map(|(f, n)| f.is_none().then_some(*n))
                    .unwrap_or(0);
                (at, Some(format!(" (in the include `{f}`, line {n})")))
            }
        }
    };
    match e {
        KernelLiftError::NotYetLifted { construct, line } => {
            let (line, within) = place(line);
            let mut construct = construct;
            construct.push_str(&within.unwrap_or_default());
            let unknown = ["a call to ", "the type ", "the name "]
                .iter()
                .any(|p| construct.starts_with(p));
            if unknown && !pre.missing_includes.is_empty() {
                let names: Vec<String> = pre
                    .missing_includes
                    .iter()
                    .map(|n| format!("`{n}`"))
                    .collect();
                construct.push_str(&format!(
                    "; the source includes {}, which {} not supplied (`LiftContext::with_include`)",
                    names.join(", "),
                    if names.len() == 1 { "was" } else { "were" }
                ));
            }
            KernelLiftError::NotYetLifted { construct, line }
        }
        KernelLiftError::SyntaxError { line } => KernelLiftError::SyntaxError {
            line: place(line).0,
        },
        other => other,
    }
}

#[cfg(test)]
mod include_tests;
