// SPDX-License-Identifier: MIT OR Apache-2.0
//! CUDA → IR frontend (Phase 4 spike) — the source-language side of the
//! translation hub (`baracuda:docs/design/ir-translation-hub.md`).
//!
//! Recognizes a **grid-stride elementwise** CUDA kernel and lifts its per-element
//! body expression into the neutral IR (an [`OpDef`]), so an existing
//! hand-written kernel can be re-emitted to every backend the generator has an
//! emitter for (CUDA, CpuC, …). It **refuses** anything it cannot express
//! faithfully — a non-`[i]` index, an unknown call, shared memory, an atomic,
//! a library call — returning a typed [`LiftError`] refusal rather than silently
//! mis-lifting. That is the "convert what you can, leave the rest in the source
//! language" contract: portability scales with the lift fraction, honestly.
//!
//! This is a deliberately small recognizer + expression parser — enough to prove
//! source → IR → every-backend end-to-end. A production frontend would parse the
//! full CUDA AST (libclang); here we target one idiom and validate the round-trip
//! against the oracle.

use crate::ir::{BinaryOp, Expr, OpDef, ScalarExpr, UnaryOp};
use unpopped_vocab::{ElementKind, TargetId};

/// Why a source kernel could not be fully lifted — the KISS-Consume refusal
/// taxonomy. Each variant is one machine-actionable category (see
/// [`LiftError::refusal`]); the string on the two residue variants names the
/// construct so the un-lifted remainder stays honest.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum LiftError {
    /// The source carries no kernel marker for the frontend that was asked to
    /// read it. (not-a-kernel)
    ///
    /// Which marker that is belongs to the frontend, not to this enum:
    /// `unpopped_convert::Frontend`'s `kernel_marker` field carries it (`__global__` for
    /// CUDA, `numthreads` for Slang, whatever a caller's own frontend declares).
    /// This doc named `__global__` outright, which put one vendor's spelling in
    /// a neutral public API and became simply wrong once the marker moved into
    /// the frontend descriptor.
    NotAKernel,
    /// A kernel, but not the `out[i] = <expr>;` elementwise op class this
    /// recognizer targets. (wrong-op-class — the recognized-op-class miss.)
    NotElementwise,
    /// A construct KISS-Ops could express that this small recognizer doesn't
    /// handle yet (an unknown call/token, a non-`[i]` read, …). A recognizer gap,
    /// not an IR limit. (unrecognized-but-expressible)
    Unrecognized(String),
    /// A construct with no neutral-IR representation — it MUST stay in the source
    /// language (shared memory, atomics, sync, library calls, inline asm, warp
    /// shuffles). (inexpressible-residue)
    Inexpressible(String),
    /// The body lifted cleanly, but a dtype the CALLER declared cannot honour it.
    ///
    /// Distinct from [`Inexpressible`](Self::Inexpressible) on purpose, and the
    /// distinction is actionable: `Inexpressible` means *keep this in the source
    /// language*, while this means *your dtype declaration is wrong — drop the
    /// dtype and retry*. The lift itself succeeded.
    ///
    /// `name` and `dtypes` are caller-supplied at intake, so the declared set is
    /// an unvalidated input. Checking it here rather than at generation matters
    /// for a catalog: an op is stored once and generated on demand, so an
    /// unhonourable declaration would otherwise be a broken entry discovered by
    /// whoever first requests that cell.
    DtypeNotAdmissible {
        /// The declared dtype the body cannot honour.
        dtype: ElementKind,
        /// The admissibility gate's own reason.
        detail: String,
    },
    /// A [`crate::resource_map::ResourceMap`] was supplied and the source names a buffer or
    /// `Params` field it does not declare. There is **no fallback to name inference**: a
    /// declared map that is wrong must be loud.
    UndeclaredResource(String),
    /// The supplied [`crate::resource_map::ResourceMap`] failed its own check.
    BadResourceMap(String),
}

/// The KISS-Consume refusal category of a [`LiftError`] — machine-actionable, so a
/// consumer can choose its next move (retry, request the op be added, fall back to
/// another provider, or leave the fragment in the source language) rather than
/// parse a free-text reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsumeRefusal {
    /// The input is not a kernel.
    NotAKernel,
    /// A kernel of a different op class than this recognizer targets.
    WrongOpClass,
    /// KISS-Ops could express it; this recognizer doesn't yet.
    UnrecognizedButExpressible,
    /// No neutral-IR representation; leave it in the source language.
    InexpressibleResidue,
}

impl LiftError {
    /// This refusal's KISS-Consume category.
    #[must_use]
    pub fn refusal(&self) -> ConsumeRefusal {
        match self {
            LiftError::NotAKernel => ConsumeRefusal::NotAKernel,
            LiftError::NotElementwise => ConsumeRefusal::WrongOpClass,
            LiftError::Unrecognized(_) => ConsumeRefusal::UnrecognizedButExpressible,
            LiftError::Inexpressible(_) => ConsumeRefusal::InexpressibleResidue,
            // Dtype-SCOPED inexpressibility. At the declared dtype the body
            // genuinely has no neutral-IR representation — the plan gate rejects
            // every `UnaryOp`, float binary fn and `Cmp*` at an integer dtype —
            // so this is the honest category even though the same body is
            // perfectly expressible at another dtype.
            //
            // Worth noting rather than papering over: KISS-Consume's four
            // categories cannot distinguish "this construct is inexpressible"
            // from "this construct is fine, your declared dtype is wrong". The
            // second is actionable by the caller (drop the dtype, retry) and the
            // first is not. That is a vocabulary observation for KISS, not a
            // licence to mint a fifth category here.
            LiftError::DtypeNotAdmissible { .. } => ConsumeRefusal::InexpressibleResidue,
            // The caller's declaration, not the kernel, is what failed to match: the kernel
            // may be perfectly expressible, so this is the recognizer-gap category.
            LiftError::UndeclaredResource(_) | LiftError::BadResourceMap(_) => {
                ConsumeRefusal::UnrecognizedButExpressible
            }
        }
    }
}

/// A successfully lifted elementwise op.
#[derive(Debug)]
#[non_exhaustive]
pub struct Lifted {
    /// The neutral-IR op, ready for `generate(&op, &key, &backend)`.
    pub op: OpDef,
    /// Number of input operands the body references (`in0..in{n-1}`).
    pub n_inputs: u8,
    /// Whether the buffers were declared by the caller or inferred from names.
    pub provenance: LiftProvenance,
    /// The resource map the lift resolved names through; `None` exactly when
    /// [`provenance`](Self::provenance) is [`LiftProvenance::Inferred`].
    pub resources: Option<crate::resource_map::ResourceMap>,
    /// Advisory tuning observed in the source (tile shape, unroll count, block shape, vector
    /// width). Hints never change what the op computes and are never part of its identity;
    /// empty unless the frontend recognised one.
    pub hints: Vec<Hint>,
}

/// Where a technique came from. A hint must choose one of the two, so an origin cannot be left
/// unrecorded.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Origin {
    /// Written in this ecosystem; nothing to credit.
    InHouse,
    /// Read from another project, with what is needed to credit and verify it.
    ThirdParty {
        /// The project's name.
        project: &'static str,
        /// Its repository URL.
        repository: &'static str,
        /// The exact upstream revision the technique was read at.
        commit: &'static str,
        /// The upstream file, with a line range where applicable.
        path: &'static str,
        /// The upstream licence, as an SPDX expression.
        license: &'static str,
        /// The upstream copyright line, verbatim.
        notice: &'static str,
    },
}

/// What a [`Hint`] says about the source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum HintKind {
    /// A tile of `m` by `n` by `k` elements.
    Tile {
        /// Rows.
        m: u32,
        /// Columns.
        n: u32,
        /// Depth of the contraction.
        k: u32,
    },
    /// A loop unrolled by this many iterations.
    Unroll(u32),
    /// A thread-block shape.
    Block {
        /// Threads along x.
        x: u32,
        /// Threads along y.
        y: u32,
        /// Threads along z.
        z: u32,
    },
    /// A vector access of this many elements.
    VecWidth(u32),
}

/// One piece of advisory tuning read from a source kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Hint {
    /// What the source chose.
    pub kind: HintKind,
    /// The target the source was tuned for.
    pub observed_for: TargetId,
    /// Where the technique came from.
    pub origin: Origin,
    /// The byte range of the construct in the lifted source, when known.
    pub source_span: Option<(usize, usize)>,
}

impl Hint {
    /// A hint with no source span.
    #[must_use]
    pub fn new(kind: HintKind, observed_for: TargetId, origin: Origin) -> Self {
        Self {
            kind,
            observed_for,
            origin,
            source_span: None,
        }
    }

    /// This hint with the byte range of the construct it was read from.
    #[must_use]
    pub fn with_span(self, start: usize, end: usize) -> Self {
        Self {
            source_span: Some((start, end)),
            ..self
        }
    }
}

impl Lifted {
    /// A lift whose buffers were found by the frontend's naming convention: [`LiftProvenance::Inferred`] and no resource map.
    /// (`Lifted` is `#[non_exhaustive]`, so a converter in another crate builds it here.)
    #[must_use]
    pub fn inferred(op: OpDef, n_inputs: u8) -> Self {
        Self {
            op,
            n_inputs,
            provenance: LiftProvenance::Inferred,
            resources: None,
            hints: Vec::new(),
        }
    }

    /// This lift with the hints its frontend read from the source.
    #[must_use]
    pub fn with_hints(self, hints: Vec<Hint>) -> Self {
        Self { hints, ..self }
    }
}

/// How a lift found its buffers. A kernel lifted by name inference must be countable as
/// such and cannot pass as declared.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LiftProvenance {
    /// The caller supplied a [`crate::resource_map::ResourceMap`].
    Declared,
    /// Buffers were found by the frontend's naming convention.
    Inferred,
}

/// Lift a grid-stride elementwise CUDA kernel's body into an [`OpDef`] named
/// `name`, accepting `dtypes`. See the module docs for the recognized idiom.
///
/// `unary_fn` and `binary_fn` map a call's name in the source language to the IR op it computes, or `None` (the lift then
/// refuses the call as unrecognized). The core names no language's math spellings: the caller supplies them, as a
/// `unpopped_convert::Frontend` does through `with_intrinsics`. Map a fast-math variant (`__expf`) to `None`, not to the
/// accurate op: lifting it would strip a numerics-changing choice silently.
pub fn lift_elementwise(
    src: &str,
    name: &str,
    dtypes: &[ElementKind],
    unary_fn: fn(&str) -> Option<UnaryOp>,
    binary_fn: fn(&str) -> Option<BinaryOp>,
) -> Result<Lifted, LiftError> {
    if !src.contains("__global__") {
        return Err(LiftError::NotAKernel);
    }
    // Constructs that place a kernel outside the neutral elementwise IR: they
    // belong in the source language (residue), never mis-lifted.
    for marker in [
        "__shared__",
        "atomicAdd",
        "atomicCAS",
        "__syncthreads",
        "cublas",
        "cudnn",
        "printf",
        "asm",
        "cp.async",
        "__shfl",
    ] {
        if src.contains(marker) {
            return Err(LiftError::Inexpressible(marker.to_string()));
        }
    }
    let (rhs, idx_var) = extract_store(src).ok_or(LiftError::NotElementwise)?;
    let mut p = Parser::new(&rhs, &idx_var, unary_fn, binary_fn)?;
    let body = p.parse_expr()?;
    p.expect_end()?;
    let n_inputs = p.max_input.map_or(0, |m| m + 1);
    let op = OpDef::elementwise(name, n_inputs, dtypes, Expr(body));
    check_lifted_dtypes(&op, dtypes)?;
    Ok(Lifted {
        op,
        n_inputs,
        provenance: LiftProvenance::Inferred,
        resources: None,
        hints: Vec::new(),
    })
}

/// Refuse a caller's dtype that the lifted body does not admit.
fn check_lifted_dtypes(op: &OpDef, dtypes: &[ElementKind]) -> Result<(), LiftError> {
    // Validate the CALLER's dtype declaration against the body that was actually
    // lifted. Both admissibility gates, the same pair `try_build_plan` runs —
    // calling one of two is how a second, drifting copy of a rule begins.
    for &dt in dtypes {
        if let Err(e) = crate::plan::check_no_half_nextafter(op, dt) {
            return Err(LiftError::DtypeNotAdmissible {
                dtype: dt,
                detail: e.to_string(),
            });
        }
        if let Err(e) = crate::plan::check_int_op_admissibility(op, dt) {
            return Err(LiftError::DtypeNotAdmissible {
                dtype: dt,
                detail: e.to_string(),
            });
        }
    }
    Ok(())
}

/// Find the first `out[<idx>] = <rhs>;` store and return `(rhs, idx_var)`.
fn extract_store(src: &str) -> Option<(String, String)> {
    let start = src.find("out[")?;
    let after_br = &src[start + 4..];
    let close = after_br.find(']')?;
    let idx_var = after_br[..close].trim().to_string();
    // After `]`, the next non-space must be a single `=` (assignment, not `==`).
    let rest = after_br[close + 1..].trim_start();
    let mut chars = rest.chars();
    if chars.next()? != '=' {
        return None;
    }
    if chars.clone().next() == Some('=') {
        return None; // a comparison, not a store
    }
    let rhs_all = &rest[1..];
    let semi = rhs_all.find(';')?;
    Some((rhs_all[..semi].trim().to_string(), idx_var))
}

// ---- tokens ----

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    LParen,
    RParen,
    LBrack,
    RBrack,
    Comma,
}

/// The numeric literal that starts at byte `st` of `s` (digits, a point, an exponent with its sign, and an `f` or `F` suffix),
/// and the byte position after it.
fn number(s: &str, st: usize) -> Result<(Tok, usize), LiftError> {
    let b = s.as_bytes();
    let mut i = st;
    while i < b.len() {
        let d = b[i] as char;
        let signed_exponent =
            (d == '+' || d == '-') && i > st && matches!(b[i - 1] as char, 'e' | 'E');
        if d.is_ascii_digit() || matches!(d, '.' | 'e' | 'E') || signed_exponent {
            i += 1;
        } else {
            break;
        }
    }
    let lit = &s[st..i];
    // Consume a trailing float suffix (`f`/`F`).
    if i < b.len() && matches!(b[i] as char, 'f' | 'F') {
        i += 1;
    }
    let v: f64 = lit
        .parse()
        .map_err(|_| LiftError::Unrecognized(format!("literal {lit}")))?;
    Ok((Tok::Num(v), i))
}

/// The punctuation token for `c`.
fn punctuation(c: char) -> Result<Tok, LiftError> {
    Ok(match c {
        '+' => Tok::Plus,
        '-' => Tok::Minus,
        '*' => Tok::Star,
        '/' => Tok::Slash,
        '(' => Tok::LParen,
        ')' => Tok::RParen,
        '[' => Tok::LBrack,
        ']' => Tok::RBrack,
        ',' => Tok::Comma,
        other => return Err(LiftError::Unrecognized(format!("token '{other}'"))),
    })
}

fn tokenize(s: &str) -> Result<Vec<Tok>, LiftError> {
    let b = s.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i] as char;
        if c.is_whitespace() {
            i += 1;
        } else if c.is_ascii_digit()
            || (c == '.' && i + 1 < b.len() && (b[i + 1] as char).is_ascii_digit())
        {
            let (tok, next) = number(s, i)?;
            out.push(tok);
            i = next;
        } else if c.is_ascii_alphabetic() || c == '_' {
            let st = i;
            while i < b.len() && ((b[i] as char).is_ascii_alphanumeric() || b[i] as char == '_') {
                i += 1;
            }
            out.push(Tok::Ident(s[st..i].to_string()));
        } else {
            out.push(punctuation(c)?);
            i += 1;
        }
    }
    Ok(out)
}

// ---- parser (precedence-climbing recursive descent) ----

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
    idx_var: String,
    max_input: Option<u8>,
    unary_fn: fn(&str) -> Option<UnaryOp>,
    binary_fn: fn(&str) -> Option<BinaryOp>,
}

impl Parser {
    fn new(
        rhs: &str,
        idx_var: &str,
        unary_fn: fn(&str) -> Option<UnaryOp>,
        binary_fn: fn(&str) -> Option<BinaryOp>,
    ) -> Result<Self, LiftError> {
        Ok(Self {
            toks: tokenize(rhs)?,
            pos: 0,
            idx_var: idx_var.to_string(),
            max_input: None,
            unary_fn,
            binary_fn,
        })
    }

    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }
    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }
    fn eat(&mut self, t: &Tok) -> bool {
        if self.peek() == Some(t) {
            self.pos += 1;
            true
        } else {
            false
        }
    }
    fn expect_end(&self) -> Result<(), LiftError> {
        if self.pos == self.toks.len() {
            Ok(())
        } else {
            Err(LiftError::Unrecognized(format!(
                "trailing tokens {:?}",
                &self.toks[self.pos..]
            )))
        }
    }

    // expr := add
    fn parse_expr(&mut self) -> Result<ScalarExpr, LiftError> {
        self.parse_add()
    }

    // add := mul (('+'|'-') mul)*
    fn parse_add(&mut self) -> Result<ScalarExpr, LiftError> {
        let mut lhs = self.parse_mul()?;
        loop {
            if self.eat(&Tok::Plus) {
                let rhs = self.parse_mul()?;
                lhs = ScalarExpr::Add(Box::new(lhs), Box::new(rhs));
            } else if self.eat(&Tok::Minus) {
                let rhs = self.parse_mul()?;
                lhs = ScalarExpr::Sub(Box::new(lhs), Box::new(rhs));
            } else {
                return Ok(lhs);
            }
        }
    }

    // mul := unary (('*'|'/') unary)*
    fn parse_mul(&mut self) -> Result<ScalarExpr, LiftError> {
        let mut lhs = self.parse_unary()?;
        loop {
            if self.eat(&Tok::Star) {
                let rhs = self.parse_unary()?;
                lhs = ScalarExpr::Mul(Box::new(lhs), Box::new(rhs));
            } else if self.eat(&Tok::Slash) {
                let rhs = self.parse_unary()?;
                lhs = ScalarExpr::Div(Box::new(lhs), Box::new(rhs));
            } else {
                return Ok(lhs);
            }
        }
    }

    // unary := '-' unary | primary
    fn parse_unary(&mut self) -> Result<ScalarExpr, LiftError> {
        if self.eat(&Tok::Minus) {
            let e = self.parse_unary()?;
            return Ok(ScalarExpr::Unary(UnaryOp::Neg, Box::new(e)));
        }
        self.parse_primary()
    }

    // primary := num | '(' expr ')' | inK '[' idx ']' | func '(' args ')'
    fn parse_primary(&mut self) -> Result<ScalarExpr, LiftError> {
        match self.next() {
            Some(Tok::Num(v)) => Ok(ScalarExpr::Const(v)),
            Some(Tok::LParen) => {
                let e = self.parse_expr()?;
                if !self.eat(&Tok::RParen) {
                    return Err(LiftError::Unrecognized("unmatched '('".into()));
                }
                Ok(e)
            }
            Some(Tok::Ident(name)) => {
                if self.peek() == Some(&Tok::LParen) {
                    self.parse_call(&name)
                } else if self.peek() == Some(&Tok::LBrack) {
                    self.parse_input_ref(&name)
                } else {
                    Err(LiftError::Unrecognized(format!("identifier '{name}'")))
                }
            }
            other => Err(LiftError::Unrecognized(format!("unexpected {other:?}"))),
        }
    }

    // inK '[' idx ']'  (idx must be the elementwise index variable)
    fn parse_input_ref(&mut self, name: &str) -> Result<ScalarExpr, LiftError> {
        let k: u8 = name
            .strip_prefix("in")
            .and_then(|d| d.parse().ok())
            .ok_or_else(|| LiftError::Unrecognized(format!("read '{name}[..]' (not inK)")))?;
        // The caller peeked `[` before dispatching here, so this consumes it.
        let opened = self.eat(&Tok::LBrack);
        debug_assert!(opened, "parse_input_ref is entered only on a peeked '['");
        match self.next() {
            Some(Tok::Ident(v)) if v == self.idx_var => {}
            other => {
                return Err(LiftError::Unrecognized(format!(
                    "non-elementwise index in {name}[{other:?}] (expected [{}])",
                    self.idx_var
                )));
            }
        }
        if !self.eat(&Tok::RBrack) {
            return Err(LiftError::Unrecognized("unmatched '['".into()));
        }
        self.max_input = Some(self.max_input.map_or(k, |m| m.max(k)));
        Ok(ScalarExpr::Input(k))
    }

    // func '(' expr (',' expr)? ')'
    fn parse_call(&mut self, name: &str) -> Result<ScalarExpr, LiftError> {
        // The caller peeked `(` before dispatching here, so this consumes it.
        let opened = self.eat(&Tok::LParen);
        debug_assert!(opened, "parse_call is entered only on a peeked '('");
        let a = self.parse_expr()?;
        if self.eat(&Tok::Comma) {
            let b = self.parse_expr()?;
            if !self.eat(&Tok::RParen) {
                return Err(LiftError::Unrecognized("unmatched '(' in call".into()));
            }
            let op = (self.binary_fn)(name)
                .ok_or_else(|| LiftError::Unrecognized(format!("call '{name}(_,_)'")))?;
            Ok(ScalarExpr::Binary(op, Box::new(a), Box::new(b)))
        } else {
            if !self.eat(&Tok::RParen) {
                return Err(LiftError::Unrecognized("unmatched '(' in call".into()));
            }
            let op = (self.unary_fn)(name)
                .ok_or_else(|| LiftError::Unrecognized(format!("call '{name}(_)'")))?;
            Ok(ScalarExpr::Unary(op, Box::new(a)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tests' stand-in for a CUDA frontend's tables: the core ships none.
    fn lift_elementwise(
        src: &str,
        name: &str,
        dtypes: &[ElementKind],
    ) -> Result<Lifted, LiftError> {
        super::lift_elementwise(src, name, dtypes, cuda_unary, cuda_binary)
    }

    /// CUDA unary math intrinsic → [`UnaryOp`], or `None` (unrecognized → residue).
    ///
    /// `__expf` / `__logf` are deliberately absent: they are CUDA's fast-math
    /// approximations, and the shared lowering spells `Exp`/`Log` as the accurate
    /// `expf`/`logf`. Lifting them to `Exp`/`Log` would strip a numerics-changing
    /// optimization silently (`docs/idiom-lifting-design.md` §2, rule 2), so they
    /// refuse until an `Approx` qualifier can carry the source's choice.
    fn cuda_unary(name: &str) -> Option<UnaryOp> {
        Some(match name {
            "expf" => UnaryOp::Exp,
            "logf" => UnaryOp::Log,
            "sqrtf" | "__fsqrt_rn" => UnaryOp::Sqrt,
            "rsqrtf" => UnaryOp::Rsqrt,
            "fabsf" | "fabs" | "abs" => UnaryOp::Abs,
            "tanhf" => UnaryOp::Tanh,
            "sinf" => UnaryOp::Sin,
            "cosf" => UnaryOp::Cos,
            "floorf" => UnaryOp::Floor,
            "ceilf" => UnaryOp::Ceil,
            "truncf" => UnaryOp::Trunc,
            "exp2f" => UnaryOp::Exp2,
            _ => return None,
        })
    }

    /// CUDA binary math intrinsic → [`BinaryOp`], or `None`. Note `fmaxf`/`fminf`
    /// are IEEE NaN-**suppressing** ([`BinaryOp::FmaxIeee`]/`FminIeee`), distinct
    /// from the NaN-propagating `Max`/`Min`.
    fn cuda_binary(name: &str) -> Option<BinaryOp> {
        Some(match name {
            "fmaxf" | "fmax" => BinaryOp::FmaxIeee,
            "fminf" | "fmin" => BinaryOp::FminIeee,
            "pow" | "powf" => BinaryOp::Pow,
            "atan2f" => BinaryOp::Atan2,
            "copysignf" => BinaryOp::Copysign,
            _ => return None,
        })
    }

    const F32: &[ElementKind] = &[ElementKind::F32];

    fn body(src: &str) -> ScalarExpr {
        lift_elementwise(src, "lifted", F32).unwrap().op.body
    }

    #[test]
    fn lifts_fused_multiply_add() {
        let src = "__global__ void k(const float* in0, const float* in1, const float* in2, float* out, long long n) {\n\
                   long long i = blockIdx.x*blockDim.x+threadIdx.x;\n\
                   for (; i < n; i += gridDim.x*blockDim.x) { out[i] = in0[i] * in1[i] + in2[i]; }\n}";
        let lifted = lift_elementwise(src, "fma", F32).unwrap();
        assert_eq!(lifted.n_inputs, 3);
        // Add(Mul(Input0,Input1), Input2)
        assert_eq!(
            lifted.op.body,
            ScalarExpr::Add(
                Box::new(ScalarExpr::Mul(
                    Box::new(ScalarExpr::Input(0)),
                    Box::new(ScalarExpr::Input(1)),
                )),
                Box::new(ScalarExpr::Input(2)),
            )
        );
    }

    #[test]
    fn a_lift_carries_no_hints_until_a_frontend_attaches_them() {
        use unpopped_vocab::TargetId;
        let src =
            "__global__ void k(const float* in0, float* out, long long n){ out[i] = in0[i]; }";
        let lifted = lift_elementwise(src, "id", F32).unwrap();
        assert!(lifted.hints.is_empty());
        let target = TargetId::parse("cuda:sm80").expect("a grammar-valid token");
        let hint = Hint::new(HintKind::Unroll(4), target, Origin::InHouse).with_span(3, 9);
        assert_eq!(hint.source_span, Some((3, 9)));
        let before = lifted.op.clone();
        let hinted = lifted.with_hints(vec![hint.clone()]);
        assert_eq!(hinted.hints, vec![hint]);
        // Advisory only: the op is the one the lift produced.
        assert_eq!(hinted.op, before);
    }

    #[test]
    fn lifts_unary_intrinsic() {
        let src = "__global__ void k(const float* in0, float* out, long long n){ out[i] = expf(in0[i]); }";
        assert_eq!(
            body(src),
            ScalarExpr::Unary(UnaryOp::Exp, Box::new(ScalarExpr::Input(0)))
        );
    }

    #[test]
    fn fast_math_intrinsics_refuse_rather_than_become_the_accurate_function() {
        // `__expf`/`__logf` differ from `expf`/`logf` by more than rounding, and
        // a lift that re-emitted `expf` would silently change the numerics.
        for f in ["__expf", "__logf"] {
            let src = format!(
                "__global__ void k(const float* in0, float* out, long long n){{ out[i] = {f}(in0[i]); }}"
            );
            let err = lift_elementwise(&src, "lifted", F32).err();
            assert!(
                matches!(err, Some(LiftError::Unrecognized(_))),
                "{f} must be Unrecognized, got {err:?}"
            );
        }
        // Positive control: the accurate spellings still lift.
        for f in ["expf", "logf"] {
            let src = format!(
                "__global__ void k(const float* in0, float* out, long long n){{ out[i] = {f}(in0[i]); }}"
            );
            assert!(
                lift_elementwise(&src, "lifted", F32).is_ok(),
                "{f} must lift"
            );
        }
    }

    #[test]
    fn lifts_relu_as_ieee_fmax_not_torch_max() {
        // CUDA fmaxf is IEEE NaN-suppressing — must map to FmaxIeee, not Max.
        let src = "__global__ void k(const float* in0, float* out, long long n){ out[i] = fmaxf(in0[i], 0.0f); }";
        assert_eq!(
            body(src),
            ScalarExpr::Binary(
                BinaryOp::FmaxIeee,
                Box::new(ScalarExpr::Input(0)),
                Box::new(ScalarExpr::Const(0.0)),
            )
        );
    }

    #[test]
    fn precedence_and_parens() {
        let src = "__global__ void k(const float* in0, const float* in1, float* out, long long n){ out[i] = (in0[i] + in1[i]) * 2.0f; }";
        assert_eq!(
            body(src),
            ScalarExpr::Mul(
                Box::new(ScalarExpr::Add(
                    Box::new(ScalarExpr::Input(0)),
                    Box::new(ScalarExpr::Input(1)),
                )),
                Box::new(ScalarExpr::Const(2.0)),
            )
        );
    }

    #[test]
    fn refuses_non_elementwise_index() {
        // A neighbor read `in0[i+1]` is not elementwise — residue, not mis-lift.
        let src =
            "__global__ void k(const float* in0, float* out, long long n){ out[i] = in0[i+1]; }";
        assert!(matches!(
            lift_elementwise(src, "x", F32),
            Err(LiftError::Unrecognized(_))
        ));
    }

    #[test]
    fn shared_memory_is_inexpressible_residue() {
        // A construct with no neutral-IR representation → inexpressible-residue,
        // "leave it in the source language".
        let smem = "__global__ void k(float* out){ __shared__ float s[32]; out[i] = s[0]; }";
        let e = lift_elementwise(smem, "x", F32).unwrap_err();
        assert_eq!(e, LiftError::Inexpressible("__shared__".into()));
        assert_eq!(e.refusal(), ConsumeRefusal::InexpressibleResidue);
    }

    #[test]
    fn unknown_call_is_unrecognized_but_expressible() {
        // KISS-Ops could express `mystery` if it were a known op; the recognizer
        // just doesn't map it → unrecognized-but-expressible (a recognizer gap).
        let unk = "__global__ void k(const float* in0, float* out){ out[i] = mystery(in0[i]); }";
        let e = lift_elementwise(unk, "x", F32).unwrap_err();
        assert!(matches!(e, LiftError::Unrecognized(_)));
        assert_eq!(e.refusal(), ConsumeRefusal::UnrecognizedButExpressible);
    }

    #[test]
    fn refusal_maps_the_kiss_consume_categories() {
        assert_eq!(LiftError::NotAKernel.refusal(), ConsumeRefusal::NotAKernel);
        assert_eq!(
            LiftError::NotElementwise.refusal(),
            ConsumeRefusal::WrongOpClass
        );
    }

    #[test]
    fn rejects_non_kernel_and_non_elementwise() {
        assert_eq!(
            lift_elementwise("int f(){return 0;}", "x", F32).unwrap_err(),
            LiftError::NotAKernel
        );
        assert_eq!(
            lift_elementwise("__global__ void k(){ int z = 3; }", "x", F32).unwrap_err(),
            LiftError::NotElementwise
        );
    }
}
