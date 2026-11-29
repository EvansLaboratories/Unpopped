// SPDX-License-Identifier: MIT OR Apache-2.0
//! Source-language → IR converters (IR-hub Phase 4) — the source-language side of the translation hub,
//! built on **tree-sitter**. This crate was the `convert` feature of `unpopped` until 0.46.0 (ROADMAP U31).
//!
//! Instead of a hand-written parser (the pilot in `lift.rs`), these frontends
//! reuse mature tree-sitter grammars (none is bundled here: CUDA's lives in
//! Baracuda's `baracuda-cuda-parse`, Slang's in Vulkane's `vulkane-slang-parse`, see below): parse
//! source into an error-tolerant CST, recognize the expressible idioms
//! (grid-stride / dispatch elementwise, …) into the neutral IR (`OpDef`), and
//! keep whatever doesn't map as a typed [`LiftError`] residue
//! ([`LiftError::Unrecognized`] / [`LiftError::Inexpressible`]).
//! Error tolerance is a feature — unrecognized constructs stay as intact subtrees
//! we refuse rather than mis-lift; portability scales with the lift fraction.
//!
//! Because `tree-sitter-slang` and `tree-sitter-cuda` are both built on `tree-sitter-cpp`, a
//! Slang elementwise store parses into the SAME `assignment_expression` /
//! `subscript_expression` / `binary_expression` node shapes as CUDA — so ONE CST walk serves every C-family language, differing only in
//! naming conventions (`out`/`in` are HLSL keywords, so Slang uses
//! `output`/`input{k}`) and the kernel/residue markers.
//!
//! # The shape: one walk, many [`Frontend`]s
//!
//! That sharing used to be implicit — eight public wrappers, one per
//! (language × op-class), each repeating the same four-step preamble before
//! calling a shared walker. It is now explicit: a [`Frontend`] value carries
//! everything a language contributes (kernel marker, residue list, buffer
//! naming, and a `parse` function pointer), and [`lift_elementwise`],
//! [`lift_reduction`], [`lift_scan`] and [`lift`] take one.
//!
//! No descriptor is supplied here: a caller defines one with [`Frontend::new`], and
//! `a_caller_defined_frontend_lifts_through_the_shared_walkers` proves the walkers
//! read the descriptor rather than hardcoding this crate's.
//!
//! # No grammar is here (CUDA left in 0.30.0, Slang in 0.37.0)
//!
//! `parse_cuda`, the CUDA residue list, the `CUDA` descriptor and the
//! `tree-sitter-cuda` dependency moved out: Baracuda owns CUDA in this ecosystem
//! and supplies the parser as `baracuda-cuda-parse` (and the emitter as
//! `baracuda-cuda-emit`). That crate depends on this one for [`Frontend`] and the
//! shared walkers, so this crate cannot depend back (a cycle) and carries no CUDA
//! tests; the CUDA golden vectors live in `baracuda-cuda-parse/tests/convert.rs`.
//! `tests/neutral_core_names_no_cuda_grammar.rs` guards the absence.
//!
//! Slang followed in 0.37.0: `parse_slang`, the Slang residue list, the `SLANG` descriptor and
//! the `tree-sitter-slang` dependency are gone from the shipped crate (the emitter and the
//! parser are Vulkane's: `vulkane-slang-emit`, `vulkane-slang-parse`). The tests build their own
//! Slang `Frontend` from a dev-dependency.

mod entry_model;
mod kernel_body;
pub use entry_model::{
    EntryModel, EntryModelError, EntryModelFn, Resource, ResourceKind, Semantic,
};
pub use kernel_body::{
    KernelLiftError, LiftContext, lift_kernel, lift_kernel_in, lift_kernel_launched,
};

use tree_sitter::{Node, Tree};
use unpopped::ir::{BinaryOp, Expr, OpDef, ReduceOp, ScalarExpr, UnaryOp};
use unpopped::lift::{LiftError, LiftProvenance, Lifted};
use unpopped::resource_map::ResourceMap;
use unpopped_vocab::ElementKind;

/// What a source language contributes to lifting — everything that is NOT the
/// CST walk.
///
/// # Why this type exists
///
/// Measured before writing it: this module is ~620 non-test lines, of which the
/// language-specific surface is **two grammar references, two residue lists, and
/// eight thin wrappers** that repeat the same four-step preamble (kernel marker
/// → residue check → parse → walk) three times per language. Eleven private
/// walkers do the actual work and **both languages share all eleven** —
/// `tree-sitter-slang` is built on `tree-sitter-cpp`, so a Slang elementwise
/// store parses into the same `assignment_expression` / `subscript_expression`
/// node shapes as CUDA.
///
/// So the parser in the neutral crate is really a **C-family CST walker** that a
/// language feeds, and the language-specific part is a grammar binding, not
/// parsing logic. Naming the seam has two payoffs: the duplicated preamble
/// collapses to one function, and the grammar dependency is isolated behind a
/// `fn` pointer — which is what made moving CUDA's into a per-target crate
/// (`baracuda-cuda-parse`, which supplies its own [`Frontend`]) mechanical
/// rather than a rewrite.
///
/// # Ingest is not the same coupling as emit
///
/// Worth stating, because the two look alike and are not. What a generator
/// **emits** is its vendor coupling: a kernel spelling `__half2float` only runs
/// on CUDA. What it **reads** is not — a C compiler that parses C is not thereby
/// a C program. Reading CUDA source into neutral IR is a frontend, and the
/// reason it moved out is narrower than neutrality: it is the grammar
/// *dependency*, not the act of parsing.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct Frontend {
    /// Language name, for diagnostics.
    pub name: &'static str,
    /// A substring whose presence marks source as a kernel in this language.
    /// Absent ⇒ [`LiftError::NotAKernel`] before any parsing is attempted.
    pub kernel_marker: &'static str,
    /// Constructs this frontend refuses as residue — hand-optimized machinery
    /// (shared memory, atomics, barriers, library calls) that belongs in the
    /// source language rather than the neutral IR.
    pub residue: &'static [&'static str],
    /// The output buffer's parameter name.
    pub out_name: &'static str,
    /// The input buffer prefix, so `{in_prefix}{K}` names operand `K`.
    pub in_prefix: &'static str,
    /// Parse source into an error-tolerant CST.
    ///
    /// A function pointer rather than a generic or a trait object: it is the
    /// **only** member that needs a grammar crate, so keeping it a plain pointer
    /// is what lets a target-specific crate hand one in without this crate
    /// depending on any grammar at all.
    ///
    /// The shared walkers read C-family node and field names, notably a
    /// `subscript_expression`'s `indices` field, so the grammar must be
    /// `tree-sitter-cpp`-shaped (`tree-sitter-c` names that field `index`, and a lift
    /// through it finds no operand).
    pub parse: fn(&str) -> Option<Tree>,
    /// A one-argument math call's name in this language to the IR op it computes, or
    /// `None` (the lift then refuses `name(_)` as unrecognized). [`Frontend::new`]
    /// defaults it to CUDA's spellings (`expf`, `sqrtf`, ...); a language that spells
    /// them otherwise (OpenCL C overloads `exp`/`sqrt`) supplies its own through
    /// [`Frontend::with_intrinsics`]. Map a fast-math variant (`__expf`) to `None`, not to
    /// the accurate op: lifting it would strip a numerics-changing choice silently.
    pub unary_fn: fn(&str) -> Option<UnaryOp>,
    /// The two-argument counterpart of [`Frontend::unary_fn`]; same default and override.
    pub binary_fn: fn(&str) -> Option<BinaryOp>,
    /// How this language's entry point differs from "a function whose parameters are the buffers" (Slang: file-scope resources and
    /// semantic parameters), or `None` (the default, and CUDA's). [`Frontend::with_entry_model`] sets it.
    pub entry_model: Option<EntryModelFn>,
}

impl Frontend {
    /// A frontend from its six parts, in field order. The way to build one from another
    /// crate: `Frontend` is `#[non_exhaustive]`, so a struct literal is not available
    /// outside this crate and a future field is not a breaking change.
    #[must_use]
    pub const fn new(
        name: &'static str,
        kernel_marker: &'static str,
        residue: &'static [&'static str],
        out_name: &'static str,
        in_prefix: &'static str,
        parse: fn(&str) -> Option<Tree>,
    ) -> Self {
        Self {
            name,
            kernel_marker,
            residue,
            out_name,
            in_prefix,
            parse,
            unary_fn: unpopped::lift::unary_fn,
            binary_fn: unpopped::lift::binary_fn,
            entry_model: None,
        }
    }

    /// This frontend with a reader of the language's entry points (`docs/options-u19-slang-entry-model.md`).
    #[must_use]
    pub const fn with_entry_model(self, entry_model: EntryModelFn) -> Self {
        Self {
            entry_model: Some(entry_model),
            ..self
        }
    }

    /// This frontend with its own math-call tables in place of CUDA's defaults.
    #[must_use]
    pub const fn with_intrinsics(
        self,
        unary_fn: fn(&str) -> Option<UnaryOp>,
        binary_fn: fn(&str) -> Option<BinaryOp>,
    ) -> Self {
        Self {
            unary_fn,
            binary_fn,
            ..self
        }
    }
}

/// The four-step preamble every lifter shares: kernel marker, residue refusal,
/// parse, then hand the CST to a walker.
///
/// Ordering is deliberate. The marker check is a substring test and comes first
/// so non-kernel input costs nothing. The residue check comes **before** parsing
/// so an `atomicAdd` kernel is refused as *inexpressible* rather than parsed and
/// then found unrecognizable — different diagnoses for different facts, and the
/// caller acts on them differently.
fn prepared(fe: &Frontend, src: &str) -> Result<Tree, LiftError> {
    if !src.contains(fe.kernel_marker) {
        return Err(LiftError::NotAKernel);
    }
    reject_markers(src, fe.residue)?;
    (fe.parse)(src).ok_or(LiftError::NotAKernel)
}

/// Lift a grid-stride / dispatch **elementwise** kernel into an [`OpDef`] by
/// walking its tree-sitter CST.
///
/// Recognizes `{out_name}[i] = <expr>;` where the body is arithmetic over
/// `{in_prefix}K[i]`, literals, and math intrinsics; refuses anything else as a
/// typed [`LiftError`] residue. Buffers are found by the frontend's naming
/// convention; see [`lift_elementwise_with`] to declare them.
pub fn lift_elementwise(
    fe: &Frontend,
    src: &str,
    name: &str,
    dtypes: &[ElementKind],
) -> Result<Lifted, LiftError> {
    lift_elementwise_with(fe, src, name, dtypes, None)
}

/// [`lift_elementwise`] with the buffers and `Params` declared by `resources`.
///
/// With `Some(map)` the output is the map's one `Write`/`ReadWrite` buffer, operand `K` is
/// the map's `K`th `Read` buffer in declaration order (whatever the source calls it), and a
/// declared `Params` field is `ScalarExpr::Param(K)`. A name the map does not declare is
/// [`LiftError::UndeclaredResource`], never a fallback to inference. With `None` this is
/// [`lift_elementwise`].
pub fn lift_elementwise_with(
    fe: &Frontend,
    src: &str,
    name: &str,
    dtypes: &[ElementKind],
    resources: Option<&ResourceMap>,
) -> Result<Lifted, LiftError> {
    let tree = prepared(fe, src)?;
    let names = Names::resolve(fe, resources)?;
    lift_store(&tree, src, name, dtypes, &names).map(|l| finished(l, resources))
}

/// The `(index, rhs)` of each store to `{out}0 .. {out}{n-1}`: refused when one has no store, when `{out}{n}` is stored
/// (an undeclared output), or when the stores are not all at one index.
fn multi_stores<'t>(
    tree: &'t Tree,
    src: &str,
    out: &str,
    n: usize,
) -> Result<Vec<(String, Node<'t>)>, LiftError> {
    let out_of = |k: usize| format!("{out}{k}");
    if find_out_store(tree.root_node(), src, &out_of(n)).is_some() {
        return Err(LiftError::Unrecognized(format!(
            "a store to `{}` but only {n} output(s) declared",
            out_of(n)
        )));
    }
    let mut stores = Vec::with_capacity(n);
    for k in 0..n {
        let store = find_out_store(tree.root_node(), src, &out_of(k))
            .ok_or_else(|| LiftError::Unrecognized(format!("no `{}[i] = ..` store", out_of(k))))?;
        stores.push(store);
    }
    if stores.iter().any(|(i, _)| *i != stores[0].0) {
        return Err(LiftError::Unrecognized(
            "the output stores are not all at one index".into(),
        ));
    }
    Ok(stores)
}

/// Lift a grid-stride / dispatch elementwise kernel that **stores several outputs** (ROADMAP U67).
///
/// Output `K` is the buffer named `{out_name}{K}` (`output0`, `output1`, ... for a frontend whose
/// `out_name` is `output`), one store `{out_name}{K}[i] = <expr>;` each, all at the one index `i`.
/// `out_dtypes[K]` is output `K`'s own element type: `None` is the key dtype, `Some(U8)` a mask beside
/// a float value (what [`OpDef::elementwise_multi_hetero`] admits; the plan, not this lift, checks
/// that the `U8` body is a comparison). The count of outputs is `out_dtypes.len()`.
///
/// Refused, never half lifted: a declared output with no store, a store to `{out_name}{N}` with
/// `N == out_dtypes.len()` (an output the caller did not declare would be dropped silently), and
/// stores at different indices. Buffers are inferred from names; a [`ResourceMap`] declares one output
/// and is not read here.
///
/// # Errors
/// [`LiftError::NotAKernel`], [`LiftError::Inexpressible`], [`LiftError::NotElementwise`] and
/// [`LiftError::Unrecognized`] as for [`lift_elementwise`].
pub fn lift_elementwise_multi(
    fe: &Frontend,
    src: &str,
    name: &str,
    dtypes: &[ElementKind],
    out_dtypes: &[Option<ElementKind>],
) -> Result<Lifted, LiftError> {
    if out_dtypes.is_empty() {
        return Err(LiftError::Unrecognized(
            "a multi-output lift declares at least one output".into(),
        ));
    }
    let tree = prepared(fe, src)?;
    let names = Names::resolve(fe, None)?;
    let stores = multi_stores(&tree, src, fe.out_name, out_dtypes.len())?;
    let idx_var = stores[0].0.clone();
    let mut w = Walk {
        src,
        idx_var,
        names: &names,
        max_input: None,
        locals: local_bindings(tree.root_node(), src),
        resolving: Vec::new(),
        identity_casts: compute_spellings(dtypes),
    };
    let mut bodies = Vec::with_capacity(stores.len());
    for ((_, rhs), dt) in stores.into_iter().zip(out_dtypes) {
        let (rhs, mask) = match dt {
            Some(ElementKind::U8) => (strip_store_cast(rhs, w.src, U8_SPELLINGS), true),
            _ => (rhs, false),
        };
        let e = w.expr(rhs)?;
        bodies.push((Expr(if mask { predicate_of(e) } else { e }), *dt));
    }
    let n_inputs = w.max_input.map_or(0, |m| m + 1);
    Ok(Lifted::inferred(
        OpDef::elementwise_multi_hetero(name, n_inputs, dtypes, bodies),
        n_inputs,
    ))
}

/// C spellings of a compute dtype, for the casts that are the identity on it (`float` on `F32`).
fn compute_spellings(dtypes: &[ElementKind]) -> &'static [&'static str] {
    match dtypes.first() {
        Some(ElementKind::F32 | ElementKind::F32Strict) => &["float"],
        Some(ElementKind::F64) => &["double"],
        _ => &[],
    }
}

/// C spellings of `U8`, for the store-site conversion of a mask output (`(uint8_t)tmp0`).
const U8_SPELLINGS: &[&str] = &["uint8_t", "unsigned char", "uchar"];

/// `rhs` without the conversion to the output's own element type that a store carries (the IR applies it at
/// the store site, so it is not part of the body): `(uint8_t)v` and `((uint8_t)v)` give `v`.
fn strip_store_cast<'t>(rhs: Node<'t>, src: &str, spellings: &[&str]) -> Node<'t> {
    match rhs.kind() {
        "parenthesized_expression" => rhs
            .named_child(0)
            .map_or(rhs, |c| strip_store_cast(c, src, spellings)),
        "cast_expression" => {
            let ty = rhs
                .child_by_field_name("type")
                .and_then(|t| t.utf8_text(src.as_bytes()).ok())
                .map(str::trim);
            match (ty, rhs.child_by_field_name("value")) {
                (Some(t), Some(v)) if spellings.contains(&t) => v,
                _ => rhs,
            }
        }
        _ => rhs,
    }
}

/// A `U8` mask output's body must be a comparison. The Slang emitter spells a comparison as the 0/1 float
/// `(c ? 1.0 : 0.0)`; that is exactly `c` as a mask, so `Select(c, 1.0, 0.0)` with `c` a comparison is `c`.
fn predicate_of(e: ScalarExpr) -> ScalarExpr {
    match e {
        ScalarExpr::Select(c, one, zero)
            if matches!(*c, ScalarExpr::Binary(op, ..) if is_cmp(op))
                && matches!(*one, ScalarExpr::Const(v) if v == 1.0)
                && matches!(*zero, ScalarExpr::Const(v) if v == 0.0) =>
        {
            *c
        }
        other => other,
    }
}

fn is_cmp(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::CmpEq
            | BinaryOp::CmpNe
            | BinaryOp::CmpLt
            | BinaryOp::CmpLe
            | BinaryOp::CmpGt
            | BinaryOp::CmpGe
    )
}

/// The names a lift resolves buffers and `Params` through: the frontend's naming
/// convention, or a caller's declared [`ResourceMap`].
struct Names<'a> {
    out: &'a str,
    in_prefix: &'a str,
    unary_fn: fn(&str) -> Option<UnaryOp>,
    binary_fn: fn(&str) -> Option<BinaryOp>,
    /// `Some` exactly when a [`ResourceMap`] was supplied: operand `K` is `inputs[K]`.
    inputs: Option<Vec<&'a str>>,
    /// `Params` field names, in `ScalarExpr::Param` order (empty when inferred).
    params: Vec<&'a str>,
}

impl<'a> Names<'a> {
    fn resolve(fe: &'a Frontend, map: Option<&'a ResourceMap>) -> Result<Self, LiftError> {
        let Some(map) = map else {
            return Ok(Names {
                out: fe.out_name,
                in_prefix: fe.in_prefix,
                unary_fn: fe.unary_fn,
                binary_fn: fe.binary_fn,
                inputs: None,
                params: Vec::new(),
            });
        };
        map.check()
            .map_err(|e| LiftError::BadResourceMap(format!("{e:?}")))?;
        let out = map
            .output_name()
            .ok_or_else(|| LiftError::BadResourceMap("no output buffer".into()))?;
        Ok(Names {
            out,
            in_prefix: fe.in_prefix,
            unary_fn: fe.unary_fn,
            binary_fn: fe.binary_fn,
            inputs: Some(map.input_names()),
            params: map.param_names(),
        })
    }

    fn declared(&self) -> bool {
        self.inputs.is_some()
    }

    /// The operand index `base` names, or `None` when it names no operand.
    fn input(&self, base: &str) -> Option<u8> {
        match &self.inputs {
            Some(names) => names
                .iter()
                .position(|n| *n == base)
                .and_then(|k| u8::try_from(k).ok()),
            None => base
                .strip_prefix(self.in_prefix)
                .and_then(|d| d.parse().ok()),
        }
    }
}

/// Stamp how the buffers were found onto a finished lift.
fn finished(mut lifted: Lifted, map: Option<&ResourceMap>) -> Lifted {
    lifted.provenance = if map.is_some() {
        LiftProvenance::Declared
    } else {
        LiftProvenance::Inferred
    };
    lifted.resources = map.cloned();
    lifted
}

/// Lift a naive accumulator-loop full **reduction** into an [`OpDef`].
///
/// Reduce-op mapping: `acc += e` / `acc = acc + e` → [`ReduceOp::Sum`];
/// `acc *= e` / `acc = acc * e` → [`ReduceOp::Prod`]; `acc = fmaxf(acc, e)` →
/// [`ReduceOp::Max`]; `fminf` → [`ReduceOp::Min`]. This recognizes the IDIOM,
/// not the loop bounds — the reduced extent is the caller's `StructureKey`, set
/// at generate time.
pub fn lift_reduction(
    fe: &Frontend,
    src: &str,
    name: &str,
    dtypes: &[ElementKind],
) -> Result<Lifted, LiftError> {
    lift_reduction_with(fe, src, name, dtypes, None)
}

/// [`lift_reduction`] with declared resources; see [`lift_elementwise_with`].
pub fn lift_reduction_with(
    fe: &Frontend,
    src: &str,
    name: &str,
    dtypes: &[ElementKind],
    resources: Option<&ResourceMap>,
) -> Result<Lifted, LiftError> {
    let tree = prepared(fe, src)?;
    let names = Names::resolve(fe, resources)?;
    lift_reduce_store(&tree, src, name, dtypes, &names).map(|l| finished(l, resources))
}

/// Lift a **scan** (prefix cumulative) into an [`OpDef`]: the naive inclusive-forward loop, an
/// **exclusive** one (the running store comes before the update, `out[i] = acc; acc += in[i];`)
/// and a **reverse** one (the loop counts down to zero, `for (i = k - 1; i >= 0; --i)`); the two
/// compose. A descending loop that stops short of index 0 is declined (ROADMAP E18).
///
/// Recognizes `T acc = init; for(...) { acc <reduce> <pre>; out[i] = acc; }` —
/// the running accumulator stored INSIDE the loop at `out[i]` (vs a reduction's
/// `out[0]` after it). Monoid from the update (`+=` → cumsum, `*=` → cumprod,
/// `fmaxf` → cummax, `fminf` → cummin); `<pre>` is the per-element pre-map
/// (reuses the elementwise walk). Lifts as an inclusive forward scan on
/// `axis = 0` (the 1-D reading of the flat loop); a higher-rank row-scan sets
/// the axis via a matching-rank `StructureKey`. `Mean` is not a monoid, and
/// `fmaxf`/`fminf`/`+=`/`*=` never produce it, so it cannot arise here.
pub fn lift_scan(
    fe: &Frontend,
    src: &str,
    name: &str,
    dtypes: &[ElementKind],
) -> Result<Lifted, LiftError> {
    lift_scan_with(fe, src, name, dtypes, None)
}

/// [`lift_scan`] with declared resources; see [`lift_elementwise_with`].
pub fn lift_scan_with(
    fe: &Frontend,
    src: &str,
    name: &str,
    dtypes: &[ElementKind],
    resources: Option<&ResourceMap>,
) -> Result<Lifted, LiftError> {
    let tree = prepared(fe, src)?;
    let names = Names::resolve(fe, resources)?;
    lift_scan_store(&tree, src, name, dtypes, &names).map(|l| finished(l, resources))
}

/// Lift a kernel of unknown op-class: elementwise, then reduction, then scan
/// (the three are mutually exclusive by store shape).
pub fn lift(
    fe: &Frontend,
    src: &str,
    name: &str,
    dtypes: &[ElementKind],
) -> Result<Lifted, LiftError> {
    lift_with(fe, src, name, dtypes, None)
}

/// [`lift`] with declared resources; see [`lift_elementwise_with`].
pub fn lift_with(
    fe: &Frontend,
    src: &str,
    name: &str,
    dtypes: &[ElementKind],
    resources: Option<&ResourceMap>,
) -> Result<Lifted, LiftError> {
    lift_elementwise_with(fe, src, name, dtypes, resources)
        .or_else(|_| lift_reduction_with(fe, src, name, dtypes, resources))
        .or_else(|_| lift_scan_with(fe, src, name, dtypes, resources))
}

/// Refuse the first construct we cannot express in the IR — it belongs in the
/// source language (residue).
fn reject_markers(src: &str, markers: &[&str]) -> Result<(), LiftError> {
    for m in markers {
        if src.contains(m) {
            return Err(LiftError::Inexpressible((*m).to_string()));
        }
    }
    Ok(())
}

/// Shared tail: find the `{out_name}[i] = <rhs>` store, walk the RHS into a
/// `ScalarExpr` (`{in_prefix}{K}[i]` → `Input(K)`), and build the [`OpDef`].
fn lift_store(
    tree: &Tree,
    src: &str,
    name: &str,
    dtypes: &[ElementKind],
    names: &Names,
) -> Result<Lifted, LiftError> {
    let out_name = names.out;
    let (idx_var, rhs) =
        find_out_store(tree.root_node(), src, out_name).ok_or(LiftError::NotElementwise)?;
    let mut w = Walk {
        src,
        idx_var,
        names,
        max_input: None,
        locals: local_bindings(tree.root_node(), src),
        resolving: Vec::new(),
        identity_casts: &[],
    };
    let body = w.expr(rhs)?;
    let n_inputs = w.max_input.map_or(0, |m| m + 1);
    Ok(Lifted::inferred(
        OpDef::elementwise(name, n_inputs, dtypes, Expr(body)),
        n_inputs,
    ))
}

/// Shared scan tail: find the in-loop `{out_name}[i] = acc` running store, find
/// the reduce update of `acc`, walk its per-element `pre`, and build an inclusive
/// forward [`OpDef::scan`] on axis 0 (`post = reduced(0)`, the plain prefix).
fn lift_scan_store(
    tree: &Tree,
    src: &str,
    name: &str,
    dtypes: &[ElementKind],
    names: &Names,
) -> Result<Lifted, LiftError> {
    let out_name = names.out;
    let (acc, store) =
        find_running_out_store(tree.root_node(), src, out_name).ok_or_else(|| {
            LiftError::Unrecognized(format!("no running `{out_name}[i] = acc` scan store"))
        })?;
    let (op, pre_node) = find_accumulation(tree.root_node(), src, &acc).ok_or_else(|| {
        LiftError::Unrecognized(format!("no recognizable scan update of `{acc}`"))
    })?;
    let (reverse, exclusive) = scan_direction(store, pre_node, src).ok_or_else(|| {
        LiftError::Unrecognized("a descending scan loop that does not end at index 0".into())
    })?;
    let idx_var = first_input_index(pre_node, src, names)
        .ok_or_else(|| LiftError::Unrecognized("scan body reads no inK[idx]".into()))?;
    let mut w = Walk {
        src,
        idx_var,
        names,
        max_input: None,
        locals: local_bindings(tree.root_node(), src),
        resolving: Vec::new(),
        identity_casts: &[],
    };
    let pre = w.expr(pre_node)?;
    let n_inputs = w.max_input.map_or(0, |m| m + 1);
    Ok(Lifted::inferred(
        OpDef::scan(
            name,
            n_inputs,
            dtypes,
            op,
            0, // axis — 1-D reading; caller sets higher rank via the key
            reverse,
            exclusive,
            Expr(pre),
            unpopped::ir::reduced(0),
        ),
        n_inputs,
    ))
}

/// Find an in-loop `{out_name}[<identifier>] = <identifier>` store (the running
/// accumulator written at the scanned axis) and return the accumulator ident.
/// The identifier index (vs. a numeric literal) distinguishes a scan's running
/// store from a reduction's scalar `out[0] = acc`; the bare-identifier RHS
/// distinguishes it from an elementwise `out[i] = <expr>`.
fn find_running_out_store<'t>(
    node: Node<'t>,
    src: &str,
    out_name: &str,
) -> Option<(String, Node<'t>)> {
    if node.kind() == "assignment_expression"
        && let (Some(lhs), Some(rhs)) = (
            node.child_by_field_name("left"),
            node.child_by_field_name("right"),
        )
        && lhs.kind() == "subscript_expression"
        && rhs.kind() == "identifier"
        && lhs
            .child_by_field_name("argument")
            .and_then(|a| a.utf8_text(src.as_bytes()).ok())
            == Some(out_name)
        && subscript_index(lhs, src).is_some()
    {
        return Some((rhs.utf8_text(src.as_bytes()).ok()?.to_string(), node));
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if let Some(hit) = find_running_out_store(child, src, out_name) {
            return Some(hit);
        }
    }
    None
}

/// `(reverse, exclusive)` of a scan whose running store is `store` and whose accumulator update
/// reads `update` (ROADMAP E18). **Exclusive**: the store comes BEFORE the update in the loop
/// body (`out[i] = acc; acc += in[i];`), so `out[i]` excludes element `i`. **Reverse**: the
/// enclosing `for` counts down to zero (`i >= 0` with `--i`, `i--` or `i -= 1`), the only
/// descending shape that visits every element. A descending loop that stops anywhere else
/// skips elements, so it is `None` (declined), never read as the forward scan.
fn scan_direction(store: Node, update: Node, src: &str) -> Option<(bool, bool)> {
    let exclusive = store.start_byte() < update.start_byte();
    let Some(f) = enclosing_for(store) else {
        return Some((false, exclusive));
    };
    let text = |n: Option<Node>| {
        n.and_then(|n| n.utf8_text(src.as_bytes()).ok())
            .unwrap_or("")
            .replace(' ', "")
    };
    let cond = text(f.child_by_field_name("condition"));
    let step = text(f.child_by_field_name("update"));
    if !(step.contains("--") || step.contains("-=")) {
        return Some((false, exclusive));
    }
    (cond.ends_with(">=0") && (step.contains("--") || step.ends_with("-=1")))
        .then_some((true, exclusive))
}

/// The nearest `for_statement` around `node`.
fn enclosing_for(node: Node) -> Option<Node> {
    let mut up = node.parent();
    while let Some(n) = up {
        if n.kind() == "for_statement" {
            return Some(n);
        }
        up = n.parent();
    }
    None
}

/// Shared reduction tail: find `{out_name}[<lit>] = acc`, find the reduce update
/// of `acc`, walk the per-element body, and build a last-axis
/// [`OpDef::reduction`].
fn lift_reduce_store(
    tree: &Tree,
    src: &str,
    name: &str,
    dtypes: &[ElementKind],
    names: &Names,
) -> Result<Lifted, LiftError> {
    let out_name = names.out;
    let (acc, divisor, row) =
        find_scalar_out_store(tree.root_node(), src, out_name).ok_or_else(|| {
            LiftError::Unrecognized(format!("no scalar `{out_name}[..] = acc` store"))
        })?;
    let (op, body_node) = find_accumulation(tree.root_node(), src, &acc).ok_or_else(|| {
        LiftError::Unrecognized(format!("no recognizable reduce update of `{acc}`"))
    })?;
    let op = match divisor {
        None => op,
        Some(d) if op == ReduceOp::Sum && divides_by_loop_bound(d, body_node, src) => {
            ReduceOp::Mean
        }
        Some(_) => {
            return Err(LiftError::Unrecognized(format!(
                "`{out_name}[..] = {acc} / d` is a Mean only when `{acc}` is a Sum and `d` is the loop bound"
            )));
        }
    };
    let idx_var = first_input_index(body_node, src, names)
        .ok_or_else(|| LiftError::Unrecognized("reduction body reads no inK[idx]".into()))?;
    if let Some(r) = row {
        check_row_loop(tree.root_node(), src, &r, &idx_var, body_node)?;
    }
    let mut w = Walk {
        src,
        idx_var,
        names,
        max_input: None,
        locals: local_bindings(tree.root_node(), src),
        resolving: Vec::new(),
        identity_casts: &[],
    };
    let body = w.expr(body_node)?;
    let n_inputs = w.max_input.map_or(0, |m| m + 1);
    Ok(Lifted::inferred(
        OpDef::reduction(name, n_inputs, dtypes, Expr(body), op),
        n_inputs,
    ))
}

/// Find a `{out_name}[<number>] = <ident>` store and return the stored accumulator
/// identifier. The numeric index (vs. an identifier) is what distinguishes a scalar
/// reduction store from an elementwise `out[i] = ...`. The stored value may also be
/// `<ident> / <d>` (a `Mean` post, ROADMAP E18): the divisor node comes back beside the
/// identifier for the caller to check against the loop bound.
fn find_scalar_out_store<'t>(
    node: Node<'t>,
    src: &str,
    out_name: &str,
) -> Option<(String, Option<Node<'t>>, Option<String>)> {
    if node.kind() == "assignment_expression" {
        if let Some(hit) = scalar_store_of(node, src, out_name) {
            return Some(hit);
        }
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if let Some(hit) = find_scalar_out_store(child, src, out_name) {
            return Some(hit);
        }
    }
    None
}

/// `assign` as a scalar `{out_name}[<number>] = acc` or `= acc / d` store.
fn scalar_store_of<'t>(
    assign: Node<'t>,
    src: &str,
    out_name: &str,
) -> Option<(String, Option<Node<'t>>, Option<String>)> {
    let lhs = assign.child_by_field_name("left")?;
    let rhs = assign.child_by_field_name("right")?;
    let named_out = lhs
        .child_by_field_name("argument")?
        .utf8_text(src.as_bytes())
        .ok()?
        == out_name;
    if lhs.kind() != "subscript_expression" || !named_out {
        return None;
    }
    let indices = lhs.child_by_field_name("indices")?;
    let mut c = indices.walk();
    let kids: Vec<Node> = indices.named_children(&mut c).collect();
    let ident = |n: Node| n.utf8_text(src.as_bytes()).ok().map(str::to_string);
    // A literal index is a scalar store; a lone identifier is a row id (`out[r] = acc` after a row
    // loop, checked by `check_row_loop`).
    let row = match kids.as_slice() {
        [k] if k.kind() == "number_literal" => None,
        [k] if k.kind() == "identifier" => Some(ident(*k)?),
        _ => return None,
    };
    if rhs.kind() == "identifier" {
        return Some((ident(rhs)?, None, row));
    }
    let slash = rhs.kind() == "binary_expression"
        && rhs
            .child_by_field_name("operator")?
            .utf8_text(src.as_bytes())
            .ok()?
            == "/";
    let left = rhs.child_by_field_name("left")?;
    if slash && left.kind() == "identifier" {
        return Some((ident(left)?, rhs.child_by_field_name("right"), row));
    }
    None
}

/// A 2-D row loop (ROADMAP E18): `out[r] = acc` after `for (c = 0; c < n; ++c) acc += in[r * n + c]`
/// with `r = get_global_id(0)` is the last-axis reduction of a rank-2 input, one work-item per row.
/// It is only that when `r` really is the work-item's first id and the read index is exactly
/// `r*n+c` for the loop variable `c` and the loop bound `n`; anything else (a read that ignores the
/// row, a different stride) is a different computation and is declined.
fn check_row_loop(
    root: Node,
    src: &str,
    row: &str,
    read_index: &str,
    update: Node,
) -> Result<(), LiftError> {
    let bad = |why: &str| Err(LiftError::Unrecognized(format!("row loop: {why}")));
    let Some(f) = enclosing_for(update) else {
        return bad("no enclosing loop");
    };
    let text = |n: Option<Node>| {
        n.and_then(|n| n.utf8_text(src.as_bytes()).ok())
            .unwrap_or("")
            .replace(' ', "")
    };
    let cond = f.child_by_field_name("condition");
    let bound = text(cond.and_then(|c| c.child_by_field_name("right")));
    let var = text(cond.and_then(|c| c.child_by_field_name("left")));
    if bound.is_empty() || read_index != format!("{row}*{bound}+{var}") {
        return bad("the read index is not row*bound+column");
    }
    if !declared_as_global_id_zero(root, src, row) {
        return bad("the row is not get_global_id(0)");
    }
    Ok(())
}

/// Whether some declaration initialises `name` with `get_global_id(0)`.
fn declared_as_global_id_zero(node: Node, src: &str, name: &str) -> bool {
    if node.kind() == "init_declarator" {
        let text = |f: &str| {
            node.child_by_field_name(f)
                .and_then(|n| n.utf8_text(src.as_bytes()).ok())
        };
        if text("declarator") == Some(name) {
            return text("value").map(|t| t.replace(' ', "")) == Some("get_global_id(0)".into());
        }
    }
    let mut cursor = node.walk();
    node.named_children(&mut cursor)
        .any(|c| declared_as_global_id_zero(c, src, name))
}

/// Whether `divisor` (peeling parentheses and a cast, `(float)n`) is the very expression the
/// accumulating loop runs to: the `for` around `update` has the condition `v < bound` and the
/// divisor's text is `bound`. A divisor that is any other number is not a Mean.
fn divides_by_loop_bound(divisor: Node, update: Node, src: &str) -> bool {
    let Some(f) = enclosing_for(update) else {
        return false;
    };
    let Some(cond) = f.child_by_field_name("condition") else {
        return false;
    };
    let text = |n: Node| n.utf8_text(src.as_bytes()).unwrap_or("").replace(' ', "");
    let bound = match cond.child_by_field_name("right") {
        Some(r) if text(cond).contains('<') => text(r),
        _ => return false,
    };
    peel_cast(divisor, src) == bound
}

/// `n` from `n`, `(n)`, `(float)n` or `(float)(n)`: the text of what is being divided by.
fn peel_cast(n: Node, src: &str) -> String {
    match n.kind() {
        "parenthesized_expression" => n
            .named_child(0)
            .map_or_else(String::new, |c| peel_cast(c, src)),
        "cast_expression" => n
            .child_by_field_name("value")
            .map_or_else(String::new, |c| peel_cast(c, src)),
        _ => n.utf8_text(src.as_bytes()).unwrap_or("").replace(' ', ""),
    }
}

/// Find the reduce-update assignment of `acc` — `acc += e`, `acc *= e`,
/// `acc = acc <+|*> e`, or `acc = fmaxf/fminf(acc, e)` — returning the reduce op
/// and the per-element body node `e`.
fn find_accumulation<'t>(node: Node<'t>, src: &str, acc: &str) -> Option<(ReduceOp, Node<'t>)> {
    if node.kind() == "assignment_expression"
        && let (Some(lhs), Some(op), Some(rhs)) = (
            node.child_by_field_name("left"),
            node.child_by_field_name("operator"),
            node.child_by_field_name("right"),
        )
        && lhs.kind() == "identifier"
        && lhs.utf8_text(src.as_bytes()).ok() == Some(acc)
    {
        match op.utf8_text(src.as_bytes()).unwrap_or("") {
            "+=" => return Some((ReduceOp::Sum, rhs)),
            "*=" => return Some((ReduceOp::Prod, rhs)),
            "=" => {
                if let Some(hit) = classify_reduce_rhs(rhs, src, acc) {
                    return Some(hit);
                }
            }
            _ => {}
        }
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if let Some(hit) = find_accumulation(child, src, acc) {
            return Some(hit);
        }
    }
    None
}

/// `acc + e`, `e + acc`, `acc * e`, `e * acc`: the op and the other operand.
fn reduce_binary<'t>(
    rhs: Node<'t>,
    src: &str,
    is_acc: &dyn Fn(Node) -> bool,
) -> Option<(ReduceOp, Node<'t>)> {
    let l = rhs.child_by_field_name("left")?;
    let r = rhs.child_by_field_name("right")?;
    let other = if is_acc(l) {
        r
    } else if is_acc(r) {
        l
    } else {
        return None;
    };
    match rhs
        .child_by_field_name("operator")?
        .utf8_text(src.as_bytes())
        .unwrap_or("")
    {
        "+" => Some((ReduceOp::Sum, other)),
        "*" => Some((ReduceOp::Prod, other)),
        _ => None,
    }
}

/// `fmaxf/fmax/max/fminf/fmin/min(acc, e)` with `acc` either argument: the op and the other argument.
fn reduce_call<'t>(
    rhs: Node<'t>,
    src: &str,
    is_acc: &dyn Fn(Node) -> bool,
) -> Option<(ReduceOp, Node<'t>)> {
    let fname = rhs
        .child_by_field_name("function")?
        .utf8_text(src.as_bytes())
        .ok()?;
    let args_node = rhs.child_by_field_name("arguments")?;
    let mut c = args_node.walk();
    let args: Vec<Node> = args_node.named_children(&mut c).collect();
    if args.len() != 2 {
        return None;
    }
    let other = if is_acc(args[0]) {
        args[1]
    } else if is_acc(args[1]) {
        args[0]
    } else {
        return None;
    };
    let op = match fname {
        "fmaxf" | "fmax" | "max" => ReduceOp::Max,
        "fminf" | "fmin" | "min" => ReduceOp::Min,
        _ => return None,
    };
    Some((op, other))
}

/// Classify the RHS of `acc = <rhs>` as a reduce update: `acc <+|*> e` (acc on
/// either side) or `fmaxf/fminf(acc, e)`. Returns the op + the body `e`.
fn classify_reduce_rhs<'t>(rhs: Node<'t>, src: &str, acc: &str) -> Option<(ReduceOp, Node<'t>)> {
    let is_acc =
        |n: Node| n.kind() == "identifier" && n.utf8_text(src.as_bytes()).ok() == Some(acc);
    match rhs.kind() {
        "parenthesized_expression" => classify_reduce_rhs(rhs.named_child(0)?, src, acc),
        "binary_expression" => reduce_binary(rhs, src, &is_acc),
        "call_expression" => reduce_call(rhs, src, &is_acc),
        _ => None,
    }
}

/// The index identifier of the first `{in_prefix}{K}[idx]` read in `node` — the
/// reduced-axis loop variable the body iterates over.
fn first_input_index(node: Node, src: &str, names: &Names) -> Option<String> {
    if node.kind() == "subscript_expression"
        && let Some(base) = node
            .child_by_field_name("argument")
            .and_then(|a| a.utf8_text(src.as_bytes()).ok())
        && names.input(base).is_some()
    {
        return subscript_index(node, src);
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if let Some(idx) = first_input_index(child, src, names) {
            return Some(idx);
        }
    }
    None
}

/// Find the `{out_name}[<idx>] = <rhs>` store (an `assignment_expression` whose
/// LHS is a `subscript_expression` on `out_name`) and return `(idx_var, rhs)`.
fn find_out_store<'t>(node: Node<'t>, src: &str, out_name: &str) -> Option<(String, Node<'t>)> {
    if node.kind() == "assignment_expression"
        && let (Some(lhs), Some(rhs)) = (
            node.child_by_field_name("left"),
            node.child_by_field_name("right"),
        )
        && lhs.kind() == "subscript_expression"
        && lhs
            .child_by_field_name("argument")
            .and_then(|a| a.utf8_text(src.as_bytes()).ok())
            == Some(out_name)
        && let Some(idx) = subscript_index(lhs, src)
    {
        return Some((idx, rhs));
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if let Some(hit) = find_out_store(child, src, out_name) {
            return Some(hit);
        }
    }
    None
}

/// The single index identifier inside a `subscript_expression`'s `indices`, or
/// `None` if it isn't a lone identifier.
fn subscript_index(sub: Node, src: &str) -> Option<String> {
    let indices = sub.child_by_field_name("indices")?;
    let mut cursor = indices.walk();
    let kids: Vec<Node> = indices.named_children(&mut cursor).collect();
    if kids.len() != 1 {
        return None;
    }
    flat_index_text(kids[0], src)
}

/// The index expression as text without spaces: a lone identifier (`i`), or a row-major flattening
/// built only from identifiers, `*`, `+` and parentheses (`y * w + x` is `y*w+x`; ROADMAP E18). Two
/// reads agree on the index exactly when their texts do, which is all an elementwise or row-reduction
/// lift needs from it.
fn flat_index_text(n: Node, src: &str) -> Option<String> {
    match n.kind() {
        "identifier" => Some(n.utf8_text(src.as_bytes()).ok()?.to_string()),
        "parenthesized_expression" => {
            Some(format!("({})", flat_index_text(n.named_child(0)?, src)?))
        }
        "binary_expression" => {
            let op = n
                .child_by_field_name("operator")?
                .utf8_text(src.as_bytes())
                .ok()?;
            if op != "*" && op != "+" {
                return None;
            }
            let l = flat_index_text(n.child_by_field_name("left")?, src)?;
            let r = flat_index_text(n.child_by_field_name("right")?, src)?;
            Some(format!("{l}{op}{r}"))
        }
        _ => None,
    }
}

/// Names assigned exactly once in the whole tree, mapped to the single
/// expression node that value came from: either a declaration's initializer
/// (`TYPE x = <expr>;`) or the sole plain reassignment of an
/// already-declared name (`x = <expr>;`, LHS a bare identifier, never a
/// buffer subscript). A name assigned more than once — declared then
/// reassigned, or reassigned more than once — is deliberately absent: this
/// scan does not choose among competing definitions, it only recognizes the
/// case where there is exactly one.
///
/// # Why this is safe where a blind text substitution was not
///
/// This is consulted in exactly one place — [`Walk::expr`]'s `identifier`
/// arm, evaluating a name that appears as a VALUE inside the store's RHS
/// expression. It never touches the store-shape scanners
/// (`find_out_store`/`find_scalar_out_store`/`find_running_out_store`,
/// `find_accumulation`) that run on the raw tree BEFORE a [`Walk`] exists —
/// those look for `{out_name}[i] = <ident>` and `acc <op>= <expr>` by
/// structural shape, never through this map, so a scan/reduction
/// accumulator's own name cannot be silently resolved out from under them
/// the way a global text substitution did (sized in fishstringer's `docs/slang-second-blocker-sizing.md`).
fn local_bindings<'t>(root: Node<'t>, src: &str) -> Vec<(String, Node<'t>)> {
    let mut sites: Vec<(String, Node<'t>)> = Vec::new();
    let mut mutations: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
    collect_binding_sites(root, src, &mut sites, &mut mutations);

    sites
        .into_iter()
        .filter(|(name, _)| mutations.get(name) == Some(&1))
        .collect()
}

/// Every `(name, value-node)` a bare identifier is assigned at via a
/// declaration's initializer or a plain (`=`) reassignment — candidate
/// substitution values. `mutations` separately counts EVERY way a bare
/// identifier's value changes, plain assignment included, but ALSO
/// compound assignment (`+=`/`-=`/…) and increment/decrement (`++`/`--`),
/// none of which contribute a candidate value but all of which must still
/// disqualify a name from the single-assignment fast path.
///
/// Counting compound assignment is not optional: `float acc = 0.0f; ... acc
/// += in0[i]; out[i] = acc;` declares `acc` exactly once by the narrower
/// (declaration-or-`=`) count, so a scanner that only watched `=` would
/// treat `acc` as "safely bound to 0.0" and let a scan's own running
/// accumulator get folded into a bogus constant elementwise store — caught
/// by `scan_reduction_elementwise_are_disjoint` failing exactly that way
/// before this counter existed.
fn collect_binding_sites<'t>(
    n: Node<'t>,
    src: &str,
    sites: &mut Vec<(String, Node<'t>)>,
    mutations: &mut std::collections::HashMap<String, u32>,
) {
    if n.kind() == "init_declarator"
        && let (Some(decl), Some(value)) = (
            n.child_by_field_name("declarator"),
            n.child_by_field_name("value"),
        )
        && decl.kind() == "identifier"
        && let Ok(name) = decl.utf8_text(src.as_bytes())
    {
        sites.push((name.to_string(), value));
        *mutations.entry(name.to_string()).or_insert(0) += 1;
    } else if n.kind() == "assignment_expression"
        && let (Some(left), Some(op), Some(right)) = (
            n.child_by_field_name("left"),
            n.child_by_field_name("operator"),
            n.child_by_field_name("right"),
        )
        && left.kind() == "identifier"
        && let Ok(name) = left.utf8_text(src.as_bytes())
    {
        *mutations.entry(name.to_string()).or_insert(0) += 1;
        if op.utf8_text(src.as_bytes()) == Ok("=") {
            sites.push((name.to_string(), right));
        }
    } else if matches!(n.kind(), "update_expression")
        && let Some(arg) = n.named_child(0)
        && arg.kind() == "identifier"
        && let Ok(name) = arg.utf8_text(src.as_bytes())
    {
        // `x++` / `--x` — no substitutable value, but still a mutation.
        *mutations.entry(name.to_string()).or_insert(0) += 1;
    }
    let mut cursor = n.walk();
    for child in n.named_children(&mut cursor) {
        collect_binding_sites(child, src, sites, mutations);
    }
}

struct Walk<'a> {
    src: &'a str,
    idx_var: String,
    names: &'a Names<'a>,
    max_input: Option<u8>,
    /// See [`local_bindings`]. Consulted only when [`Walk::expr`] hits a bare
    /// `identifier` it cannot otherwise place — never used to rewrite source,
    /// never touching the store/accumulator scanners.
    locals: Vec<(String, Node<'a>)>,
    /// Names currently being resolved through `locals`, so a self-referential
    /// or mutually-referential binding declines as a typed miss instead of
    /// recursing forever.
    resolving: Vec<String>,
    /// C spellings of the compute type: `(float)x` is the identity on a float kernel and lifts as `x`. Empty (every
    /// cast refused) except in [`lift_elementwise_multi`].
    identity_casts: &'static [&'static str],
}

impl<'a> Walk<'a> {
    fn text(&self, n: Node) -> &'a str {
        n.utf8_text(self.src.as_bytes()).unwrap_or("")
    }

    fn expr(&mut self, n: Node) -> Result<ScalarExpr, LiftError> {
        match n.kind() {
            "parenthesized_expression" => {
                let inner = n
                    .named_child(0)
                    .ok_or_else(|| LiftError::Unrecognized("()".into()))?;
                self.expr(inner)
            }
            "binary_expression" => self.binary_expr(n),
            // `cond ? a : b` -> the IR's own ternary, ScalarExpr::Select —
            // already spec'd (KISS-CLASSIFY, the dropout-scaling use) and
            // already lowered by unpopped-cpu-c (F32/F32Strict/F64) and
            // unpopped-slang; no Backend/Lowering change needed here.
            "conditional_expression" => self.conditional_expr(n),
            "unary_expression" => {
                let op = self.field(n, "operator")?;
                let a = self.field(n, "argument")?;
                match self.text(op) {
                    "-" => Ok(ScalarExpr::Unary(UnaryOp::Neg, Box::new(self.expr(a)?))),
                    other => Err(LiftError::Unrecognized(format!("unary '{other}'"))),
                }
            }
            "subscript_expression" => self.subscript_expr(n),
            "number_literal" => {
                let t = self
                    .text(n)
                    .trim_end_matches(['f', 'F', 'l', 'L', 'u', 'U']);
                t.parse::<f64>()
                    .map(ScalarExpr::Const)
                    .map_err(|_| LiftError::Unrecognized(format!("literal {t}")))
            }
            "call_expression" => self.call_expr(n),
            "identifier" => self.identifier_expr(n),
            "cast_expression" => {
                let ty = self.text(self.field(n, "type")?).trim();
                if self.identity_casts.contains(&ty) {
                    self.expr(self.field(n, "value")?)
                } else {
                    Err(LiftError::Unrecognized(format!("cast to '{ty}'")))
                }
            }
            other => Err(LiftError::Unrecognized(format!("node '{other}'"))),
        }
    }

    /// A binary operator or comparison.
    fn binary_expr(&mut self, n: Node) -> Result<ScalarExpr, LiftError> {
        let l = self.field(n, "left")?;
        let r = self.field(n, "right")?;
        let op = self.field(n, "operator")?;
        let (le, re) = (self.expr(l)?, self.expr(r)?);
        Ok(match self.text(op) {
            "+" => ScalarExpr::Add(Box::new(le), Box::new(re)),
            "-" => ScalarExpr::Sub(Box::new(le), Box::new(re)),
            "*" => ScalarExpr::Mul(Box::new(le), Box::new(re)),
            "/" => ScalarExpr::Div(Box::new(le), Box::new(re)),
            // Comparisons — never reachable as a store's own value
            // without `conditional_expression` below, which is the
            // only place a Cmp* result gets consumed (as a Select
            // condition). Kept here rather than duplicated: the
            // grammar parses `a < b` as an ordinary binary_expression
            // whether it sits inside `? :` or not.
            "==" => ScalarExpr::Binary(BinaryOp::CmpEq, Box::new(le), Box::new(re)),
            "!=" => ScalarExpr::Binary(BinaryOp::CmpNe, Box::new(le), Box::new(re)),
            "<" => ScalarExpr::Binary(BinaryOp::CmpLt, Box::new(le), Box::new(re)),
            "<=" => ScalarExpr::Binary(BinaryOp::CmpLe, Box::new(le), Box::new(re)),
            ">" => ScalarExpr::Binary(BinaryOp::CmpGt, Box::new(le), Box::new(re)),
            ">=" => ScalarExpr::Binary(BinaryOp::CmpGe, Box::new(le), Box::new(re)),
            other => return Err(LiftError::Unrecognized(format!("operator '{other}'"))),
        })
    }

    /// `cond ? a : b` as the IR ternary.
    fn conditional_expr(&mut self, n: Node) -> Result<ScalarExpr, LiftError> {
        let cond = self.field(n, "condition")?;
        let cons = self.field(n, "consequence")?;
        let alt = self.field(n, "alternative")?;
        Ok(ScalarExpr::Select(
            Box::new(self.expr(cond)?),
            Box::new(self.expr(cons)?),
            Box::new(self.expr(alt)?),
        ))
    }

    /// An input read `in_k[idx]`.
    fn subscript_expr(&mut self, n: Node) -> Result<ScalarExpr, LiftError> {
        let base = self.text(self.field(n, "argument")?);
        let k: u8 = self.names.input(base).ok_or_else(|| {
            if self.names.declared() {
                LiftError::UndeclaredResource(base.to_string())
            } else {
                LiftError::Unrecognized(format!(
                    "read '{base}[..]' (not {}K)",
                    self.names.in_prefix
                ))
            }
        })?;
        let idx =
            subscript_index(n, self.src).ok_or_else(|| LiftError::Unrecognized("index".into()))?;
        if idx != self.idx_var {
            return Err(LiftError::Unrecognized(format!(
                "non-elementwise index [{idx}] (expected [{}])",
                self.idx_var
            )));
        }
        self.max_input = Some(self.max_input.map_or(k, |m| m.max(k)));
        Ok(ScalarExpr::Input(k))
    }

    /// A one- or two-argument call of a named unary or binary function.
    fn call_expr(&mut self, n: Node) -> Result<ScalarExpr, LiftError> {
        let fname = self.text(self.field(n, "function")?);
        let args_node = self.field(n, "arguments")?;
        let mut cursor = args_node.walk();
        let args: Vec<Node> = args_node.named_children(&mut cursor).collect();
        match args.len() {
            1 => {
                let op = (self.names.unary_fn)(fname)
                    .ok_or_else(|| LiftError::Unrecognized(format!("call '{fname}(_)'")))?;
                Ok(ScalarExpr::Unary(op, Box::new(self.expr(args[0])?)))
            }
            2 => {
                let op = (self.names.binary_fn)(fname)
                    .ok_or_else(|| LiftError::Unrecognized(format!("call '{fname}(_,_)'")))?;
                Ok(ScalarExpr::Binary(
                    op,
                    Box::new(self.expr(args[0])?),
                    Box::new(self.expr(args[1])?),
                ))
            }
            n => Err(LiftError::Unrecognized(format!(
                "call '{fname}' with {n} args"
            ))),
        }
    }

    /// A bound local (resolved by substitution), a parameter, or an undeclared name.
    fn identifier_expr(&mut self, n: Node) -> Result<ScalarExpr, LiftError> {
        let name = self.text(n).to_string();
        let bound = self
            .locals
            .iter()
            .find(|(bn, _)| *bn == name)
            .map(|(_, v)| *v);
        match bound {
            Some(_) if self.resolving.contains(&name) => Err(LiftError::Unrecognized(format!(
                "identifier '{name}' (self-referential binding)"
            ))),
            Some(value) => {
                self.resolving.push(name.clone());
                let result = self.expr(value);
                self.resolving.pop();
                result
            }
            None => {
                if let Some(k) = self.names.params.iter().position(|p| *p == name) {
                    u8::try_from(k)
                        .map(ScalarExpr::Param)
                        .map_err(|_| LiftError::BadResourceMap("more than 255 Params".into()))
                } else if self.names.declared() {
                    Err(LiftError::UndeclaredResource(name))
                } else {
                    Err(LiftError::Unrecognized(format!("identifier '{name}'")))
                }
            }
        }
    }

    fn field<'t>(&self, n: Node<'t>, name: &str) -> Result<Node<'t>, LiftError> {
        n.child_by_field_name(name)
            .ok_or_else(|| LiftError::Unrecognized(format!("missing {name} in {}", n.kind())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Slang front end, defined here: the core carries no grammar. `tree-sitter-slang` is a
    /// dev-dependency, and `Frontend::new` is the entry point a per-target crate uses.
    const SLANG_RESIDUE: &[&str] = &[
        "groupshared",
        "GroupMemoryBarrier",
        "DeviceMemoryBarrier",
        "AllMemoryBarrier",
        "InterlockedAdd",
        "InterlockedCompareExchange",
        "RWByteAddressBuffer",
    ];

    fn parse_slang(src: &str) -> Option<tree_sitter::Tree> {
        let mut parser = tree_sitter::Parser::new();
        parser
            .set_language(&tree_sitter_slang::LANGUAGE_SLANG.into())
            .ok()?;
        parser.parse(src, None)
    }

    /// Slang: `numthreads` compute kernels, `output`/`input{K}` buffers (`out` and `in` are HLSL keywords).
    const SLANG: Frontend = Frontend::new(
        "slang",
        "numthreads",
        SLANG_RESIDUE,
        "output",
        "input",
        parse_slang,
    );

    const F32: &[ElementKind] = &[ElementKind::F32];

    /// A [`Frontend`] this module does not know about lifts through the same
    /// walkers — which is the whole claim.
    ///
    /// Every other test here uses [`SLANG`], so all of them would
    /// still pass if the walkers secretly hardcoded `"out"`/`"in"` and ignored
    /// the descriptor. This one supplies different values for **every** field
    /// and checks the lift still works, so the descriptor is proven to be read
    /// rather than decorative.
    ///
    /// It is also the shape a per-target crate will use once the grammar
    /// bindings move out: hand in a `Frontend`, get the neutral walk.
    #[test]
    fn a_caller_defined_frontend_lifts_through_the_shared_walkers() {
        fn toy_unary(name: &str) -> Option<UnaryOp> {
            (name == "root").then_some(UnaryOp::Sqrt)
        }
        fn toy_binary(name: &str) -> Option<BinaryOp> {
            (name == "peak").then_some(BinaryOp::FmaxIeee)
        }
        const MINE: Frontend = Frontend {
            name: "toy",
            kernel_marker: "TOY_KERNEL",
            residue: &["forbidden_thing"],
            out_name: "dst",
            in_prefix: "src",
            // Reuses the Slang grammar because the CST shapes are C-family; the
            // point under test is the descriptor, not the grammar.
            parse: parse_slang,
            unary_fn: toy_unary,
            binary_fn: toy_binary,
            entry_model: None,
        };
        let src = "TOY_KERNEL void k(float* dst, const float* src0, const float* src1) {\
                   int i = 0; dst[i] = src0[i] + src1[i]; }";
        let lifted = lift_elementwise(&MINE, src, "toy", F32).expect("caller's frontend lifts");
        assert_eq!(
            lifted.op.body,
            ScalarExpr::Add(
                Box::new(ScalarExpr::Input(0)),
                Box::new(ScalarExpr::Input(1))
            ),
            "the walk must honour dst/src naming, not out/in"
        );

        // The marker gates entry: the same body without it is not a kernel.
        assert!(matches!(
            lift_elementwise(&MINE, &src.replace("TOY_KERNEL ", ""), "toy", F32),
            Err(LiftError::NotAKernel)
        ));
        // And the caller's residue list is the one enforced — `groupshared` is
        // Slang's residue, not this frontend's, so it must NOT be refused here.
        let with_slang_residue = src.replace("int i = 0;", "groupshared float s; int i = 0;");
        assert!(
            lift_elementwise(&MINE, &with_slang_residue, "toy", F32).is_ok(),
            "Slang's residue list must not leak into a frontend that did not declare it"
        );
        let with_own_residue = src.replace("int i = 0;", "forbidden_thing(); int i = 0;");
        assert!(matches!(
            lift_elementwise(&MINE, &with_own_residue, "toy", F32),
            Err(LiftError::Inexpressible(_))
        ));
    }

    /// A frontend's own math-call tables are the ones the walk consults: its names lift, and
    /// CUDA's default spellings do not leak in. `SLANG` (default tables) is the control.
    #[test]
    fn a_frontends_math_call_tables_are_read_not_cudas() {
        fn mine_unary(name: &str) -> Option<UnaryOp> {
            (name == "root").then_some(UnaryOp::Sqrt)
        }
        fn mine_binary(name: &str) -> Option<BinaryOp> {
            (name == "peak").then_some(BinaryOp::FmaxIeee)
        }
        let mine = SLANG.with_intrinsics(mine_unary, mine_binary);
        let wrap = |body: &str| {
            format!(
                "StructuredBuffer<float> input0;\nStructuredBuffer<float> input1;\n\
                 RWStructuredBuffer<float> output;\n[numthreads(256, 1, 1)]\n\
                 void k(uint3 tid : SV_DispatchThreadID) {{ uint i = tid.x; output[i] = {body}; }}"
            )
        };
        let root = wrap("root(input0[i])");
        let peak = wrap("peak(input0[i], input1[i])");
        let cuda = wrap("sqrtf(input0[i])");
        assert_eq!(
            lift_elementwise(&mine, &root, "k", F32).unwrap().op.body,
            ScalarExpr::Unary(UnaryOp::Sqrt, Box::new(ScalarExpr::Input(0)))
        );
        assert_eq!(
            lift_elementwise(&mine, &peak, "k", F32).unwrap().op.body,
            ScalarExpr::Binary(
                BinaryOp::FmaxIeee,
                Box::new(ScalarExpr::Input(0)),
                Box::new(ScalarExpr::Input(1))
            )
        );
        // The override replaces CUDA's table: `sqrtf` is no longer recognized here...
        assert!(matches!(
            lift_elementwise(&mine, &cuda, "k", F32),
            Err(LiftError::Unrecognized(_))
        ));
        // ...while the default frontend still recognizes it and refuses `root`.
        assert!(lift_elementwise(&SLANG, &cuda, "k", F32).is_ok());
        assert!(matches!(
            lift_elementwise(&SLANG, &root, "k", F32),
            Err(LiftError::Unrecognized(_))
        ));
    }

    const SLANG_MUL: &str = "StructuredBuffer<float> input0;\n\
        StructuredBuffer<float> input1;\n\
        RWStructuredBuffer<float> output;\n\
        [numthreads(256, 1, 1)]\n\
        void mul(uint3 tid : SV_DispatchThreadID) {\n\
            uint i = tid.x;\n\
            output[i] = input0[i] * input1[i];\n\
        }";

    fn reduce_op(l: &Lifted) -> Option<ReduceOp> {
        if let unpopped::ir::Access::Reduction { op, .. } = &l.op.access {
            Some(*op)
        } else {
            None
        }
    }

    fn scan_info(l: &Lifted) -> Option<(ReduceOp, &ScalarExpr, bool, bool)> {
        if let unpopped::ir::Access::Scan {
            op,
            pre,
            reverse,
            exclusive,
            ..
        } = &l.op.access
        {
            Some((*op, pre, *reverse, *exclusive))
        } else {
            None
        }
    }

    #[test]
    fn grammars_load_and_parse() {
        assert!(parse_slang("float4 f(float x) { return x; }").is_some());
    }

    #[test]
    fn slang_lifts_multiply() {
        let lifted = lift_elementwise(&SLANG, SLANG_MUL, "slang_mul", F32).unwrap();
        assert_eq!(lifted.n_inputs, 2);
        assert_eq!(
            lifted.op.body,
            ScalarExpr::Mul(
                Box::new(ScalarExpr::Input(0)),
                Box::new(ScalarExpr::Input(1)),
            )
        );
    }

    /// Slang's `groupshared` is the same inexpressible-residue class as CUDA's
    /// `__shared__` (`baracuda-cuda-parse` tests that side), and must be reported as such
    /// — the two source languages spell it differently but the neutral answer
    /// is identical, which is what makes the refusal category portable.
    #[test]
    fn slang_refuses_groupshared() {
        let src = "groupshared float s[256];\n\
            [numthreads(256,1,1)]\n\
            void k(uint3 tid : SV_DispatchThreadID) { output[tid.x] = s[0]; }";
        assert!(
            matches!(
                lift_elementwise(&SLANG, src, "x", F32),
                Err(LiftError::Inexpressible(ref w)) if w == "groupshared"
            ),
            "got {:?}",
            lift_elementwise(&SLANG, src, "x", F32)
        );
    }

    #[test]
    fn slang_lifts_sum_reduction() {
        let src = "StructuredBuffer<float> input0;\n\
            RWStructuredBuffer<float> output;\n\
            [numthreads(256,1,1)]\n\
            void rsum(uint3 tid : SV_DispatchThreadID){ float acc = 0.0f; for (uint i=0;i<256;i++) acc += input0[i]; output[0] = acc; }";
        let lifted = lift_reduction(&SLANG, src, "rsum", F32).unwrap();
        assert_eq!(lifted.op.body, ScalarExpr::Input(0));
        assert_eq!(reduce_op(&lifted), Some(ReduceOp::Sum));
    }

    #[test]
    fn slang_lifts_cumsum() {
        let src = "StructuredBuffer<float> input0;\n\
            RWStructuredBuffer<float> output;\n\
            [numthreads(256,1,1)]\n\
            void csum(uint3 tid : SV_DispatchThreadID){ float acc = 0.0f; for (uint i=0;i<256;i++){ acc += input0[i]; output[i] = acc; } }";
        let lifted = lift_scan(&SLANG, src, "csum", F32).unwrap();
        assert_eq!(scan_info(&lifted).unwrap().0, ReduceOp::Sum);
    }

    const SLANG_COPY: &str = "StructuredBuffer<float> input0;\n\
        RWStructuredBuffer<float> output;\n\
        [numthreads(256, 1, 1)]\n\
        void k(uint3 tid : SV_DispatchThreadID) { uint i = tid.x; output[i] = input0[i]; }";
    const SLANG_SUM: &str = "StructuredBuffer<float> input0;\n\
        RWStructuredBuffer<float> output;\n\
        [numthreads(256,1,1)]\n\
        void rsum(uint3 tid : SV_DispatchThreadID){ float acc = 0.0f; for (uint i=0;i<256;i++) acc += input0[i]; output[0] = acc; }";
    const SLANG_CSUM: &str = "StructuredBuffer<float> input0;\n\
        RWStructuredBuffer<float> output;\n\
        [numthreads(256,1,1)]\n\
        void csum(uint3 tid : SV_DispatchThreadID){ float acc = 0.0f; for (uint i=0;i<256;i++){ acc += input0[i]; output[i] = acc; } }";

    // The walker-behaviour tests below were CUDA-source tests until the CUDA front
    // end moved to `baracuda-cuda-parse`. The walkers are shared (both grammars give
    // the same C-family node shapes), so they are re-expressed on Slang here and keep
    // their coverage in the neutral core.

    #[test]
    fn elementwise_and_reduction_lifters_dont_cross() {
        // The elementwise lifter refuses a reduction (scalar store), and vice versa.
        assert!(lift_elementwise(&SLANG, SLANG_SUM, "x", F32).is_err());
        assert!(lift_reduction(&SLANG, SLANG_COPY, "x", F32).is_err());
        // The unified entry point handles either class.
        assert!(lift(&SLANG, SLANG_SUM, "x", F32).is_ok());
        assert!(lift(&SLANG, SLANG_COPY, "x", F32).is_ok());
    }

    #[test]
    fn scan_reduction_elementwise_are_disjoint() {
        // out[i]=acc (running) -> scan; out[0]=acc -> reduction; out[i]=expr -> elementwise.
        assert!(lift_scan(&SLANG, SLANG_CSUM, "x", F32).is_ok());
        assert!(lift_reduction(&SLANG, SLANG_CSUM, "x", F32).is_err());
        assert!(lift_elementwise(&SLANG, SLANG_CSUM, "x", F32).is_err());
        assert!(matches!(
            lift(&SLANG, SLANG_CSUM, "x", F32).unwrap().op.access,
            unpopped::ir::Access::Scan { .. }
        ));
    }

    #[test]
    fn a_single_assignment_local_is_resolved_before_the_store() {
        // The shape a real Fuel kernel uses (cast_f32_to_f16.slang): declare,
        // assign once, read once at the store. Before local-variable
        // resolution this refused as `Unrecognized("identifier 'x'")`.
        let src = "StructuredBuffer<float> input0;\n\
            RWStructuredBuffer<float> output;\n\
            [numthreads(256,1,1)]\n\
            void cast(uint3 tid : SV_DispatchThreadID){\n\
                uint i = tid.x;\n\
                float x = input0[i];\n\
                output[i] = x + 1.0f;\n\
            }";
        let lifted = lift_elementwise(&SLANG, src, "cast", F32)
            .expect("a single-assignment local must resolve, not refuse as an unknown identifier");
        assert_eq!(
            lifted.op.body,
            ScalarExpr::Add(
                Box::new(ScalarExpr::Input(0)),
                Box::new(ScalarExpr::Const(1.0)),
            )
        );
    }

    #[test]
    fn a_reassigned_local_is_not_resolved() {
        // `x` is assigned twice (declaration, then a plain `=` reassignment) with no
        // branch involved at all — the simplest case a single-assignment resolver
        // must still decline, because picking either value would be a guess.
        // Distinct from `scan_reduction_elementwise_are_disjoint`, which covers the
        // COMPOUND-assignment (`+=`) shape of the same hazard.
        let src = "StructuredBuffer<float> input0;\n\
            RWStructuredBuffer<float> output;\n\
            [numthreads(256,1,1)]\n\
            void two(uint3 tid : SV_DispatchThreadID){\n\
                uint i = tid.x;\n\
                float x = input0[i];\n\
                x = x + 1.0f;\n\
                output[i] = x;\n\
            }";
        assert!(
            lift_elementwise(&SLANG, src, "two", F32).is_err(),
            "a name assigned twice must not be silently resolved to either value"
        );
    }

    #[test]
    fn a_ternary_lifts_to_select() {
        let src = "StructuredBuffer<float> input0;\n\
            RWStructuredBuffer<float> output;\n\
            [numthreads(256,1,1)]\n\
            void relu(uint3 tid : SV_DispatchThreadID){\n\
                uint i = tid.x;\n\
                output[i] = input0[i] > 0.0f ? input0[i] : 0.0f;\n\
            }";
        let lifted = lift_elementwise(&SLANG, src, "relu", F32)
            .expect("a ternary must lift to Select, not refuse as an unknown node");
        assert_eq!(
            lifted.op.body,
            ScalarExpr::Select(
                Box::new(ScalarExpr::Binary(
                    unpopped::ir::BinaryOp::CmpGt,
                    Box::new(ScalarExpr::Input(0)),
                    Box::new(ScalarExpr::Const(0.0)),
                )),
                Box::new(ScalarExpr::Input(0)),
                Box::new(ScalarExpr::Const(0.0)),
            )
        );
    }
}
