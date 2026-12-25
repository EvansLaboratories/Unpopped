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

mod bindings;
mod dispatch_index;
mod entry_model;
mod finish;
mod hints;
pub use hints::{RECOGNIZERS, Recognizer, read_hints};
mod kernel_body;
mod multi;
use finish::{finished, reject_markers};
use multi::{U8_SPELLINGS, compute_spellings, multi_stores, predicate_of, strip_store_cast};
mod reduce_store;
mod scan_store;
mod walk;
use bindings::{
    check_index_binding, find_out_store, first_input_index, local_bindings, subscript_index,
};
use dispatch_index::check_dispatch_index;
pub use entry_model::{
    EntryModel, EntryModelError, EntryModelFn, Resource, ResourceKind, Semantic,
};
pub use kernel_body::{
    FieldLayout, KernelLiftError, LiftContext, ParamValue, StructLayout, SurfaceSpec, TextureSpec,
    lift_kernel, lift_kernel_in, lift_kernel_launched,
};
use reduce_store::{find_accumulation, lift_reduce_store};
use scan_store::{
    ascends_from, consecutive_loop, enclosing_for, lift_scan_store, squeezed, unit_step,
};
use walk::Walk;

use tree_sitter::{Node, Tree};
use unpopped::ir::{BinaryOp, Expr, OpDef, ReduceOp, ScalarExpr, UnaryOp};
use unpopped::lift::{LiftError, LiftProvenance, Lifted};
use unpopped::resource_map::ResourceMap;
use unpopped_vocab::{ElementKind, TargetId};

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
    /// defaults it to naming nothing, so a frontend that lifts math calls supplies its own
    /// spellings through [`Frontend::with_intrinsics`] (CUDA's `expf`, `sqrtf`, ...; OpenCL C overloads `exp`/`sqrt`). Map a fast-math variant (`__expf`) to `None`, not to
    /// the accurate op: lifting it would strip a numerics-changing choice silently.
    pub unary_fn: fn(&str) -> Option<UnaryOp>,
    /// The two-argument counterpart of [`Frontend::unary_fn`]; same default (none) and override.
    pub binary_fn: fn(&str) -> Option<BinaryOp>,
    /// How this language's entry point differs from "a function whose parameters are the buffers" (Slang: file-scope resources and
    /// semantic parameters), or `None` (the default, and CUDA's). [`Frontend::with_entry_model`] sets it.
    pub entry_model: Option<EntryModelFn>,
    /// The target this frontend's sources are tuned for, or `None` (the default). With one, every lift reads the tuning the
    /// source states (`#pragma unroll N`, a vector width: [`read_hints`]) into [`Lifted::hints`], each tagged as observed for
    /// this target. Advisory only: the op, and what any emitter prints for it, is the same with or without one.
    /// [`Frontend::with_hint_target`] sets it.
    pub hint_target: Option<TargetId>,
}

/// [`Frontend::new`]'s default one-argument math table: no call is a known math op.
const fn no_unary(_: &str) -> Option<UnaryOp> {
    None
}

/// [`Frontend::new`]'s default two-argument math table: no call is a known math op.
const fn no_binary(_: &str) -> Option<BinaryOp> {
    None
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
            unary_fn: no_unary,
            binary_fn: no_binary,
            entry_model: None,
            hint_target: None,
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

    /// This frontend with the target its sources are tuned for, so a lift reports the tuning it reads ([`Frontend::hint_target`]).
    #[must_use]
    pub const fn with_hint_target(self, target: TargetId) -> Self {
        Self {
            hint_target: Some(target),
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
    lift_store(&tree, src, name, dtypes, &names).map(|l| finished(l, resources, (fe, src)))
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
    let locals = local_bindings(tree.root_node(), src);
    check_index_binding(&locals, &idx_var, src)?;
    let first_out = format!("{}0", fe.out_name);
    check_dispatch_index(tree.root_node(), src, fe.kernel_marker, &first_out, &locals)?;
    let mut w = Walk {
        src,
        idx_var,
        names: &names,
        max_input: None,
        locals,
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
    Ok(finish::hinted(
        Lifted::inferred(
            OpDef::elementwise_multi_hetero(name, n_inputs, dtypes, bodies),
            n_inputs,
        ),
        fe,
        src,
    ))
}

/// The names a lift resolves buffers and `Params` through: the frontend's naming
/// convention, or a caller's declared [`ResourceMap`].
struct Names<'a> {
    out: &'a str,
    in_prefix: &'a str,
    marker: &'a str,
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
                marker: fe.kernel_marker,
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
            marker: fe.kernel_marker,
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
    lift_reduce_store(&tree, src, name, dtypes, &names).map(|l| finished(l, resources, (fe, src)))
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
    lift_scan_store(&tree, src, name, dtypes, &names).map(|l| finished(l, resources, (fe, src)))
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
    let locals = local_bindings(tree.root_node(), src);
    check_index_binding(&locals, &idx_var, src)?;
    check_dispatch_index(tree.root_node(), src, names.marker, out_name, &locals)?;
    let mut w = Walk {
        src,
        idx_var,
        names,
        max_input: None,
        locals,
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

#[cfg(test)]
mod tests;
