// SPDX-License-Identifier: MIT OR Apache-2.0
//! The C-family **kernel-body frontend** (ROADMAP U19, `docs/options-u19-cfamily-body-frontend.md`), slice 1: the statement
//! spine. [`lift_kernel`] walks the CST of one function and builds a [`KernelFn`], or declines the **whole kernel** with a
//! typed [`KernelLiftError`]; it never returns a partial kernel and never guesses.
//!
//! Two declines, by who owns the gap: [`KernelLiftError::NotYetLifted`] (the IR can say it, the walker does not yet, so
//! it is a later slice) and [`KernelLiftError::OutsideIr`] (the IR's own type rules refuse it, so it is an IR backlog row).
//! The result is always run through [`unpopped::kernel::check_kernel`], so a walker bug surfaces as
//! [`KernelLiftError::Invalid`] rather than as a wrong kernel.
//!
//! **Slice 1 covers:** scalar and `T*` / `const T*` parameters; `T x = e;`; assignment and compound assignment to locals and
//! to buffer elements; `i++`/`i--` as statements; `if`/`else`; `while`; counted `for` loops; `break`, `continue`, bare
//! `return`; arithmetic, comparisons, `&&`, `||`, `!`, `?:`, casts and `a[i]` reads (hoisted into `Load` statements).
//! **Not yet:** calls and intrinsics, thread builtins, `__shared__`, atomics, structs, vector types, templates, pointer
//! arithmetic, multi-dimensional indexing. Each is a typed decline naming the construct.
//!
//! Types follow C's usual arithmetic conversions, made explicit with `Cast`s: integer types narrower than `int` promote to
//! `int`, a mixed pair converts to the wider (the unsigned one at equal width), an integer meeting a float converts to the
//! float. A comparison, `&&`, `||` and `!` have C's `int` value, 0 or 1. The kernel's **compute type** is
//! the first floating-point parameter type, else the first buffer's element type, else `I32`; a floating-point literal must
//! have that type.

use crate::Frontend;
use std::collections::{HashMap, HashSet};
use tree_sitter::Node;
use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr, UnaryOp};
use unpopped::kernel::{
    AtomicOp, BarrierKind, Block, BufferRole, KernelError, KernelFn, LocalDecl, MemoryOrder, Param,
    Place, Stmt, Unroll, check_kernel,
};
use unpopped::types::{Ty, infer_ty_in, int_range};
use unpopped_vocab::ElementKind as E;

/// Why [`lift_kernel`] declined a kernel. Every variant declines the whole kernel.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum KernelLiftError {
    /// The frontend's kernel marker is absent, or the source did not parse.
    NotAKernel,
    /// No function of that name is defined in the source.
    NoSuchFunction(String),
    /// The CST holds an error node: the source is not valid in the frontend's grammar.
    SyntaxError {
        /// The 1-based source line.
        line: usize,
    },
    /// The IR can express this; the walker does not lift it yet (a later U19 slice).
    NotYetLifted {
        /// The construct, e.g. `"a call"`.
        construct: String,
        /// The 1-based source line.
        line: usize,
    },
    /// The IR's own rules refuse this (an IR backlog row, not a walker slice).
    OutsideIr {
        /// What was refused, with the IR's reason.
        construct: String,
        /// The 1-based source line.
        line: usize,
    },
    /// The lifted kernel failed [`check_kernel`]: a walker bug or a source error the walker did not see.
    Invalid(KernelError),
}

impl std::fmt::Display for KernelLiftError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotAKernel => f.write_str("not a kernel in this frontend"),
            Self::NoSuchFunction(n) => write!(f, "no function `{n}`"),
            Self::SyntaxError { line } => write!(f, "syntax error at line {line}"),
            Self::NotYetLifted { construct, line } => {
                write!(f, "line {line}: {construct} is not lifted yet")
            }
            Self::OutsideIr { construct, line } => {
                write!(f, "line {line}: {construct} is outside the IR")
            }
            Self::Invalid(e) => write!(f, "the lifted kernel is invalid: {e:?}"),
        }
    }
}

impl std::error::Error for KernelLiftError {}

mod aliases;
mod asm;
mod asm_mma;
mod bools;
mod context;
mod decltype;
mod half_atomic;
mod half_atomic_cas;
pub use context::{FieldLayout, LiftContext, ParamValue, StructLayout, SurfaceSpec, TextureSpec};
mod auto_return;
mod calls;
mod calls_half;
mod calls_math;
mod class_templates;
mod complex;
mod cpasync;
mod cuda_pipeline;
mod declarations;
mod deduce;
mod deduce_instance;
mod deduce_vector;
mod effects;
mod entry;
mod explicit_call;
mod expressions;
mod fp8;
mod global_arrays;
mod globals;
mod groups;
mod increments;
mod inline;
mod lambdas;
mod layout_structs;
mod layouts;
mod loop_writes;
mod loops;
mod loops_support;
mod memcpy;
mod methods;
mod namespaces;
mod parameters;
mod places;
mod pointer;
mod pointer_ops;
mod pointer_values;
mod ref_call;
mod references;
mod returns;
mod roles;
mod scalars;
mod shared_structs;
mod statements;
mod struct_arrays;
mod struct_copy;
mod struct_ops;
mod struct_params;
mod structs;
mod surface;
mod switch;
mod template_alias;
mod template_value;
mod templates;
mod texture;
mod tree;
mod type_traits;
mod union_pun;
mod unrolled;
mod vecmem;
mod vector_operators;
mod vector_values;
mod vectors;
mod wmma;
mod word_address;
use scalars::{
    Lit, c_type, collect_assigned, declares_array, declares_pointer, has_const, int_rank,
    is_unsigned, lane_of, parse_literal, promote, vector_type,
};
use tree::{
    VOLATILE, all_functions, collect_consts, find_function, find_volatile, first_error,
    pick_compute,
};

type R<T> = Result<T, KernelLiftError>;

/// Lift the function `name` of `src` into a [`KernelFn`] (ROADMAP U19 slice 1).
///
/// # Errors
/// [`KernelLiftError`]: the kernel is declined whole, naming the first construct that stopped it.
pub fn lift_kernel(fe: &Frontend, src: &str, name: &str) -> Result<KernelFn, KernelLiftError> {
    lift_in(fe, src, name, &LiftContext::without_launch())
}

/// [`lift_kernel`] under a full [`LiftContext`]: the launch shape, the dynamic shared-memory size and the macro definitions the
/// source's `#if` and `#ifdef` read (ROADMAP U19 slice 5).
///
/// # Errors
/// As [`lift_kernel`].
pub fn lift_kernel_in(
    fe: &Frontend,
    src: &str,
    name: &str,
    ctx: &LiftContext,
) -> Result<KernelFn, KernelLiftError> {
    lift_in(fe, src, name, ctx)
}

/// [`lift_kernel`] for a kernel that runs under `launch` (ROADMAP U19 slice 2). The launch shape is the **caller's**: a CUDA
/// source does not carry its block and grid (the call site does), and `__launch_bounds__` gives only a limit. With it the walker
/// lifts the thread builtins (`threadIdx.x`, `blockIdx`, `blockDim`, `gridDim`), `__syncthreads()` and static
/// `__shared__ T name[N];` arrays, none of which has a meaning without one.
///
/// # Errors
/// As [`lift_kernel`].
pub fn lift_kernel_launched(
    fe: &Frontend,
    src: &str,
    name: &str,
    launch: LaunchShape,
) -> Result<KernelFn, KernelLiftError> {
    lift_in(fe, src, name, &LiftContext::new(launch))
}

fn lift_in(
    fe: &Frontend,
    src: &str,
    name: &str,
    ctx: &LiftContext,
) -> Result<KernelFn, KernelLiftError> {
    ctx.validate_layouts()
        .map_err(|construct| KernelLiftError::NotYetLifted { construct, line: 0 })?;
    let pre = context::preprocess(src, &ctx.defines, &ctx.includes)
        .map_err(|construct| KernelLiftError::NotYetLifted { construct, line: 0 })?;
    lift_preprocessed(fe, name, ctx, &pre).map_err(|e| context::report(e, &pre))
}

/// The kernel's source after the marker check and every rewrite pass (template instantiation, explicit-argument calls and types,
/// switch expansion).
fn expand_kernel_source(
    fe: &Frontend,
    name: &str,
    ctx: &LiftContext,
    src: &str,
) -> Result<(String, class_templates::ClassUses), KernelLiftError> {
    // Not `prepared`: that applies the frontend's RESIDUE list (`__shared__`, `atomicAdd`, `__syncthreads`, `asm`, ...), the legacy
    // elementwise lifters' "not expressible" gate, which maps a hit to `NotAKernel`. The kernel-body walker lifts those and declines
    // each construct it cannot by name, so only the marker is checked. Found by running the census over Baracuda's real CUDA
    // frontend (2026-11-22): every kernel containing one of those words was refused as `NotAKernel`.
    if !src.contains(fe.kernel_marker) {
        return Err(KernelLiftError::NotAKernel);
    }
    let first_tree = (fe.parse)(src).ok_or(KernelLiftError::SyntaxError { line: 0 })?;
    let first = find_function(first_tree.root_node(), src, name)
        .ok_or_else(|| KernelLiftError::NoSuchFunction(name.to_string()))?;
    // a template kernel is instantiated from the caller's arguments and re-parsed (census slice 1)
    let instantiated = templates::instantiate(src, first, name, ctx)?;
    let src = instantiated.as_deref().unwrap_or(src);
    // template helpers called with explicit arguments become plain functions (census slice 2)
    // (an instance is added just before the kernel, which `anchor` follows)
    let tree = (fe.parse)(src).ok_or(KernelLiftError::SyntaxError { line: 0 })?;
    let mut anchor =
        find_function(tree.root_node(), src, name).map_or(src.len(), |f| f.start_byte());
    let expanded = templates::expand_calls(fe.parse, src.to_string(), &mut anchor)?;
    // class templates used with explicit arguments become plain structs (U38b-1)
    let (expanded, classes) = class_templates::expand_types(fe.parse, expanded, &mut anchor)?;
    let expanded = switch::expand_switches(fe.parse, expanded)?;
    Ok((expanded, classes))
}

/// Reads an entry point's model through the frontend (Slang): its `numthreads` wins over the context's block, and the caller still
/// supplies the grid.
fn apply_entry_model(
    w: &mut Walker<'_, '_>,
    read: crate::EntryModelFn,
    tree: &tree_sitter::Tree,
    src: &str,
    name: &str,
) -> Result<(), KernelLiftError> {
    let model = read(tree, src, name).map_err(|e| KernelLiftError::NotYetLifted {
        construct: format!("the entry point `{name}`: {}", e.reason),
        line: 0,
    })?;
    if let Some(block) = model.block {
        let Some(mut launch) = w.launch else {
            return Err(KernelLiftError::NotYetLifted {
                construct: format!(
                    "the entry point `{name}` declares its block but the caller gave no launch (its grid)"
                ),
                line: 0,
            });
        };
        launch.block = block;
        w.launch = Some(launch);
    }
    w.entry = Some(model);
    Ok(())
}

/// What the file declares, indexed for the walk: functions, overload sets, structs and methods.
fn index_declarations<'s, 't>(w: &mut Walker<'s, 't>, root: Node<'t>, src: &'s str) {
    w.root = Some(root);
    w.functions = all_functions(root, src);
    w.overloads = tree::overload_sets(root, src);
    w.structs = structs::collect_structs(root, src);
    w.methods = methods::collect_methods(root, src);
    w.overloads.extend(methods::method_overloads(root, src));
    // a `static` member is a plain function under its qualified name: `S::load(p)` inlines like a free function
    for (key, f) in methods::static_members(&w.methods, src) {
        w.functions.entry(key).or_insert(f);
    }
}

/// Declines a kernel that reaches a name two namespaces declare. Run on the source as written: the rewrite passes move and
/// rename template instances, which would hide which namespace they came from.
fn refuse_namespace_clash(fe: &Frontend, name: &str, src: &str) -> Result<(), KernelLiftError> {
    let Some(tree) = (fe.parse)(src) else {
        return Ok(()); // the walk reports the syntax error
    };
    let root = tree.root_node();
    let clash =
        find_function(root, src, name).and_then(|func| namespaces::ambiguity(root, func, src));
    match clash {
        Some((name, line)) => Err(KernelLiftError::NotYetLifted {
            construct: format!("`{name}`, which is declared in more than one namespace"),
            line,
        }),
        None => Ok(()),
    }
}

/// The walker's tables from the caller's context, the file's declarations and the preprocessor's record, and the frontend's math
/// tables.
fn seed_walker<'s, 't>(
    w: &mut Walker<'s, 't>,
    (fe, ctx, pre): (&Frontend, &LiftContext, &context::Preprocessed),
    root: Node<'t>,
    src: &'s str,
) {
    w.dyn_shared = ctx.dynamic_shared_bytes;
    w.source_constants_only = ctx.const_args.is_empty()
        && ctx.type_args.is_empty()
        && ctx.defines.is_empty()
        && ctx.struct_layouts.is_empty();
    w.struct_layouts = ctx.struct_layouts.iter().cloned().collect();
    w.null_buffers = ctx.null_buffers.iter().cloned().collect();
    w.param_values = ctx.param_values.iter().cloned().collect();
    w.buffer_alignments = ctx.buffer_alignments.iter().cloned().collect();
    w.textures = ctx.textures.iter().cloned().collect();
    w.surfaces = ctx.surfaces.iter().cloned().collect();
    w.consts = collect_consts(root, src);
    w.type_aliases = aliases::collect_aliases(root, src);
    w.seed_complex_aliases();
    w.traits = aliases::collect_traits(root, src);
    aliases::collect_enums(root, src, &mut w.traits);
    w.unexpanded = pre.unexpanded.clone();
    w.macros = pre.macros.clone();
    w.unary_fn = fe.unary_fn;
    w.binary_fn = fe.binary_fn;
}

fn lift_preprocessed(
    fe: &Frontend,
    name: &str,
    ctx: &LiftContext,
    pre: &context::Preprocessed,
) -> Result<KernelFn, KernelLiftError> {
    let text = context::blank_pointer_shared(&pre.text);
    let src = text.as_str();
    refuse_namespace_clash(fe, name, src)?;
    let (expanded, classes) = expand_kernel_source(fe, name, ctx, src)?;
    let src = expanded.as_str();
    let tree = (fe.parse)(src).ok_or(KernelLiftError::SyntaxError { line: 0 })?;
    let root = tree.root_node();
    let func = find_function(root, src, name)
        .ok_or_else(|| KernelLiftError::NoSuchFunction(name.to_string()))?;
    // only an error INSIDE the kernel stops it: a grammar error in another function of the file is not this kernel's
    if let Some(bad) = first_error(func) {
        return Err(KernelLiftError::SyntaxError {
            line: bad.start_position().row + 1,
        });
    }
    // in the kernel itself, or in a file-scope type or variable it could name; a helper is checked where it is inlined
    let qualified = find_volatile(func, src, |_| false)
        .or_else(|| find_volatile(root, src, |n| n.kind() == "function_definition"));
    if let Some(q) = qualified {
        return Err(KernelLiftError::NotYetLifted {
            construct: VOLATILE.to_string(),
            line: q.start_position().row + 1,
        });
    }
    let mut w = Walker::new(src);
    index_declarations(&mut w, root, src);
    w.class_uses = classes;
    w.launch = ctx.launch;
    // an entry point read through the frontend's model (Slang): its `numthreads` wins over the context's block, and the caller
    // still supplies the grid
    if let Some(read) = fe.entry_model {
        apply_entry_model(&mut w, read, &tree, src, name)?;
    }
    seed_walker(&mut w, (fe, ctx, pre), root, src);
    let k = w.function(func, name)?;
    roles::refuse_layout_writes(&k, &w.layout_read, &w.layout_stores)
        .map_err(|construct| KernelLiftError::NotYetLifted { construct, line: 0 })?;
    check_kernel(&k).map_err(KernelLiftError::Invalid)?;
    Ok(k)
}

fn text<'a>(n: Node<'_>, src: &'a str) -> &'a str {
    &src[n.byte_range()]
}

/// A name in scope.
#[derive(Clone)]
enum Sym {
    /// A struct instance (slice 4d): its fields scalarized, each a scalar local, a private array or a nested instance.
    Struct(std::rc::Rc<structs::StructInst>),
    /// A pointer local or parameter (slice 4c-4): a base, a pointee type and a byte offset, resolved in the walker.
    Pointer(pointer::PtrVal),
    /// An array of pointers (`T* a[N]`, ROADMAP U104): its array local and the pointee type.
    PtrArray(u32, E),
    /// A pointer's address held in a 64-bit integer (ROADMAP U115): only `word_address.rs` reads it.
    Address(pointer::PtrVal),
    /// A buffer parameter: its index in `KernelFn::params`, element type and whether the source made it `const`.
    Buffer(u32, E),
    /// A local of a CUDA vector type (`float4`, `int2`, ...), **scalarized**: one scalar local per lane (the first `lanes` of
    /// the array), the lane type and the lane count. Not an IR packed value: the oracle cannot run a packed local
    /// (`tests/kernel_packed.rs`, the pinned gap), and a scalarized vector is exact.
    Vector([u32; 4], E, u8),
    /// A vector local whose address is taken (`&tmp`): backed by a `Private` allocation of `lanes` elements so a pointer can
    /// reinterpret it (`(half2*)&tmp`); the allocation's index, lane type and lane count.
    VecAlloc(u32, E, u8),
    /// A local array of structs (`struct_arrays.rs`): one allocation per field.
    StructArray(std::rc::Rc<struct_arrays::StructArray>),
    /// An array field of one element of an array of structs: the field's allocation, its element type and the element's first
    /// index in it.
    Row(u32, E, Box<ScalarExpr>),
    /// A static `__shared__` array: its index in `KernelFn::allocs` and element type.
    Alloc(u32, E),
    /// An array field of a by-value struct **parameter** (`DimsI32 shape` with `int32_t v[8]`): one scalar local per element, in
    /// order (census slice 5). A read at a runtime index is a `Select` ladder over the locals (see `structs::param_array_read`);
    /// an element is never assigned.
    ParamArray(Vec<u32>, E),
    /// A `const T&` parameter bound to a memory element: its place (indices pinned at the call) and type. Every read of the
    /// name is a load, so a store through another name in the callee is seen, as C++ does.
    Element(std::rc::Rc<unpopped::kernel::Place>, E),
    /// A `const T&` vector parameter bound to a vector in memory: one pinned place per lane, the lane type and lane count.
    VecElement(std::rc::Rc<[unpopped::kernel::Place]>, E, u8),
    /// A scalar local (a scalar parameter is one): its id, type and whether the IR forbids assigning it.
    Scalar(u32, E, Fixed),
}

/// Why a scalar cannot be assigned.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Fixed {
    /// An ordinary local.
    No,
    /// A scalar parameter (`ParamAssigned` in the checker).
    Param,
    /// A `For` counter (`CounterAssigned`).
    Counter,
}

struct Walker<'s, 't> {
    /// Every function defined in the source, by name (the kernel included), for inlining (slice 4c-2).
    functions: HashMap<String, Node<'t>>,
    /// Every definition of a name defined more than once (overloads), by name.
    overloads: HashMap<String, Vec<Node<'t>>>,
    /// Every struct defined in the source (slice 4d).
    structs: HashMap<String, Vec<structs::FieldDef>>,
    /// The methods of those structs, by struct then method name (slice 4e).
    methods: HashMap<String, HashMap<String, Node<'t>>>,
    /// The functions being inlined now, outermost first.
    inline_stack: Vec<String>,
    /// Set while a `void` callee that stands last in the kernel's own body is inlined: a bare `return;` leaves the kernel, so it
    /// lowers as `Stmt::Return` and the rest of the callee stays in line (not under an `else`, which a barrier cannot sit in).
    callee_exits_kernel: bool,
    /// Inside an inlined function with a `return` in a loop: (result local, `done` flag local). See `returns.rs`.
    flag_ret: Option<(Option<returns::Slot>, u32)>,
    /// The tree being walked (a lambda declared in the kernel is found again in it by byte range, as a `Node<'t>`).
    root: Option<Node<'t>>,
    /// The scalar locals visible where each lambda was declared, by name: a call that sees one of them shadowed declines.
    lambda_env: HashMap<String, Vec<(String, Option<u32>)>>,
    /// The deduced return type of each value-returning lambda without `-> T`, by the lambda's byte range.
    lambda_returns: HashMap<(usize, usize), unpopped_vocab::ElementKind>,
    /// Loops open inside the current inlined function body (a flagged `return` breaks out of them).
    loop_depth: u32,
    src: &'s str,
    params: Vec<Param>,
    locals: Vec<LocalDecl>,
    scopes: Vec<HashMap<String, Sym>>,
    compute: E,
    /// Names assigned anywhere in the function: a local not among them is immutable, so a `For` bound may read it.
    assigned: HashSet<String>,
    /// `Load`s the current expression needs, in evaluation order; the statement emits them first.
    hoisted: Vec<Stmt>,
    /// The caller's launch shape, if any (slice 2).
    launch: Option<LaunchShape>,
    /// Bytes of dynamic shared memory the caller gave (`extern __shared__ T a[];`).
    dyn_shared: u32,
    /// The context supplies no template argument, macro or struct layout, so every constant comes from the source.
    source_constants_only: bool,
    /// The `<...>` a call just wrote, for the template it names to bind (`explicit_call.rs`).
    explicit_args: Vec<String>,
    /// Non-type template parameters of the call being inlined, bound as constants of its body.
    pending_consts: Vec<(String, i64, E)>,
    /// Buffer parameters the caller declared null.
    null_buffers: HashSet<String>,
    /// Values the caller binds to scalar parameters, by name; a name leaves the map when its parameter binds.
    param_values: HashMap<String, ParamValue>,
    /// The alignment in bytes the caller states for a buffer parameter (ROADMAP U115).
    buffer_alignments: HashMap<String, u32>,
    /// What the caller states about each texture object parameter, by name (ROADMAP U21).
    textures: HashMap<String, TextureSpec>,
    /// The texture parameters bound so far, by buffer index.
    texture_buffers: HashMap<u32, TextureSpec>,
    /// What the caller states about each surface object parameter, by name (ROADMAP U21).
    surfaces: HashMap<String, SurfaceSpec>,
    /// The surface parameters bound so far, by buffer index.
    surface_buffers: HashMap<u32, SurfaceSpec>,
    /// Macros the preprocessor could not expand, with why: a use declines naming the macro (`Walker::unexpanded_or`).
    unexpanded: context::Unexpanded,
    /// What each class-template instance struct was made from (`deduce_instance.rs`).
    class_uses: class_templates::ClassUses,
    /// Object-like integer macros with one value (`#define QR4_0 2`), read where a name is used in code.
    macros: HashMap<String, i64>,
    /// The struct layouts the caller stated, by struct name (U38d).
    struct_layouts: HashMap<String, context::StructLayout>,
    /// The buffers read through a struct layout: none of them may be written.
    layout_read: std::collections::BTreeSet<u32>,
    /// The stores the layout route itself emitted, per buffer: a buffer read through a layout may be written only by these.
    layout_stores: std::collections::BTreeMap<u32, usize>,
    /// Names of block groups in scope (`cg::thread_block b = cg::this_thread_block();`): handles with no IR of their own.
    groups: HashSet<String>,
    /// Names of thread-scope `cuda::pipeline` objects in scope (`cuda::pipeline<cuda::thread_scope_thread> p = cuda::make_pipeline();`): handles with no IR of their own.
    pipelines: HashSet<String>,
    /// Warp tiles in scope (`cg::thread_block_tile<32> w = cg::tiled_partition<32>(block);`) with their width.
    tiles: HashMap<String, u32>,
    /// Matrix fragments in scope (`wmma::fragment<...> a;`), by name (`wmma.rs`).
    frags: HashMap<String, wmma::Frag>,
    /// The row-major extents of each multi-dimensional array allocation (`__shared__ T a[M][K]`), by allocation index; a one-
    /// dimensional array has no entry. The allocation itself is flat.
    alloc_dims: HashMap<u32, Vec<u32>>,
    /// The entry model the frontend read, consumed by `function` (Slang: resources and semantic parameters).
    entry: Option<crate::EntryModel>,
    /// Type aliases in scope (`using X = T;`, `typedef T X;`): file-scope ones from the source, function-local ones as they are met.
    type_aliases: HashMap<String, String>,
    /// What each `using X = T;` replaced, innermost last, so a block gives its aliases back at its end ([`aliases::AliasUndo`]).
    alias_log: Vec<aliases::AliasUndo<'t>>,
    /// The member types of the source's struct templates (`typename Trait<T>::type`).
    traits: aliases::Traits,
    /// File-scope `constexpr`/`const` constants by name: the declared type text and the initialiser.
    consts: HashMap<String, (String, Node<'t>)>,
    /// The file-scope constant arrays bound for this kernel: in scope in every function, under any local name.
    globals: HashMap<String, Sym>,
    /// `const` integer locals whose initialiser is known at lift time (a launch extent or a constant), by local: what a constant
    /// loop may unroll over. Keyed by the local's id, so a shadowing name cannot pick up another's value.
    known: HashMap<u32, i128>,
    /// Byte-offset locals known to be multiples of a power of two (`Walker::divisor`).
    aligned: HashMap<u32, i64>,
    allocs: Vec<AllocDecl>,
    /// What the source declared `bool` (see `bools.rs`).
    bools: bools::Bools,
    /// A `#pragma unroll` read and not yet given to a loop (it applies to the very next statement only).
    pending_unroll: Unroll,
    /// The frontend's math-call tables (`Frontend::unary_fn`, `binary_fn`).
    unary_fn: fn(&str) -> Option<UnaryOp>,
    binary_fn: fn(&str) -> Option<BinaryOp>,
}

impl<'s, 't> Walker<'s, 't> {
    fn new(src: &'s str) -> Self {
        Self {
            functions: HashMap::new(),
            overloads: HashMap::new(),
            structs: HashMap::new(),
            methods: HashMap::new(),
            inline_stack: Vec::new(),
            callee_exits_kernel: false,
            flag_ret: None,
            root: None,
            lambda_env: HashMap::new(),
            lambda_returns: HashMap::new(),
            loop_depth: 0,
            src,
            params: Vec::new(),
            locals: Vec::new(),
            scopes: vec![HashMap::new()],
            compute: E::I32,
            assigned: HashSet::new(),
            groups: HashSet::new(),
            pipelines: HashSet::new(),
            tiles: HashMap::new(),
            frags: HashMap::new(),
            alloc_dims: HashMap::new(),
            hoisted: Vec::new(),
            launch: None,
            dyn_shared: 0,
            source_constants_only: false,
            explicit_args: Vec::new(),
            pending_consts: Vec::new(),
            null_buffers: HashSet::new(),
            param_values: HashMap::new(),
            buffer_alignments: HashMap::new(),
            textures: HashMap::new(),
            texture_buffers: HashMap::new(),
            surfaces: HashMap::new(),
            surface_buffers: HashMap::new(),
            unexpanded: Vec::new(),
            class_uses: HashMap::new(),
            macros: HashMap::new(),
            struct_layouts: HashMap::new(),
            layout_read: std::collections::BTreeSet::new(),
            layout_stores: std::collections::BTreeMap::new(),
            entry: None,
            type_aliases: HashMap::new(),
            alias_log: Vec::new(),
            traits: HashMap::new(),
            consts: HashMap::new(),
            globals: HashMap::new(),
            known: HashMap::new(),
            aligned: HashMap::new(),
            allocs: Vec::new(),
            bools: bools::Bools::default(),
            pending_unroll: Unroll::None,
            unary_fn: |_| None,
            binary_fn: |_| None,
        }
    }

    fn line(n: Node<'_>) -> usize {
        n.start_position().row + 1
    }

    fn not_yet<T>(&self, n: Node<'_>, what: impl Into<String>) -> R<T> {
        Err(KernelLiftError::NotYetLifted {
            construct: what.into(),
            line: Self::line(n),
        })
    }

    fn outside<T>(&self, n: Node<'_>, what: impl Into<String>) -> R<T> {
        Err(KernelLiftError::OutsideIr {
            construct: what.into(),
            line: Self::line(n),
        })
    }

    /// A defect in the walker's own bookkeeping, reported as a decline rather than a panic.
    pub(super) fn invalid(&self, what: &str) -> KernelLiftError {
        KernelLiftError::NotYetLifted {
            construct: what.to_string(),
            line: 0,
        }
    }

    fn new_local(&mut self, ty: E) -> u32 {
        self.locals.push(LocalDecl::scalar(ty));
        let id = u32::try_from(self.locals.len() - 1).unwrap_or(u32::MAX);
        // a speculative lift drops its locals, so an id can come back
        self.aligned.remove(&id);
        id
    }

    fn lookup(&self, name: &str) -> Option<Sym> {
        let local = self.scopes.iter().rev().find_map(|s| s.get(name).cloned());
        local.or_else(|| self.globals.get(name).cloned())
    }

    fn type_of(&self, ty: Option<Node<'_>>, at: Node<'_>) -> R<E> {
        let Some(ty) = ty else {
            return self.not_yet(at, "a declaration without a type");
        };
        let t = text(ty, self.src)
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        match self.ctype(&t) {
            Ok(e) => Ok(e),
            Err(why) => self.not_yet(ty, why),
        }
    }

    // ---- statements ----
}

fn push(out: &mut Vec<Stmt>, s: Stmt) -> R<()> {
    out.push(s);
    Ok(())
}

enum PShape {
    Buffer(E, bool),
    /// A pointer to a CUDA vector type (`const float2* p`, `cuFloatComplex* z`): a buffer of the lane type read two or four lanes
    /// at a time (lane type, lane count, `const`).
    VecBuffer(E, u8, bool),
    Scalar(E),
    /// A CUDA vector passed by value (`float2 p`): lane type and lane count.
    Vector(E, u8),
    /// A struct passed by value (its type name).
    Struct(String),
    /// A pointer to a struct the caller gave a layout (type name, `const`): a byte buffer read and written through the layout.
    /// Its first float field type, if any, which counts toward the kernel's compute type as a float parameter does.
    Laid(String, bool, Option<E>),
    /// A `cudaTextureObject_t` the caller described: a read-only `F32` buffer of the stated rank.
    Texture(TextureSpec),
    /// A `cudaSurfaceObject_t` the caller described: a write-only buffer of the stated rank and texel type.
    Surface(SurfaceSpec),
}
