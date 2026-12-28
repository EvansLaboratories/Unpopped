// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The kernel-layer interpreter** (`docs/ir-kernel-layer.md` section 5): runs a
//! [`KernelFn`] on one logical thread, in plain Rust, with no emitter and no device.
//!
//! It exists so that "the layers agree" (`lift_opdef` of an `OpDef` computes what
//! `oracle::evaluate` computes) is a test that runs anywhere. It reuses the oracle's own
//! evaluator for floating-point expressions, so a lifted body is evaluated by the *same code*
//! that evaluates the original body: the comparison is bit-for-bit by construction, not by
//! approximation.
//!
//! # How expressions are evaluated
//!
//! * An **integer** expression (loop bounds, coordinates, integer conditions) goes to a small
//!   evaluator here: `ConstInt`, `Local`, `Add`, `Sub`, `Mul`, `Min`, `Max`, wrapped to the
//!   type's width exactly as `docs/ir-typed-expressions.md` section 8.
//! * A **compute-dtype** expression is rewritten (`Local(i)` becomes `Input(slot)`) and handed to
//!   the oracle's evaluator, with the locals as the leaf values. This is what the oracle does to
//!   an `OpDef` body, with `Input(k)` read from a buffer; here it is read from a local.
//! * Anything else (a packed value, an integer operation outside the subset above, a float
//!   expression that reads a non-compute local) is [`KernelTrap::Unsupported`], never a guess.
//!
//! # Rounding: once per STATEMENT, at f64, not once per operation
//!
//! A float expression is evaluated at `f64` and rounded to the compute dtype **once, where it is stored** (`settle` for a local, the
//! element store for a buffer): `a*b - c*d` computes both products exactly. This is a higher-precision REFERENCE that a device is
//! compared against inside a fidelity band (`oracle/fidelity.rs`), not an interpreter of C semantics: it is neither C's unfused
//! per-operation `float` arithmetic nor a literal fused multiply-add. A kernel whose result depends on per-operation rounding
//! (a cancellation such as `cuCmulf((x, 1 + 2^-11), (x, 1)).re` with `x = 1 + 2^-12`: `2^-24` here and in a fused kernel, `0` in
//! unfused `f32`) is therefore NOT discriminated by value, only by the shape of the IR (`tests/kernel_body_complex.rs` pins
//! the shape). A per-operation mode for bit-exact device tests is ROADMAP U45.

use super::expr_eval::val_to_num;
use super::kernel_f128::scalar_float;
use super::kernel_mem::{AccessKind, ThreadCtx};
use super::kernel_print::Printed;
use super::kernel_raw::le_word;
pub use super::kernel_trap::KernelTrap;
use super::wide_ops::{
    as_wide, wide_add, wide_binary, wide_cast, wide_compare, wide_div, wide_mul, wide_sub,
};
use super::{
    Eval, TypedBuffer, Val, eval, int_val, load_val, panic_reduced, raw_to_i128, read_elem,
    store_val,
};
use crate::cast_ref::Num;
use crate::ir::{BinaryOp, CastSpec, Saturation, ScalarExpr, UnaryOp};
use crate::kernel::{
    AtomicOp, Block, BufferRole, KernelFn, ParamKind, Place, PrintPart, PtrBase, SpecValue, Stmt,
    check_kernel,
};
use crate::types::{self, Ty, map_children};
use crate::wide_int::W256;
use unpopped_vocab::ElementKind;

/// Why the interpreter does not run a two-block product (ROADMAP U85): it is refused by name, never emulated.
const PAIR_REFUSAL: &str =
    "Tcgen05MmaPair (a two-block tcgen05.mma, cta_group::2): only an NVIDIA emitter lowers it";

/// Why the interpreter does not run the tensor-map statements (ROADMAP U82).
const TENSOR_COPY_REFUSAL: &str =
    "CopyTensor (cp.async.bulk.tensor): only an NVIDIA emitter lowers it";
const TENSOR_PREFETCH_REFUSAL: &str =
    "PrefetchTensor (cp.async.bulk.prefetch.tensor): only an NVIDIA emitter lowers it";
const TENSOR_STORE_REFUSAL: &str =
    "CopyTensorStore (cp.async.bulk.tensor): only an NVIDIA emitter lowers it";
const TENSOR_GATHER_REFUSAL: &str =
    "GatherTensor (cp.async.bulk.tensor tile::gather4): only an NVIDIA emitter lowers it";
const TENSOR_SCATTER_REFUSAL: &str =
    "ScatterTensor (cp.async.bulk.tensor tile::scatter4): only an NVIDIA emitter lowers it";
const MAP_REPLACE_REFUSAL: &str =
    "TensorMapReplace (tensormap.replace): only an NVIDIA emitter lowers it";
const MAP_FENCE_REFUSAL: &str =
    "TensorMapFence (fence.proxy.tensormap::generic): only an NVIDIA emitter lowers it";
const CLUSTER_PROXY_FENCE_REFUSAL: &str = "ClusterProxyFence (fence.proxy.async::generic at cluster scope): only an NVIDIA emitter lowers it";
const MAP_COPY_FENCE_REFUSAL: &str =
    "TensorMapCopyFence (tensormap.cp_fenceproxy): only an NVIDIA emitter lowers it";
/// Why the interpreter does not run a copy into tensor memory (ROADMAP U86).
const RAW_DESCRIPTOR_REFUSAL: &str =
    "MmaRawDescriptor (a matrix multiply given descriptor words): only an NVIDIA emitter lowers it";
const WGMMA_SPARSE_REFUSAL: &str =
    "WgmmaSparse (wgmma.mma_async.sp): only an NVIDIA emitter lowers it";
const CP_REFUSAL: &str = "Tcgen05Cp (tcgen05.cp): only an NVIDIA emitter lowers it";
/// Why the interpreter does not run a commit that signals other blocks of a cluster (ROADMAP U95).
const COMMIT_MULTICAST_REFUSAL: &str =
    "Tcgen05CommitMulticast (tcgen05.commit.multicast::cluster): only an NVIDIA emitter lowers it";
/// Why the interpreter does not run an operation that reaches other blocks of a cluster (ROADMAP U93).
const MBAR_CLUSTER_REFUSAL: &str =
    "MbarCluster (an mbarrier operation on other blocks): only an NVIDIA emitter lowers it";
const TENSOR_MULTICAST_REFUSAL: &str = "CopyTensorMulticast (cp.async.bulk.tensor.multicast::cluster): only an NVIDIA emitter lowers it";
const BULK_MULTICAST_REFUSAL: &str =
    "CopyBulkMulticast (cp.async.bulk.multicast::cluster): only an NVIDIA emitter lowers it";
/// Why the interpreter does not run a bulk copy that combines at the destination or lands in another block (ROADMAP U94).
const BULK_REDUCE_REFUSAL: &str =
    "CopyBulkReduce (cp.reduce.async.bulk): only an NVIDIA emitter lowers it";
const BULK_CLUSTER_REFUSAL: &str =
    "CopyBulkCluster (a bulk copy into another block): only an NVIDIA emitter lowers it";
const STORE_ASYNC_CLUSTER_REFUSAL: &str = "StoreAsyncCluster (st.async or red.async into another block): only an NVIDIA emitter lowers it";
const COPY_ARRIVE_REFUSAL: &str =
    "AsyncCopyArrive (cp.async.mbarrier.arrive): only an NVIDIA emitter lowers it";
/// Why the interpreter does not run a statement that names its participants: refused by name, never emulated.
pub(super) const MASKED_SYNC_REFUSAL: &str =
    "MaskedSync (a barrier with a member mask): only an NVIDIA emitter lowers it";
pub(super) const MASKED_COLLECTIVE_REFUSAL: &str =
    "MaskedCollective (a collective with a member mask): only an NVIDIA emitter lowers it";

/// A buffer map entry at or above this is not a root argument but the entry's allocation `entry - ALLOC_BIND`:
/// a callee's buffer parameter bound to a `Shared` or `Private` array passed as a `CallArg::Alloc`.
pub(super) const ALLOC_BIND: usize = 1 << 40;

/// Statements the interpreter will execute before declaring a run runaway. It bounds the
/// *interpreter* (so a test of a bad program terminates); it is not part of the language.
pub const STEP_LIMIT: u64 = 10_000_000;

/// One argument, aligned with [`KernelFn::params`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum KernelArg {
    /// A buffer parameter's storage. Outputs must be passed zeroed or pre-filled by the caller.
    Buffer(TypedBuffer),
    /// An integer scalar parameter.
    Int(i128),
    /// A floating-point scalar parameter.
    Float(f64),
    /// A struct parameter's field values, in field order (`Int` or `Float` each).
    Struct(Vec<KernelArg>),
    /// A pointer-array parameter (ROADMAP U107): per pointer, the buffer parameter it names (by parameter index) and an element
    /// offset into it. Each named parameter must be a buffer of the array's element type whose role allows the array's.
    PtrArray(Vec<(u32, i64)>),
    /// A pointer parameter of a launched entry function, or a pointer field of a struct parameter: the buffer parameter it
    /// names (by parameter index) and an element offset into it. That parameter must be a buffer of the pointer's element
    /// type whose role allows the pointer's role. The binding is a named buffer and an offset; nothing is read from the
    /// pointer's space.
    Ptr(u32, i64),
}

pub(super) enum Flow {
    Next,
    Break,
    Continue,
    Return,
}

/// The per-lane words of the wide packed values a thread has made, each distinct value held once.
#[derive(Default)]
pub(super) struct WideTable {
    words: Vec<std::sync::Arc<[u128]>>,
    index: std::collections::HashMap<std::sync::Arc<[u128]>, u32>,
}

impl WideTable {
    fn intern(&mut self, words: &[u128]) -> u32 {
        if let Some(&at) = self.index.get(words) {
            return at;
        }
        let at = self.words.len() as u32;
        let words: std::sync::Arc<[u128]> = words.into();
        self.words.push(words.clone());
        self.index.insert(words, at);
        at
    }
}

/// How a compare-and-exchange ended.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Cas {
    Stored,
    /// The element differs from the expected value.
    Mismatch,
    /// A weak compare-and-exchange that matched and failed all the same.
    Spurious,
}

pub(super) struct Machine<'a> {
    pub(super) k: &'a KernelFn,
    pub(super) local_tys: Vec<Ty>,
    pub(super) locals: Vec<Option<Val>>,
    /// The per-lane words of the packed values wider than 128 bits, each distinct value once ([`Val::Lanes`]).
    pub(super) wide: WideTable,
    /// The frame's pointer arrays, kept apart from `locals`.
    pub(super) ptr_arrays: super::kernel_ptr::PtrArrays,
    pub(super) args: &'a mut [KernelArg],
    /// The module a `Call` resolves in (`run_module` only).
    pub(super) module: Option<&'a crate::kernel::Module>,
    /// Inside a callee: the root argument each buffer parameter is bound to. Empty in the entry frame.
    pub(super) bufmap: Vec<usize>,
    /// The index of the running function in `module` (the entry's, outside a call).
    pub(super) fn_idx: u32,
    /// The function whose `allocs` an allocation index names: always the entry, since only it declares any.
    pub(super) alloc_k: &'a KernelFn,
    pub(super) steps: u64,
    /// The weak compare-and-exchange statements that have already failed spuriously for this thread (by address).
    pub(super) weak_failed: Vec<usize>,
    /// The functions waiting on a call of the recursive evaluator, outermost first (what a `max_depth` counts).
    pub(super) callers: Vec<u32>,
    /// The grids this thread launched in the phase it is running (`Stmt::LaunchGrid`).
    pub(super) launched: Vec<super::kernel_launch_grid::Launched>,
    /// The statements a thread may execute before [`KernelTrap::StepLimit`] ([`STEP_LIMIT`] unless a launch lowers it).
    pub(super) limit: u64,
    /// Stop after each atomic or fence so the launch scheduler can switch blocks.
    pub(super) yields: bool,
    /// Present only under `run_launch`: which thread this is, and the memory it shares.
    pub(super) ctx: Option<ThreadCtx<'a>>,
}

/// Run `k` on `args` (one per parameter, in order). Buffers are updated in place.
///
/// # Errors
///
/// A [`KernelTrap`].
pub fn run_kernel(k: &KernelFn, args: &mut [KernelArg]) -> Result<(), KernelTrap> {
    check_kernel(k).map_err(KernelTrap::Malformed)?;
    let resolved = k.resolve_aggregates();
    let k = &*resolved;
    if k.launch.is_some() || !k.allocs.is_empty() {
        return Err(KernelTrap::Unsupported(
            "a launched or allocating kernel runs under run_launch, not run_kernel",
        ));
    }
    if args.len() != k.params.len() {
        return Err(KernelTrap::ArgMismatch("one argument per parameter"));
    }
    check_restrict_bindings(k, args)?;
    Machine::new(k, args, None).run_body()
}

/// Refuse arguments that reach the storage of a `restrict` parameter of `k` by a second binding (a pointer array naming it).
/// This is the whole check of [`KernelFn::restrict_params`]: it reads the bindings, not the accesses.
pub(super) fn check_restrict_bindings(k: &KernelFn, args: &[KernelArg]) -> Result<(), KernelTrap> {
    let restricted = |param: u32| {
        k.restrict_params
            .contains(&param)
            .then_some(KernelTrap::RestrictAliased { param })
    };
    for a in args {
        let named: Vec<u32> = match a {
            KernelArg::PtrArray(pointers) => pointers.iter().map(|(p, _)| *p).collect(),
            KernelArg::Ptr(p, _) => vec![*p],
            KernelArg::Struct(vals) => vals
                .iter()
                .filter_map(|v| match v {
                    KernelArg::Ptr(p, _) => Some(*p),
                    _ => None,
                })
                .collect(),
            _ => continue,
        };
        if let Some(t) = named.into_iter().find_map(restricted) {
            return Err(t);
        }
    }
    Ok(())
}

/// An entry function's pointer local, with the element type and role it is used as.
struct EntryPtr {
    local: u32,
    elem: ElementKind,
    role: BufferRole,
}

/// The entry function's pointer `ptr` bound to element `at.1` of buffer parameter `at.0`.
/// A scalar argument as a value of its parameter type: an integer for an integer type, a float for a float type, otherwise none.
fn scalar_arg(ty: ElementKind, a: &KernelArg) -> Option<Val> {
    match a {
        KernelArg::Int(v) if types::int_range(ty).is_some() => Some(int_val(*v, ty)),
        KernelArg::Float(v) if types::int_range(ty).is_none() => Some(scalar_float(ty, *v)),
        _ => None,
    }
}

fn bind_entry_pointer(
    k: &KernelFn,
    locals: &mut [Option<Val>],
    ptr: &EntryPtr,
    at: (u32, i64),
) -> Result<(), KernelTrap> {
    let (target, offset) = at;
    let (elem, role) = (ptr.elem, ptr.role);
    let allowed = match k.params.get(target as usize).map(|p| &p.kind) {
        Some(ParamKind::Buffer {
            elem: e, role: r, ..
        }) => *e == elem && (!role.reads() || r.reads()) && (!role.writes() || r.writes()),
        _ => false,
    };
    if !allowed {
        return Err(KernelTrap::ArgMismatch(
            "a pointer argument names no buffer parameter of its element type and role",
        ));
    }
    locals[ptr.local as usize] = Some(Val::Ptr(PtrBase::Buffer(target), offset));
    Ok(())
}

impl<'a> Machine<'a> {
    pub(super) fn new(
        k: &'a KernelFn,
        args: &'a mut [KernelArg],
        ctx: Option<ThreadCtx<'a>>,
    ) -> Self {
        Self {
            k,
            local_tys: k.locals.iter().map(|d| d.ty()).collect(),
            locals: vec![None; k.locals.len()],
            wide: WideTable::default(),
            ptr_arrays: super::kernel_ptr::frame_arrays(k),
            args,
            module: None,
            bufmap: Vec::new(),
            fn_idx: 0,
            alloc_k: k,
            steps: 0,
            weak_failed: Vec::new(),
            callers: Vec::new(),
            launched: Vec::new(),
            limit: STEP_LIMIT,
            yields: false,
            ctx,
        }
    }

    /// The same machine, resolving calls in `m`, running function `entry` of it.
    pub(super) fn with_module(mut self, m: &'a crate::kernel::Module, entry: u32) -> Self {
        self.module = Some(m);
        self.fn_idx = entry;
        self
    }

    /// The entry's allocation a buffer parameter of the running function is bound to, with the index
    /// expression of an access through it (`Place::Logical` of rank 1 on an allocation-bound parameter).
    pub(super) fn alloc_bound<'p>(&self, place: &'p Place) -> Option<(u32, &'p ScalarExpr)> {
        let Place::Logical { buffer, coords } = place else {
            return None;
        };
        let root = self.root(*buffer);
        match (root.checked_sub(ALLOC_BIND), coords.as_slice()) {
            (Some(a), [index]) => Some((u32::try_from(a).ok()?, index)),
            _ => None,
        }
    }

    /// A `Place::Raw` whose buffer parameter is bound to an allocation is the same bytes of that allocation.
    fn bound_raw(&self, place: &Place) -> Option<Place> {
        let Place::Raw {
            buffer,
            byte_offset,
            elem,
        } = place
        else {
            return None;
        };
        let alloc = u32::try_from(self.root(*buffer).checked_sub(ALLOC_BIND)?).ok()?;
        Some(Place::AllocRaw {
            alloc,
            byte_offset: byte_offset.clone(),
            elem: *elem,
        })
    }

    /// The root argument a buffer parameter of the running function names (an allocation binding is
    /// `ALLOC_BIND + index`).
    pub(super) fn root(&self, buffer: u32) -> usize {
        self.bufmap
            .get(buffer as usize)
            .copied()
            .unwrap_or(buffer as usize + self.dev_base())
    }

    /// Where this device's arguments start in `args`: a multi-device launch lays the devices' arguments end to end.
    pub(super) fn dev_base(&self) -> usize {
        self.ctx
            .as_ref()
            .map_or(0, |c| c.device as usize * c.stride)
    }

    /// The root argument of the copy that device `device` (an integer expression) holds of the buffer whose root on
    /// this device is `root` (a `Place::Peer`).
    fn peer_root(&mut self, root: usize, device: &ScalarExpr) -> Result<usize, KernelTrap> {
        let Ty::Scalar(t) = types::infer_ty_in(device, self.k.compute, &self.local_tys)
            .map_err(|_| KernelTrap::Unsupported("device rank type"))?
        else {
            return Err(KernelTrap::Unsupported("packed device rank"));
        };
        let rank = self.eval_int(device, t)?;
        let (base, stride, devices) = match &self.ctx {
            Some(c) => (self.dev_base(), c.stride, c.launch.devices),
            None => return Err(KernelTrap::Unsupported("a peer access outside run_launch")),
        };
        if rank < 0 || rank >= i128::from(devices) {
            return Err(KernelTrap::DeviceRankOutOfRange { rank });
        }
        if root < base || root >= base + stride {
            return Err(KernelTrap::Unsupported(
                "a peer place on a buffer bound to an allocation",
            ));
        }
        Ok(root - base + usize::try_from(rank).unwrap_or(0) * stride)
    }

    /// Every device's copy of the element a `Place::Multicast` names: `(root argument, element offset)` per device, in
    /// rank order, each bounds-checked against that device's own copy (ROADMAP U12 slice 3).
    fn multicast_targets(&mut self, place: &Place) -> Result<Vec<(usize, usize)>, KernelTrap> {
        let Place::Multicast { buffer, coords } = place else {
            unreachable!("multicast_targets is called for a Place::Multicast");
        };
        let mut cs = Vec::with_capacity(coords.len());
        for c in coords {
            let Ty::Scalar(t) = types::infer_ty_in(c, self.k.compute, &self.local_tys)
                .map_err(|_| KernelTrap::Unsupported("coordinate type"))?
            else {
                return Err(KernelTrap::Unsupported("packed coordinate"));
            };
            cs.push(self.eval_int(c, t)?);
        }
        let (stride, devices) = match &self.ctx {
            Some(c) => (c.stride, c.launch.devices),
            None => {
                return Err(KernelTrap::Unsupported(
                    "a multicast access outside run_launch",
                ));
            }
        };
        let root = self.root(*buffer);
        let base = self.dev_base();
        if root < base || root >= base + stride {
            return Err(KernelTrap::Unsupported(
                "a multicast place on a buffer bound to an allocation",
            ));
        }
        let first = root - base;
        let mut out = Vec::new();
        for d in 0..usize::try_from(devices).unwrap_or(0) {
            let at = first + d * stride;
            let KernelArg::Buffer(tb) = &self.args[at] else {
                return Err(KernelTrap::ArgMismatch(
                    "a Place names a non-buffer argument",
                ));
            };
            let mut off = i128::from(tb.base_offset);
            for (a, &c) in cs.iter().enumerate() {
                if c < 0 || c >= i128::from(tb.shape[a]) {
                    return Err(KernelTrap::OutOfBounds { buffer: *buffer });
                }
                off += c * i128::from(tb.strides[a]);
            }
            let off =
                usize::try_from(off).map_err(|_| KernelTrap::OutOfBounds { buffer: *buffer })?;
            out.push((at, off));
        }
        Ok(out)
    }

    /// Bind the arguments and run the body to completion (one logical thread).
    pub(super) fn run_body(&mut self) -> Result<(), KernelTrap> {
        self.bind_args()?;
        let k = self.k;
        self.exec_block(&k.body).map(|_| ())
    }

    /// A specialization constant is built in: binds its default whatever the launch slot holds; true when parameter `i` is one.
    fn bind_spec_const(
        k: &KernelFn,
        locals: &mut [Option<Val>],
        (i, p): (usize, &crate::kernel::Param),
    ) -> bool {
        // a specialization constant is built in: the oracle binds its default whatever the launch slot holds
        if let (Some(sc), ParamKind::Scalar { ty, local }) = (
            k.spec_consts.iter().find(|c| c.param as usize == i),
            &p.kind,
        ) {
            locals[*local as usize] = Some(match sc.default {
                SpecValue::Int(v) => int_val(v, *ty),
                SpecValue::Float(v) => Val::Float(v),
            });
            return true;
        }
        false
    }

    /// Binds a struct parameter's fields: a pointer field to its named buffer and offset, a scalar field to its value.
    fn bind_struct_fields(
        k: &KernelFn,
        locals: &mut [Option<Val>],
        fields: &[crate::kernel::StructField],
        vals: &[KernelArg],
    ) -> Result<(), KernelTrap> {
        for (f, v) in fields.iter().zip(vals) {
            if let Some((_, role)) = f.pointer {
                let KernelArg::Ptr(target, at) = v else {
                    return Err(KernelTrap::ArgMismatch(
                        "a pointer field needs a named buffer and an offset",
                    ));
                };
                bind_entry_pointer(
                    k,
                    locals,
                    &EntryPtr {
                        local: f.local,
                        elem: f.ty,
                        role,
                    },
                    (*target, *at),
                )?;
                continue;
            }
            match v {
                KernelArg::Int(x) if types::int_range(f.ty).is_some() => {
                    locals[f.local as usize] = Some(int_val(*x, f.ty));
                }
                KernelArg::Float(x) if types::int_range(f.ty).is_none() => {
                    locals[f.local as usize] = Some(scalar_float(f.ty, *x));
                }
                _ => {
                    return Err(KernelTrap::ArgMismatch(
                        "a struct field argument differs from its field type",
                    ));
                }
            }
        }
        Ok(())
    }

    /// A pointer-array argument may name only buffer parameters the array can point at.
    fn check_ptr_array_targets(&self, i: usize, v: &[(u32, i64)]) -> Result<(), KernelTrap> {
        let targets = crate::kernel_check::pointer::array_targets(self.k, i as u32);
        if v.iter()
            .any(|(p, _)| !targets.contains(&crate::kernel::PtrBase::Buffer(*p)))
        {
            return Err(KernelTrap::ArgMismatch(
                "a pointer-array element names no buffer parameter the array may point at",
            ));
        }
        Ok(())
    }

    pub(super) fn bind_args(&mut self) -> Result<(), KernelTrap> {
        let base = self.dev_base();
        let k = self.k;
        for (i, (p, a)) in k.params.iter().zip(self.args[base..].iter()).enumerate() {
            if Self::bind_spec_const(k, &mut self.locals, (i, p)) {
                continue;
            }
            match (&p.kind, a) {
                (ParamKind::Struct { fields }, KernelArg::Struct(vals))
                    if fields.len() == vals.len() =>
                {
                    Self::bind_struct_fields(k, &mut self.locals, fields, vals)?;
                }
                (ParamKind::Buffer { elem, .. }, KernelArg::Buffer(b)) if b.dtype == *elem => {}
                (
                    ParamKind::Pointer {
                        elem, role, local, ..
                    },
                    KernelArg::Ptr(target, at),
                ) => bind_entry_pointer(
                    k,
                    &mut self.locals,
                    &EntryPtr {
                        local: *local,
                        elem: *elem,
                        role: *role,
                    },
                    (*target, *at),
                )?,
                (ParamKind::PtrArray { len, .. }, KernelArg::PtrArray(v))
                    if v.len() == *len as usize =>
                {
                    self.check_ptr_array_targets(i, v)?;
                }
                (ParamKind::Scalar { ty, local }, KernelArg::Int(_) | KernelArg::Float(_))
                    if scalar_arg(*ty, a).is_some() =>
                {
                    self.locals[*local as usize] = scalar_arg(*ty, a);
                }
                _ => {
                    return Err(KernelTrap::ArgMismatch(
                        "argument kind or dtype differs from its parameter",
                    ));
                }
            }
        }
        Ok(())
    }

    pub(super) fn tick(&mut self) -> Result<(), KernelTrap> {
        self.steps += 1;
        if self.steps > self.limit {
            Err(KernelTrap::StepLimit)
        } else {
            Ok(())
        }
    }

    pub(super) fn exec_block(&mut self, b: &Block) -> Result<Flow, KernelTrap> {
        for st in &b.0 {
            self.tick()?;
            match self.exec_stmt(st)? {
                Flow::Next => {}
                other => return Ok(other),
            }
        }
        Ok(Flow::Next)
    }

    fn exec_stmt(&mut self, st: &Stmt) -> Result<Flow, KernelTrap> {
        match st {
            Stmt::Let { .. }
            | Stmt::Load { .. }
            | Stmt::MaskedLoad { .. }
            | Stmt::Sample { .. }
            | Stmt::ImageQuery { .. }
            | Stmt::BindlessLoad { .. }
            | Stmt::BindlessStore { .. }
            | Stmt::LaneShuffle { .. }
            | Stmt::Assign { .. }
            | Stmt::Store { .. }
            | Stmt::MaskedStore { .. }
            | Stmt::SetPtr { .. }
            | Stmt::StorePtr { .. }
            | Stmt::PtrToInt { .. }
            | Stmt::PtrCompare { .. }
            | Stmt::AtomicRmw { .. }
            | Stmt::AtomicCas { .. }
            | Stmt::AtomicCasWeak { .. }
            | Stmt::MulticastLoadReduce { .. }
            | Stmt::GridDepWait
            | Stmt::GridDepLaunchDependents
            | Stmt::ProxyFence { .. }
            | Stmt::Assume { .. }
            | Stmt::Trap
            | Stmt::Sleep { .. }
            | Stmt::ReadCounter { .. }
            | Stmt::ActiveMask { .. }
            | Stmt::StreamKShare { .. }
            | Stmt::WorkRequest { .. }
            | Stmt::GridRegisters { .. }
            | Stmt::Print { .. }
            | Stmt::MatVec { .. }
            | Stmt::OuterAccumulate { .. }
            | Stmt::ScheduleHint { .. }
            | Stmt::PrefetchBulk { .. }
            | Stmt::Prefetch { .. }
            | Stmt::RegisterBudget { .. }
            | Stmt::Fence { .. } => {
                self.exec_simple(st)?;
            }
            Stmt::LaneFact { .. } => {
                return Err(KernelTrap::Unsupported(
                    "a LaneFact needs a launch (it relates the values of several lanes)",
                ));
            }
            Stmt::Collective { .. } | Stmt::CollectiveTuple { .. } => {
                return Err(KernelTrap::Unsupported("Collective"));
            }
            Stmt::MaskedSync { .. } => {
                return Err(KernelTrap::Unsupported(MASKED_SYNC_REFUSAL));
            }
            Stmt::MaskedCollective { .. } => {
                return Err(KernelTrap::Unsupported(MASKED_COLLECTIVE_REFUSAL));
            }
            Stmt::LetGroup { .. }
            | Stmt::TileBind { .. }
            | Stmt::TileMap { .. }
            | Stmt::AssignGroup { .. }
            | Stmt::StoreAggregate { .. }
            | Stmt::LoadGroup { .. }
            | Stmt::LoadLanes { .. }
            | Stmt::StoreLanes { .. } => {
                return Err(KernelTrap::Unsupported("an unresolved aggregate statement"));
            }
            Stmt::Mma { .. } => return Err(KernelTrap::Unsupported("Mma")),
            Stmt::MarkedLoad { .. }
            | Stmt::MarkedMaskedLoad { .. }
            | Stmt::AtomicRmwL2 { .. }
            | Stmt::SurfaceStore { .. }
            | Stmt::ReleaseAsyncGlobal { .. }
            | Stmt::MarkedStore { .. }
            | Stmt::AtomicLoad { .. }
            | Stmt::AtomicStore { .. } => return Err(nvidia_only_refusal(st)),
            Stmt::TileLoad { .. }
            | Stmt::TileMma { .. }
            | Stmt::TileFill { .. }
            | Stmt::TileConvert { .. }
            | Stmt::TileAxpby { .. }
            | Stmt::TileShape { .. }
            | Stmt::TileStore { .. } => self.exec_tile(st)?,
            Stmt::Tcgen05MmaPair { .. } => {
                return Err(KernelTrap::Unsupported(PAIR_REFUSAL));
            }
            Stmt::CopyTensor { .. } => {
                return Err(KernelTrap::Unsupported(TENSOR_COPY_REFUSAL));
            }
            Stmt::PrefetchTensor { .. } => {
                return Err(KernelTrap::Unsupported(TENSOR_PREFETCH_REFUSAL));
            }
            Stmt::CopyTensorStore { .. } => {
                return Err(KernelTrap::Unsupported(TENSOR_STORE_REFUSAL));
            }
            Stmt::GatherTensor { .. } => {
                return Err(KernelTrap::Unsupported(TENSOR_GATHER_REFUSAL));
            }
            Stmt::ScatterTensor { .. } => {
                return Err(KernelTrap::Unsupported(TENSOR_SCATTER_REFUSAL));
            }
            Stmt::TensorMapReplace { .. } => {
                return Err(KernelTrap::Unsupported(MAP_REPLACE_REFUSAL));
            }
            Stmt::TensorMapFence { .. } => {
                return Err(KernelTrap::Unsupported(MAP_FENCE_REFUSAL));
            }
            Stmt::ClusterProxyFence { .. } => {
                return Err(KernelTrap::Unsupported(CLUSTER_PROXY_FENCE_REFUSAL));
            }
            Stmt::TensorMapCopyFence { .. } => {
                return Err(KernelTrap::Unsupported(MAP_COPY_FENCE_REFUSAL));
            }
            Stmt::Tcgen05Cp { .. } => {
                return Err(KernelTrap::Unsupported(CP_REFUSAL));
            }
            Stmt::Tcgen05CommitMulticast { .. } => {
                return Err(KernelTrap::Unsupported(COMMIT_MULTICAST_REFUSAL));
            }
            Stmt::MbarCluster { .. } => {
                return Err(KernelTrap::Unsupported(MBAR_CLUSTER_REFUSAL));
            }
            Stmt::CopyBulkMulticast { .. } => {
                return Err(KernelTrap::Unsupported(BULK_MULTICAST_REFUSAL));
            }
            Stmt::CopyTensorMulticast { .. } => {
                return Err(KernelTrap::Unsupported(TENSOR_MULTICAST_REFUSAL));
            }
            Stmt::CopyBulkReduce { .. } => {
                return Err(KernelTrap::Unsupported(BULK_REDUCE_REFUSAL));
            }
            Stmt::CopyBulkCluster { .. } => {
                return Err(KernelTrap::Unsupported(BULK_CLUSTER_REFUSAL));
            }
            Stmt::StoreAsyncCluster { .. } => {
                return Err(KernelTrap::Unsupported(STORE_ASYNC_CLUSTER_REFUSAL));
            }
            Stmt::AsyncCopyArrive { .. } => {
                return Err(KernelTrap::Unsupported(COPY_ARRIVE_REFUSAL));
            }
            Stmt::MmaRawDescriptor { .. } => {
                return Err(KernelTrap::Unsupported(RAW_DESCRIPTOR_REFUSAL));
            }
            Stmt::WgmmaSparse { .. } => {
                return Err(KernelTrap::Unsupported(WGMMA_SPARSE_REFUSAL));
            }
            Stmt::Tcgen05Mma { .. }
            | Stmt::Tcgen05Commit { .. }
            | Stmt::Tcgen05Ld { .. }
            | Stmt::Tcgen05St { .. }
            | Stmt::Tcgen05WaitLd
            | Stmt::Tcgen05WaitSt
            | Stmt::Tcgen05Fence { .. }
            | Stmt::Tcgen05Shift { .. }
            | Stmt::Tcgen05Alloc { .. }
            | Stmt::Tcgen05Dealloc { .. }
            | Stmt::Tcgen05RelinquishPermit => {
                return Err(KernelTrap::Unsupported("a tcgen05 statement"));
            }
            Stmt::Wgmma { .. } | Stmt::WgmmaFence | Stmt::WgmmaCommit | Stmt::WgmmaWait { .. } => {
                return Err(KernelTrap::Unsupported("a wgmma statement"));
            }
            Stmt::MatrixLoad { .. } => return Err(KernelTrap::Unsupported("MatrixLoad")),
            Stmt::MbarInit { .. }
            | Stmt::MbarArrive { .. }
            | Stmt::MbarArriveDrop { .. }
            | Stmt::MbarCompleteTx { .. }
            | Stmt::MbarExpectTx { .. }
            | Stmt::MbarTestWait { .. }
            | Stmt::MbarInitFence
            | Stmt::MbarInval { .. }
            | Stmt::MbarWait { .. } => {
                return Err(KernelTrap::Unsupported("an mbarrier statement"));
            }
            Stmt::MatrixStore { .. } => return Err(KernelTrap::Unsupported("MatrixStore")),
            Stmt::CopyBulk { .. } => return Err(KernelTrap::Unsupported("CopyBulk")),
            Stmt::CopyUnpack { .. } => return Err(KernelTrap::Unsupported("CopyUnpack")),
            Stmt::ExternCall {
                decl,
                args,
                results,
                places,
            } => self.exec_extern(*decl, (args, places), results)?,
            Stmt::LaunchGrid { .. } => {
                return Err(KernelTrap::Unsupported(
                    "a LaunchGrid runs only under run_launch_module",
                ));
            }
            Stmt::Call {
                callee,
                args,
                result,
            } => self.exec_call(*callee, args, result.as_slice())?,
            Stmt::CallTuple {
                callee,
                args,
                results,
            } => self.exec_call(*callee, args, results)?,
            Stmt::If { cond, then, els } => {
                let taken = self.truthy(cond)?;
                return self.exec_block(if taken { then } else { els });
            }
            Stmt::For {
                local,
                start,
                end,
                step,
                body,
                ..
            } => return self.exec_for(*local, [start, end, step], body),
            Stmt::While { cond, body } => {
                while self.truthy(cond)? {
                    self.tick()?;
                    match self.exec_block(body)? {
                        Flow::Break => break,
                        Flow::Return => return Ok(Flow::Return),
                        Flow::Next | Flow::Continue => {}
                    }
                }
            }
            Stmt::Break => return Ok(Flow::Break),
            Stmt::Continue => return Ok(Flow::Continue),
            Stmt::Return => return Ok(Flow::Return),
            Stmt::Barrier { .. } => {
                return Err(KernelTrap::Unsupported("Barrier (run_launch runs it)"));
            }
            Stmt::CopyBulkStore { .. } | Stmt::BulkCommit | Stmt::BulkWait { .. } => {
                return Err(KernelTrap::Unsupported("a bulk store (run_launch runs it)"));
            }
            Stmt::CopyAsync { .. } | Stmt::AsyncCommit | Stmt::AsyncWait { .. } => {
                return Err(KernelTrap::Unsupported(
                    "an async copy (run_launch runs it)",
                ));
            }
        }
        Ok(Flow::Next)
    }

    /// A statement with no control flow: shared by the recursive evaluator and the resumable one.
    pub(super) fn exec_simple(&mut self, st: &Stmt) -> Result<(), KernelTrap> {
        match st {
            Stmt::SetPtr { local, value } => self.set_ptr(*local, value)?,
            Stmt::StorePtr { array, index, from } => self.store_ptr(*array, index, *from)?,
            Stmt::PtrToInt { local, from } => self.ptr_to_int(*local, *from)?,
            Stmt::PtrCompare {
                local,
                op,
                lhs,
                rhs,
            } => self.ptr_compare(*local, *op, *lhs, *rhs)?,
            Stmt::Let { local, init } => {
                let v = self.eval_value(*local, init)?;
                self.locals[*local as usize] = Some(self.settle(*local, v));
            }
            Stmt::Load { local, place } => {
                let v = match self.local_tys[*local as usize] {
                    Ty::Packed(elem, lanes) => self.load_packed(place, (elem, lanes))?,
                    Ty::Scalar(_) => self.load(place)?,
                };
                self.locals[*local as usize] = Some(v);
            }
            Stmt::MulticastLoadReduce {
                local,
                place,
                op,
                order,
            } => {
                self.set_site(*order, crate::exec::Scope::System);
                let v = self.multicast_load_reduce(*op, place)?;
                self.locals[*local as usize] = Some(v);
            }
            Stmt::MaskedLoad {
                local,
                place,
                mask,
                fill,
            } => {
                // a false mask never reaches the memory: no bounds check, no race record
                let v = if self.truthy(mask)? {
                    self.load(place)?
                } else {
                    let f = self.eval_expr(fill)?;
                    self.settle(*local, f)
                };
                self.locals[*local as usize] = Some(v);
            }
            Stmt::BindlessLoad {
                local,
                table,
                handle,
                coords,
                ..
            } => {
                let place = self.bindless_place(table, handle, coords)?;
                let v = self.load(&place)?;
                self.locals[*local as usize] = Some(v);
            }
            Stmt::BindlessStore {
                table,
                handle,
                coords,
                value,
                ..
            } => {
                let place = self.bindless_place(table, handle, coords)?;
                let v = self.eval_expr(value)?;
                self.store(&place, v)?;
            }
            Stmt::Sample {
                local,
                buffer,
                coords,
                filter,
                address,
                layer,
            } => {
                let v = self.sample(*buffer, layer.as_ref(), coords, (*filter, *address))?;
                self.locals[*local as usize] = Some(Val::Float(f64::from(v)));
            }
            Stmt::ImageQuery {
                local,
                buffer,
                query,
            } => {
                let n = self.image_query(*buffer, *query)?;
                self.locals[*local as usize] =
                    Some(super::expr_eval::int_val(i128::from(n), ElementKind::U32));
            }
            Stmt::LaneShuffle {
                values,
                lanes,
                results,
            } => {
                let read = values
                    .iter()
                    .map(|v| self.eval_expr(v))
                    .collect::<Result<Vec<_>, _>>()?;
                for (&i, &local) in lanes.iter().zip(results) {
                    let v = read[usize::from(i)];
                    self.locals[local as usize] = Some(self.settle(local, v));
                }
            }
            Stmt::Assign { local, value } => {
                let v = self.eval_value(*local, value)?;
                self.locals[*local as usize] = Some(self.settle(*local, v));
            }
            Stmt::Store { place, value } => {
                // a packed value stored whole is a vector store (ROADMAP U15)
                if let Ok(Ty::Packed(elem, lanes)) =
                    types::infer_ty_in(value, self.k.compute, &self.local_tys)
                {
                    self.store_packed(place, value, (elem, lanes))?;
                } else {
                    let v = self.eval_expr(value)?;
                    self.store(place, v)?;
                }
            }
            Stmt::MaskedStore { place, value, mask } => {
                if self.truthy(mask)? {
                    let v = self.eval_expr(value)?;
                    self.store(place, v)?;
                }
            }
            Stmt::AtomicRmw { .. } | Stmt::AtomicCas { .. } | Stmt::AtomicCasWeak { .. } => {
                self.exec_atomic(st)?;
            }
            Stmt::Assume { cond } => {
                if !self.truthy(cond)? {
                    return Err(KernelTrap::AssumptionViolated);
                }
            }
            Stmt::Trap => return Err(KernelTrap::DeviceTrap),
            Stmt::ActiveMask { .. } => {
                return Err(KernelTrap::Unsupported(
                    "Stmt::ActiveMask is lowered only by an NVIDIA emitter",
                ));
            }
            Stmt::ReadCounter { .. } => {
                return Err(KernelTrap::Unsupported(
                    "Stmt::ReadCounter is lowered only by an NVIDIA emitter",
                ));
            }
            Stmt::StreamKShare { .. } => {
                return Err(KernelTrap::Unsupported(
                    "Stmt::StreamKShare is lowered only by an NVIDIA emitter",
                ));
            }
            Stmt::WorkRequest { .. } => {
                return Err(KernelTrap::Unsupported(
                    "Stmt::WorkRequest is lowered only by an NVIDIA emitter",
                ));
            }
            Stmt::GridRegisters { .. } => {
                return Err(KernelTrap::Unsupported(
                    "Stmt::GridRegisters is lowered only by an NVIDIA emitter",
                ));
            }
            Stmt::Sleep { nanos } => {
                self.eval_expr(nanos)?;
            }
            Stmt::Print { parts } => self.print(parts)?,
            Stmt::MatVec { .. } | Stmt::OuterAccumulate { .. } => self.matvec(st)?,
            Stmt::Fence { scope, order } => self.fence(*order, *scope),
            Stmt::ProxyFence { space } => self.proxy_fence(*space),
            Stmt::GridDepWait => self.grid_dep_wait(),
            Stmt::GridDepLaunchDependents => {}
            // a scheduling hint has no meaning: nothing to do (ROADMAP U55)
            // neither has a value: a hint, and a register budget no result depends on
            // a prefetch is a hint: it fills no cache here and faults on nothing
            Stmt::ScheduleHint { .. }
            | Stmt::PrefetchBulk { .. }
            | Stmt::Prefetch { .. }
            | Stmt::RegisterBudget { .. } => {}
            Stmt::CopyAsync {
                dst,
                src,
                elems,
                valid,
                ..
            } => self.copy_async(dst, src, *elems, valid.as_ref())?,
            Stmt::CopyBulk {
                dst,
                src,
                elems,
                bar,
            } => self.copy_bulk(dst, src, *elems, bar)?,
            Stmt::CopyUnpack {
                dst,
                src,
                groups,
                bar,
            } => self.copy_unpack(dst, src, *groups, bar)?,
            Stmt::Tcgen05Mma { .. } => self.tcgen05_mma(st)?,
            Stmt::Tcgen05MmaPair { .. } => return Err(KernelTrap::Unsupported(PAIR_REFUSAL)),
            Stmt::CopyTensor { .. } => {
                return Err(KernelTrap::Unsupported(TENSOR_COPY_REFUSAL));
            }
            Stmt::PrefetchTensor { .. } => {
                return Err(KernelTrap::Unsupported(TENSOR_PREFETCH_REFUSAL));
            }
            Stmt::CopyTensorStore { .. } => {
                return Err(KernelTrap::Unsupported(TENSOR_STORE_REFUSAL));
            }
            Stmt::GatherTensor { .. } => {
                return Err(KernelTrap::Unsupported(TENSOR_GATHER_REFUSAL));
            }
            Stmt::ScatterTensor { .. } => {
                return Err(KernelTrap::Unsupported(TENSOR_SCATTER_REFUSAL));
            }
            Stmt::TensorMapReplace { .. } => {
                return Err(KernelTrap::Unsupported(MAP_REPLACE_REFUSAL));
            }
            Stmt::TensorMapFence { .. } => {
                return Err(KernelTrap::Unsupported(MAP_FENCE_REFUSAL));
            }
            Stmt::ClusterProxyFence { .. } => {
                return Err(KernelTrap::Unsupported(CLUSTER_PROXY_FENCE_REFUSAL));
            }
            Stmt::TensorMapCopyFence { .. } => {
                return Err(KernelTrap::Unsupported(MAP_COPY_FENCE_REFUSAL));
            }
            Stmt::Tcgen05Cp { .. } => self.tcgen05_cp(st)?,
            Stmt::Tcgen05CommitMulticast { .. } => {
                return Err(KernelTrap::Unsupported(COMMIT_MULTICAST_REFUSAL));
            }
            Stmt::MbarCluster { .. } => {
                return Err(KernelTrap::Unsupported(MBAR_CLUSTER_REFUSAL));
            }
            Stmt::CopyBulkMulticast { .. } => {
                return Err(KernelTrap::Unsupported(BULK_MULTICAST_REFUSAL));
            }
            Stmt::CopyTensorMulticast { .. } => {
                return Err(KernelTrap::Unsupported(TENSOR_MULTICAST_REFUSAL));
            }
            Stmt::CopyBulkReduce { .. } => {
                return Err(KernelTrap::Unsupported(BULK_REDUCE_REFUSAL));
            }
            Stmt::CopyBulkCluster { .. } => {
                return Err(KernelTrap::Unsupported(BULK_CLUSTER_REFUSAL));
            }
            Stmt::StoreAsyncCluster { .. } => {
                return Err(KernelTrap::Unsupported(STORE_ASYNC_CLUSTER_REFUSAL));
            }
            Stmt::AsyncCopyArrive { .. } => {
                return Err(KernelTrap::Unsupported(COPY_ARRIVE_REFUSAL));
            }
            Stmt::MmaRawDescriptor { .. } => {
                return Err(KernelTrap::Unsupported(RAW_DESCRIPTOR_REFUSAL));
            }
            Stmt::WgmmaSparse { .. } => {
                return Err(KernelTrap::Unsupported(WGMMA_SPARSE_REFUSAL));
            }
            Stmt::Tcgen05Alloc { d, ncols } => self.tcgen05_alloc(*d, *ncols, true)?,
            Stmt::Tcgen05Dealloc { d, ncols } => self.tcgen05_alloc(*d, *ncols, false)?,
            Stmt::Tcgen05RelinquishPermit => self.tcgen05_relinquish()?,
            Stmt::Tcgen05Shift {
                d,
                lane,
                col,
                two_block,
            } => {
                if *two_block {
                    return Err(KernelTrap::Unsupported(
                        "Tcgen05Shift with two_block (tcgen05.shift.cta_group::2)",
                    ));
                }
                self.tcgen05_shift(*d, lane, col)?;
            }
            Stmt::Tcgen05Ld { .. } => self.tcgen05_ld(st)?,
            Stmt::Tcgen05St {
                dst,
                col,
                count,
                src,
                shape,
                pack,
            } => self.tcgen05_st(*dst, col, *count, *src, *shape, *pack)?,
            Stmt::Tcgen05WaitLd => self.tmem_wait(false)?,
            Stmt::Tcgen05WaitSt => self.tmem_wait(true)?,
            // an ordering edge: no state to change (`Stmt::Tcgen05Fence`)
            Stmt::Tcgen05Fence { .. } => {}
            Stmt::AsyncCommit => self.async_commit()?,
            Stmt::AsyncWait { pending } => self.async_wait(*pending)?,
            Stmt::CopyBulkStore { dst, src, elems } => self.copy_bulk_store(dst, src, *elems)?,
            Stmt::BulkCommit => self.bulk_commit()?,
            Stmt::BulkWait { pending, read } => self.bulk_wait(*pending, *read)?,
            _ => unreachable!("exec_simple is called for straight-line statements only"),
        }
        Ok(())
    }

    /// `MatVec` and `OuterAccumulate`: the operands are read whole before anything is written.
    fn matvec(&mut self, st: &Stmt) -> Result<(), KernelTrap> {
        match st {
            Stmt::MatVec {
                out,
                matrix,
                input,
                bias,
                rows,
                cols,
            } => {
                let shape = (*rows as usize, *cols as usize);
                self.mat_vec(out, matrix, input, bias.as_ref(), shape)
            }
            Stmt::OuterAccumulate {
                matrix,
                row,
                col,
                rows,
                cols,
            } => self.outer_accumulate(matrix, row, col, (*rows as usize, *cols as usize)),
            _ => unreachable!("matvec is called for its two statements only"),
        }
    }

    fn mat_vec(
        &mut self,
        out: &Place,
        matrix: &Place,
        input: &Place,
        bias: Option<&Place>,
        (rows, cols): (usize, usize),
    ) -> Result<(), KernelTrap> {
        let m = self.element_run(matrix, rows * cols)?;
        let x = self.element_run(input, cols)?;
        let b = match bias {
            Some(b) => self.element_run(b, rows)?,
            None => Vec::new(),
        };
        for (i, row) in m.chunks(cols).enumerate() {
            let at = self.run_element(out, i)?;
            let y = row_sum(b.get(i).copied(), row, &x);
            self.store(&at, y)?;
        }
        Ok(())
    }

    fn outer_accumulate(
        &mut self,
        matrix: &Place,
        row: &Place,
        col: &Place,
        (rows, cols): (usize, usize),
    ) -> Result<(), KernelTrap> {
        let a = self.element_run(row, rows)?;
        let b = self.element_run(col, cols)?;
        for (i, x) in a.iter().enumerate() {
            for (j, y) in b.iter().enumerate() {
                let at = self.run_element(matrix, i * b.len() + j)?;
                self.set_site(
                    crate::kernel::MemoryOrder::Relaxed,
                    crate::exec::Scope::Device,
                );
                self.atomic_rmw(AtomicOp::Add, &at, product(*x, *y))?;
            }
        }
        Ok(())
    }

    /// The place `k` elements after `base` (an allocation or rank-1 buffer element).
    fn run_element(&self, base: &Place, k: usize) -> Result<Place, KernelTrap> {
        let at = |e: &ScalarExpr| {
            let first = self.eval_operand_int(e)?;
            Ok::<_, KernelTrap>(ScalarExpr::ConstInt(first + k as i128, ElementKind::I64))
        };
        match base {
            Place::Alloc { alloc, index } => Ok(Place::Alloc {
                alloc: *alloc,
                index: at(index)?,
            }),
            Place::Logical { buffer, coords } if coords.len() == 1 => Ok(Place::Logical {
                buffer: *buffer,
                coords: vec![at(&coords[0])?],
            }),
            _ => Err(KernelTrap::Unsupported("a matrix-vector place")),
        }
    }

    fn element_run(&mut self, base: &Place, n: usize) -> Result<Vec<Val>, KernelTrap> {
        (0..n)
            .map(|k| {
                let at = self.run_element(base, k)?;
                self.load(&at)
            })
            .collect()
    }

    /// An atomic statement: its operands, then the step at the statement's order and scope; the old value, if wanted.
    /// Evaluate a `Print`'s operands and hand the record to the capture, if there is one.
    fn print(&mut self, parts: &[PrintPart]) -> Result<(), KernelTrap> {
        let record = parts
            .iter()
            .map(|part| match part {
                PrintPart::Text(t) => Ok(Printed::Text(t.clone())),
                PrintPart::Value(v) => {
                    let Ok(Ty::Scalar(t)) = types::infer_ty_in(v, self.k.compute, &self.local_tys)
                    else {
                        return Err(KernelTrap::Unsupported("a Print value's type"));
                    };
                    Ok(match val_to_num(self.eval_expr(v)?, t) {
                        Num::I(x) => Printed::Int(x),
                        Num::F(x) => Printed::Float(x),
                    })
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        super::kernel_print::record(record);
        Ok(())
    }

    /// An `AtomicRmw`: a packed operand goes through the packed word path, anything else through the scalar one.
    fn exec_atomic_rmw(
        &mut self,
        op: AtomicOp,
        place: &Place,
        value: &ScalarExpr,
        (order, scope): (crate::kernel::MemoryOrder, crate::exec::Scope),
    ) -> Result<Val, KernelTrap> {
        let packed = types::infer_ty_in(value, self.k.compute, &self.local_tys);
        if let Ok(Ty::Packed(elem, lanes)) = packed {
            let word = self.packed_word(value, (elem, lanes))?;
            self.set_site(order, scope);
            self.packed_atomic(op, place, (elem, lanes), word)
        } else {
            let v = atomic_operand(self.eval_expr(value)?);
            self.set_site(order, scope);
            self.atomic_rmw(op, place, v)
        }
    }

    /// An `AtomicCasWeak` statement: it may fail spuriously once per site, and the `stored` flag local records whether it stored.
    /// Returns the previous value.
    fn exec_cas_weak(&mut self, st: &Stmt) -> Result<Val, KernelTrap> {
        let Stmt::AtomicCasWeak {
            place,
            expected,
            desired,
            stored,
            order,
            failure,
            scope,
            ..
        } = st
        else {
            unreachable!("exec_cas_weak is called for an AtomicCasWeak");
        };
        let site = std::ptr::from_ref(st) as usize;
        let e = atomic_operand(self.eval_expr(expected)?);
        let d = atomic_operand(self.eval_expr(desired)?);
        self.set_site(*order, *scope);
        let may_fail = !self.weak_failed.contains(&site);
        let (prev, outcome) = self.atomic_cas(place, e, d, may_fail, Some(*failure))?;
        self.finish_weak_cas(site, *stored, outcome);
        Ok(prev)
    }

    /// Records the outcome of a weak compare-and-swap: a spurious failure is remembered per site, and the `stored` flag local is set.
    fn finish_weak_cas(&mut self, site: usize, stored: u32, outcome: Cas) {
        if outcome == Cas::Spurious {
            self.weak_failed.push(site);
        }
        self.locals[stored as usize] = Some(Val::Int(i128::from(outcome == Cas::Stored)));
    }

    fn exec_atomic(&mut self, st: &Stmt) -> Result<(), KernelTrap> {
        let (prev, old) = match st {
            Stmt::AtomicRmw {
                op,
                place,
                value,
                old,
                order,
                scope,
            } => (
                self.exec_atomic_rmw(*op, place, value, (*order, *scope))?,
                old,
            ),
            Stmt::AtomicCas {
                place,
                expected,
                desired,
                old,
                order,
                scope,
            } => {
                let e = atomic_operand(self.eval_expr(expected)?);
                let d = atomic_operand(self.eval_expr(desired)?);
                self.set_site(*order, *scope);
                (self.atomic_cas(place, e, d, false, None)?.0, old)
            }
            Stmt::AtomicCasWeak { old, .. } => (self.exec_cas_weak(st)?, old),
            _ => unreachable!("exec_atomic is called for atomic statements only"),
        };
        if let Some(local) = old {
            self.locals[*local as usize] = Some(atomic_old(prev));
        }
        Ok(())
    }

    /// The three bounds are read once, before the first pass; the counter is a local the body
    /// can read but not assign (the checker forbids it). A counter that would leave its type's
    /// range ends the loop.
    fn exec_for(
        &mut self,
        local: u32,
        bounds: [&ScalarExpr; 3],
        body: &Block,
    ) -> Result<Flow, KernelTrap> {
        let Ty::Scalar(t) = self.local_tys[local as usize] else {
            return Err(KernelTrap::Unsupported("packed loop counter"));
        };
        let (lo, hi) = types::int_range(t).ok_or(KernelTrap::Unsupported("float loop counter"))?;
        let start = self.eval_int(bounds[0], t)?;
        let end = self.eval_int(bounds[1], t)?;
        let step = self.eval_int(bounds[2], t)?;
        if step == 0 {
            return Err(KernelTrap::ZeroStep);
        }
        let mut i = start;
        while if step > 0 { i < end } else { i > end } {
            self.tick()?;
            self.locals[local as usize] = Some(int_val(i, t));
            match self.exec_block(body)? {
                Flow::Break => break,
                Flow::Return => return Ok(Flow::Return),
                Flow::Next | Flow::Continue => {}
            }
            i += step;
            if i < lo || i > hi {
                break;
            }
        }
        Ok(Flow::Next)
    }

    pub(super) fn truthy(&self, cond: &ScalarExpr) -> Result<bool, KernelTrap> {
        if self.is_f128(cond) {
            return self.f128_taken(cond);
        }
        Ok(match self.eval_expr(cond)? {
            Val::Raw(b, dt) if types::int_range(dt).is_some() => raw_to_i128(b, dt) != 0,
            // a float condition is rounded to its own type, whatever the compute type
            v => {
                use ElementKind::{Bf16, F16, F32, F32Strict, F64};
                let at = match types::infer_ty_in(cond, self.k.compute, &self.local_tys) {
                    Ok(Ty::Scalar(t @ (F16 | Bf16 | F32 | F32Strict | F64))) => t,
                    _ => self.k.compute,
                };
                super::round_to_compute(v.f64(), at) != 0.0
            }
        })
    }

    /// A `Select` condition that is not a comparison: an integer by its own value; any other scalar (a float, a `Bool`, a
    /// `B1` bit) by [`Self::truthy`], as an `If` tests it.
    pub(super) fn value_taken(&self, c: &ScalarExpr) -> Result<bool, KernelTrap> {
        match types::infer_ty_in(c, self.k.compute, &self.local_tys) {
            Ok(Ty::Scalar(t)) if types::is_subbyte_int(t) || types::int_range(t).is_some() => {
                Ok(self.eval_operand_int(c)? != 0)
            }
            _ => self.truthy(c),
        }
    }

    // ---- places -------------------------------------------------------------------------

    /// The element offset of `place` through the buffer's view, bounds-checked against its shape.
    pub(super) fn offset(&mut self, place: &Place) -> Result<(usize, usize), KernelTrap> {
        let (buffer, coords, device) = match place {
            Place::Logical { buffer, coords } => (buffer, coords, None),
            Place::Peer {
                buffer,
                device,
                coords,
            } => (buffer, coords, Some(device)),
            _ => return Err(KernelTrap::Unsupported("Place::Alloc (U3 row 4 PR 2)")),
        };
        let mut cs = Vec::with_capacity(coords.len());
        for c in coords {
            let Ty::Scalar(t) = types::infer_ty_in(c, self.k.compute, &self.local_tys)
                .map_err(|_| KernelTrap::Unsupported("coordinate type"))?
            else {
                return Err(KernelTrap::Unsupported("packed coordinate"));
            };
            cs.push(self.eval_int(c, t)?);
        }
        let mut root = self.root(*buffer);
        if root >= ALLOC_BIND {
            // the element forms of an allocation-bound parameter are handled before this; nothing else spells it
            return Err(KernelTrap::Unsupported(
                "this access through a buffer parameter bound to an allocation",
            ));
        }
        if let Some(d) = device {
            root = self.peer_root(root, d)?;
        }
        let KernelArg::Buffer(tb) = &self.args[root] else {
            return Err(KernelTrap::ArgMismatch(
                "a Place names a non-buffer argument",
            ));
        };
        let mut off = i128::from(tb.base_offset);
        for (d, &c) in cs.iter().enumerate() {
            if c < 0 || c >= i128::from(tb.shape[d]) {
                return Err(KernelTrap::OutOfBounds { buffer: *buffer });
            }
            off += c * i128::from(tb.strides[d]);
        }
        let off = usize::try_from(off).map_err(|_| KernelTrap::OutOfBounds { buffer: *buffer })?;
        Ok((root, off))
    }

    pub(super) fn load(&mut self, place: &Place) -> Result<Val, KernelTrap> {
        if let Place::Ptr { local, offset } = place {
            let at = self.ptr_place(*local, offset, false)?;
            return self.load(&at);
        }
        if let Place::PtrBytes {
            local,
            byte_offset,
            elem,
        } = place
        {
            let at = self.ptr_bytes_place(*local, byte_offset, *elem)?;
            return self.load(&at);
        }
        if let Some(at) = self.bound_raw(place) {
            return self.alloc_raw_load(&at);
        }
        if matches!(place, Place::Raw { .. }) {
            return self.raw_load(place);
        }
        if matches!(place, Place::AllocRaw { .. }) {
            return self.alloc_raw_load(place);
        }
        if let Place::Alloc { alloc, index } = place {
            return self.alloc_load(*alloc, index);
        }
        if let Place::ClusterPeer {
            alloc,
            block,
            index,
        } = place
        {
            return self.on_peer(block, |m| m.alloc_load(*alloc, index));
        }
        if let Some((alloc, index)) = self.alloc_bound(place) {
            return self.alloc_load(alloc, index);
        }
        let (b, off) = self.offset(place)?;
        self.note_global(b, off, AccessKind::Read)?;
        let KernelArg::Buffer(tb) = &self.args[b] else {
            unreachable!("offset() returned a buffer");
        };
        Ok(load_val(&tb.bytes, off, tb.dtype))
    }

    /// An atomic read-modify-write of a global integer element: logged as an atomic access (it
    /// races only with a plain access), the combine computed at the element type and wrapped.
    /// Returns the value the element held before.
    fn atomic_rmw(&mut self, op: AtomicOp, place: &Place, v: Val) -> Result<Val, KernelTrap> {
        match v {
            Val::Raw(bits, vdt) => {
                self.atomic_step(place, &|before, dt| atomic_apply(op, dt, before, bits, vdt))
            }
            // a computed float is not yet bits: it is rounded to the element it combines with
            Val::Float(f) => self.atomic_step(place, &|before, dt| {
                if types::int_range(dt).is_some() {
                    return Err(KernelTrap::Unsupported(
                        "a float operand of an integer atomic",
                    ));
                }
                atomic_apply(op, dt, before, super::encode_float(f, dt), dt)
            }),
            _ => Err(KernelTrap::Unsupported(
                "an atomic operand that is not a number",
            )),
        }
    }

    /// A two-lane atomic (ROADMAP U12b): one indivisible step on `lanes` consecutive elements aligned to the pair, each
    /// lane combined and rounded on its own. Returns the lanes held before, as a packed word (lane 0 least significant).
    fn packed_atomic(
        &mut self,
        op: AtomicOp,
        place: &Place,
        (elem, lanes): (ElementKind, u8),
        word: u128,
    ) -> Result<Val, KernelTrap> {
        let width = types::typed_bits(elem).ok_or(KernelTrap::Unsupported(
            "a packed atomic of an untyped lane",
        ))?;
        // `multimem.red`: every device's pair, all of them checked before any is written
        let targets = if matches!(place, Place::Multicast { .. }) {
            let mut all = Vec::new();
            for (b, at) in self.multicast_targets(place)? {
                self.check_pair((Ok(b), at), lanes)?;
                all.push((Ok(b), at));
            }
            all
        } else {
            vec![self.packed_target(place, lanes)?]
        };
        let mask = (1u128 << width) - 1;
        let mut first = None;
        for (target, at) in targets {
            let mut old = 0u128;
            for j in 0..usize::from(lanes) {
                let shift = j as u32 * width;
                let new = (word >> shift) & mask;
                let step = |before, dt| atomic_apply(op, dt, before, new, elem);
                let before = self.packed_lane(target, at + j, &step)?;
                old |= (Self::element_bits(before, elem)? & mask) << shift;
            }
            first.get_or_insert(Val::Raw(old, elem));
        }
        first.ok_or(KernelTrap::Unsupported("a multicast place on no device"))
    }

    /// The first element of a two-lane atomic, aligned to `lanes` and in bounds: `Err(alloc)` of an allocation,
    /// `Ok(buffer)` of a global buffer.
    fn packed_target(
        &mut self,
        place: &Place,
        lanes: u8,
    ) -> Result<(Result<usize, u32>, usize), KernelTrap> {
        let bound = match place {
            Place::Alloc { alloc, index } => Some((*alloc, index)),
            _ => self.alloc_bound(place),
        };
        let (target, at) = match bound {
            Some((alloc, index)) => {
                self.require_flat(alloc)?;
                (Err(alloc), self.alloc_index(alloc, index)?)
            }
            None => {
                let (b, off) = self.offset(place)?;
                (Ok(b), off)
            }
        };
        self.check_pair((target, at), lanes)?;
        Ok((target, at))
    }

    /// A packed atomic's first element `at` is aligned to `lanes`, and a global buffer holds all of them.
    fn check_pair(
        &self,
        (target, at): (Result<usize, u32>, usize),
        lanes: u8,
    ) -> Result<(), KernelTrap> {
        if at % usize::from(lanes) != 0 {
            return Err(KernelTrap::UnalignedVectorAccess { lanes });
        }
        if let Ok(b) = target {
            let KernelArg::Buffer(tb) = &self.args[b] else {
                unreachable!("offset() returned a buffer");
            };
            if at + usize::from(lanes) > tb.bytes.len() * 8 / types::elem_bits(tb.dtype) {
                return Err(KernelTrap::OutOfBounds { buffer: b as u32 });
            }
        }
        Ok(())
    }

    /// The atomic step of one lane at element `at`, returning the element held before.
    fn packed_lane(
        &mut self,
        target: Result<usize, u32>,
        at: usize,
        step: &dyn Fn(u128, ElementKind) -> Result<Val, KernelTrap>,
    ) -> Result<Val, KernelTrap> {
        match target {
            Err(alloc) => {
                let i = ScalarExpr::ConstInt(at as i128, ElementKind::I64);
                self.alloc_atomic(alloc, &i, step)
            }
            Ok(b) => {
                self.note_global(b, at, AccessKind::Atomic)?;
                let KernelArg::Buffer(tb) = &mut self.args[b] else {
                    unreachable!("offset() returned a buffer");
                };
                let before = read_elem(&tb.bytes, at, tb.dtype);
                store_val(step(before, tb.dtype)?, tb.dtype, &mut tb.bytes, at);
                Ok(Val::Raw(before, tb.dtype))
            }
        }
    }

    /// A multi-element access of an allocation takes consecutive elements, which a layout does not keep together.
    fn require_flat(&self, alloc: u32) -> Result<(), KernelTrap> {
        let decl = &self.alloc_k.allocs[alloc as usize];
        if decl.layout.is_some() || decl.dyn_layout.is_some() {
            return Err(KernelTrap::Unsupported(
                "a vector access of a laid-out allocation",
            ));
        }
        Ok(())
    }

    /// Compare-and-exchange: the element becomes `desired` if it equals `expected` (both read at the
    /// element's integer type), and the value found comes back either way. With `may_fail` a match is left
    /// unchanged (a weak compare-exchange's spurious failure). With `failure`, an exchange that does not store takes
    /// that order's acquire effect instead of the statement's.
    fn atomic_cas(
        &mut self,
        place: &Place,
        expected: Val,
        desired: Val,
        may_fail: bool,
        failure: Option<crate::kernel::MemoryOrder>,
    ) -> Result<(Val, Cas), KernelTrap> {
        let (Val::Raw(e, edt), Val::Raw(d, ddt)) = (expected, desired) else {
            return Err(KernelTrap::Unsupported("a non-integer AtomicCas operand"));
        };
        let outcome = std::cell::Cell::new(Cas::Mismatch);
        self.hold_releases();
        if failure.is_some() {
            self.defer_atomic();
        }
        let prev = self.atomic_step(place, &|before, dt| {
            // a 128-bit element compares its whole pattern; a narrower one its value
            let same = if types::is_wide_int(dt) {
                before == e
            } else {
                raw_to_i128(before, dt) == raw_to_i128(e, edt)
            };
            outcome.set(match (same, may_fail) {
                (false, _) => Cas::Mismatch,
                (true, true) => Cas::Spurious,
                (true, false) => Cas::Stored,
            });
            Ok(if outcome.get() == Cas::Stored {
                Val::Raw(d, ddt)
            } else {
                Val::Raw(before, dt)
            })
        })?;
        if let Some(failure) = failure {
            let order = self.ctx.as_ref().map_or(failure, |c| c.site.0);
            self.settle_atomic(if outcome.get() == Cas::Stored {
                order
            } else {
                failure
            });
        }
        self.settle_releases(outcome.get() == Cas::Stored);
        Ok((prev, outcome.get()))
    }

    /// One indivisible step on an element of a global buffer or a `Shared` allocation: logged as an
    /// atomic access, `step` maps the raw value before (and the element type) to the value after.
    /// Returns the value before.
    fn atomic_step(
        &mut self,
        place: &Place,
        step: &dyn Fn(u128, ElementKind) -> Result<Val, KernelTrap>,
    ) -> Result<Val, KernelTrap> {
        if let Place::Alloc { alloc, index } = place {
            return self.alloc_atomic(*alloc, index, step);
        }
        if matches!(place, Place::Raw { .. }) {
            if self.bound_raw(place).is_some() {
                return Err(KernelTrap::Unsupported(
                    "a Raw atomic through a buffer parameter bound to an allocation",
                ));
            }
            return self.raw_atomic(place, step);
        }
        if let Place::ClusterPeer {
            alloc,
            block,
            index,
        } = place
        {
            return self.on_peer(block, |m| m.alloc_atomic(*alloc, index, step));
        }
        if matches!(place, Place::Multicast { .. }) {
            return self.multicast_atomic(place, step);
        }
        if let Some((alloc, index)) = self.alloc_bound(place) {
            return self.alloc_atomic(alloc, index, step);
        }
        let (b, off) = self.offset(place)?;
        self.note_global(b, off, AccessKind::Atomic)?;
        let KernelArg::Buffer(tb) = &mut self.args[b] else {
            unreachable!("offset() returned a buffer");
        };
        let dt = tb.dtype;
        let before = read_elem(&tb.bytes, off, dt);
        let r = step(before, dt)?;
        store_val(r, dt, &mut tb.bytes, off);
        Ok(Val::Raw(before, dt))
    }

    /// `multimem.red`: the step applied to every device's copy, each logged as an atomic access. The value before on
    /// the first device comes back (the checker admits no `old`, so nothing reads it).
    fn multicast_atomic(
        &mut self,
        place: &Place,
        step: &dyn Fn(u128, ElementKind) -> Result<Val, KernelTrap>,
    ) -> Result<Val, KernelTrap> {
        let mut first = None;
        for (b, off) in self.multicast_targets(place)? {
            self.note_global(b, off, AccessKind::Atomic)?;
            let KernelArg::Buffer(tb) = &mut self.args[b] else {
                unreachable!("multicast_targets returned a buffer");
            };
            let dt = tb.dtype;
            let before = read_elem(&tb.bytes, off, dt);
            let r = step(before, dt)?;
            store_val(r, dt, &mut tb.bytes, off);
            first.get_or_insert(Val::Raw(before, dt));
        }
        first.ok_or(KernelTrap::Unsupported("a multicast place on no device"))
    }

    /// `multimem.ld_reduce`: the reduction by `op` of every device's copy of the element, each read logged as an atomic
    /// access (it races with a plain write only, and an `Acquire` site takes in a `System` release).
    fn multicast_load_reduce(&mut self, op: AtomicOp, place: &Place) -> Result<Val, KernelTrap> {
        let mut seen = Vec::new();
        for (b, off) in self.multicast_targets(place)? {
            self.note_global(b, off, AccessKind::Atomic)?;
            let KernelArg::Buffer(tb) = &self.args[b] else {
                unreachable!("multicast_targets returned a buffer");
            };
            seen.push(read_elem(&tb.bytes, off, tb.dtype));
        }
        let KernelArg::Buffer(tb) = &self.args[self.root(match place {
            Place::Multicast { buffer, .. } => *buffer,
            _ => unreachable!("multicast_targets accepted a multicast place"),
        })] else {
            unreachable!("multicast_targets returned a buffer");
        };
        reduce_devices(op, tb.dtype, &seen)
    }

    pub(super) fn store(&mut self, place: &Place, v: Val) -> Result<(), KernelTrap> {
        if let Place::Ptr { local, offset } = place {
            let at = self.ptr_place(*local, offset, true)?;
            return self.store(&at, v);
        }
        if let Some(at) = self.bound_raw(place) {
            return self.alloc_raw_store(&at, v);
        }
        if matches!(place, Place::Raw { .. }) {
            return self.raw_store(place, v);
        }
        if matches!(place, Place::AllocRaw { .. }) {
            return self.alloc_raw_store(place, v);
        }
        if let Place::Alloc { alloc, index } = place {
            // a generic store: the elements a `wgmma` is still reading are not writable (ROADMAP U51)
            let i = self.alloc_index(*alloc, index)?;
            self.require_not_in_flight(*alloc, i)?;
            return self.alloc_store(*alloc, index, v);
        }
        if matches!(place, Place::Multicast { .. }) {
            // `multimem.st`: the value lands in every device's copy, each a write for the race detector
            for (b, off) in self.multicast_targets(place)? {
                self.note_global(b, off, AccessKind::Write)?;
                let KernelArg::Buffer(tb) = &mut self.args[b] else {
                    unreachable!("multicast_targets returned a buffer");
                };
                let dt = tb.dtype;
                store_val(v, dt, &mut tb.bytes, off);
            }
            return Ok(());
        }
        if let Place::ClusterPeer {
            alloc,
            block,
            index,
        } = place
        {
            return self.on_peer(block, |m| m.alloc_store(*alloc, index, v));
        }
        if let Some((alloc, index)) = self.alloc_bound(place) {
            return self.alloc_store(alloc, index, v);
        }
        self.global_store(place, v)
    }

    /// A store to a global buffer element: noted for the race detector (a store of the bytes the element already holds is a
    /// benign race when the launch allows it), then written.
    fn global_store(&mut self, place: &Place, v: Val) -> Result<(), KernelTrap> {
        let (b, off) = self.offset(place)?;
        // whether this store writes the bytes the element already holds (a benign race when the launch allows it)
        let same = match &self.args[b] {
            KernelArg::Buffer(tb) if types::elem_bits(tb.dtype) % 8 == 0 => {
                let esz = types::elem_size(tb.dtype);
                let mut tmp = [0u8; 32];
                store_val(v, tb.dtype, &mut tmp, 0);
                tb.bytes.get(off * esz..(off + 1) * esz) == Some(&tmp[..esz])
            }
            _ => false,
        };
        self.note_global_write(b, off, AccessKind::Write, same)?;
        let KernelArg::Buffer(tb) = &mut self.args[b] else {
            unreachable!("offset() returned a buffer");
        };
        let dt = tb.dtype;
        store_val(v, dt, &mut tb.bytes, off);
        Ok(())
    }

    // ---- expressions --------------------------------------------------------------------

    /// `v` as local `local` holds it: a floating local of a narrower type than `f64` stores the value rounded to that type, as the
    /// serial C does for a `float` variable (an expression is evaluated at `f64` and rounded once per statement, not once per kernel).
    fn settle(&self, local: u32, v: Val) -> Val {
        match (v, self.local_tys[local as usize]) {
            (Val::Float(f), Ty::Scalar(t)) => Val::Float(super::round_to_compute(f, t)),
            _ => v,
        }
    }

    pub(super) fn local_val(&self, i: u32) -> Val {
        self.locals[i as usize].expect("check_kernel guarantees a local is set before it is read")
    }

    pub(super) fn eval_expr(&self, e: &ScalarExpr) -> Result<Val, KernelTrap> {
        match types::infer_ty_in(e, self.k.compute, &self.local_tys)
            .map_err(|_| KernelTrap::Unsupported("ill-typed expression"))?
        {
            Ty::Packed(..) => Err(KernelTrap::Unsupported("packed value")),
            // a binary128 value (`F128`, ROADMAP E3) is computed by the soft binary128, never in `f64`; a `Cast` out of one is too
            Ty::Scalar(ElementKind::F128) => self.eval_f128(e),
            Ty::Scalar(_) if self.is_f128_source_cast(e) => self.f128_cast_out(e),
            Ty::Scalar(t) if types::is_subbyte_int(t) => {
                Ok(Val::Raw((self.eval_subbyte(e, t)? as u128) & 0xf, t))
            }
            // a wide integer (`I128`, `U128`, `I256`, `U256`, ROADMAP E2) is computed on its 256-bit pattern, never on `i128`
            Ty::Scalar(t) if crate::wide_int::wide_int_bits(t).is_some() => self.eval_wide(e, t),
            // a float-to-integer `Cast` (round, saturate, NaN to 0) is a float node producing an integer: the node-by-node
            // evaluation reads the operand at its own type and the oracle's cast does the conversion
            Ty::Scalar(t) if types::int_range(t).is_some() && self.is_float_to_int_cast(e) => {
                self.eval_mixed(e)
            }
            // an integer `Bitcast` of a float (`__float_as_int`): the bits of the operand, read as the integer type
            Ty::Scalar(t) if types::int_range(t).is_some() && self.is_float_bitcast(e) => {
                match self.eval_mixed(e)? {
                    Val::Raw(bits, _) => Ok(int_val(wrap(t, bits as i128), t)),
                    other => Ok(other),
                }
            }
            Ty::Scalar(t) if types::int_range(t).is_some() => Ok(int_val(self.eval_int(e, t)?, t)),
            Ty::Scalar(t) => Ok(match self.eval_float(e, t)? {
                // a comparison of integers is typed as the compute type: its 0/1 is a value of that float type
                Val::Int(i) if matches!(e, ScalarExpr::Binary(op, ..) if op.is_cmp()) => {
                    Val::Float(i as f64)
                }
                v => v,
            }),
        }
    }

    /// The lane type and count of `e`, when it is a packed value.
    fn packed_ty_of(&self, e: &ScalarExpr) -> Option<(ElementKind, u8)> {
        match types::infer_ty_in(e, self.k.compute, &self.local_tys) {
            Ok(Ty::Packed(elem, lanes)) => Some((elem, lanes)),
            _ => None,
        }
    }

    /// Whether `e` is a `Bitcast` whose operand is a float (the integer evaluator cannot read one).
    fn is_float_bitcast(&self, e: &ScalarExpr) -> bool {
        let ScalarExpr::Bitcast(x, _) = e else {
            return false;
        };
        matches!(
            types::infer_ty_in(x, self.k.compute, &self.local_tys),
            Ok(Ty::Scalar(from)) if types::is_cast_float_endpoint(from)
        )
    }

    /// Whether `e` is a `Cast` whose operand is a float (a value the integer evaluator cannot read).
    fn is_float_to_int_cast(&self, e: &ScalarExpr) -> bool {
        let ScalarExpr::Cast(x, _) = e else {
            return false;
        };
        matches!(
            types::infer_ty_in(x, self.k.compute, &self.local_tys),
            Ok(Ty::Scalar(from)) if types::is_cast_float_endpoint(from)
        )
    }

    /// An integer expression at type `t`. `Div` is the total definition of
    /// `docs/int-div-shift-semantics.md` (PM ruling 2026-10-31): a zero divisor gives the dividend, and
    /// so does `MIN / -1`; shifts read the count as unsigned bits, modulo the promoted width; a
    /// comparison yields the compute type's 1 or 0; a cast is an integer-to-integer wrap.
    pub(super) fn eval_int(&self, e: &ScalarExpr, t: ElementKind) -> Result<i128, KernelTrap> {
        let two = |a: &ScalarExpr, b: &ScalarExpr| -> Result<(i128, i128), KernelTrap> {
            Ok((self.eval_int(a, t)?, self.eval_int(b, t)?))
        };
        Ok(match e {
            ScalarExpr::ConstInt(v, _) => wrap(t, *v),
            ScalarExpr::Local(i) => self.int_local(*i)?,
            // an integer lane of a packed local, of a `Pack`, or of a lane-wise operator over them (ROADMAP U15)
            ScalarExpr::Extract(x, lane)
                if matches!(**x, ScalarExpr::BitcastPacked(..))
                    || types::lane_of(&self.expand_packed_locals(x)?, *lane).is_ok() =>
            {
                match self.eval_mixed(e)? {
                    Val::Raw(b, dt) => raw_to_i128(b, dt),
                    _ => Err(KernelTrap::Unsupported(
                        "a packed lane that is not integer bits",
                    ))?,
                }
            }
            ScalarExpr::Exec(id) => wrap(t, self.exec_val(*id)?),
            // an F128 source: rounded under the mode, saturated into the integer range, a NaN to 0 (`kernel_f128`)
            ScalarExpr::Cast(x, spec) if self.is_f128(x) => self.f128_cast_to_int(x, spec)?,
            // a wide source: the conversion is `wide_ops::wide_cast` (wrap or clamp), the result a narrow integer
            ScalarExpr::Cast(x, spec) if self.wide_ty_of(x).is_some() => {
                let from = self.wide_ty_of(x).expect("guarded");
                let w = as_wide(self.eval_expr(x)?, from);
                match wide_cast(w, from, spec.to, spec.sat) {
                    Val::Raw(b, dt) => raw_to_i128(b, dt),
                    _ => Err(KernelTrap::Unsupported("a wide cast to a non-integer"))?,
                }
            }
            ScalarExpr::Cast(x, spec) if spec.to == t && spec.sat == Saturation::Wrap => {
                wrap(t, self.eval_operand_int(x)?)
            }
            // a float-to-integer `Cast` inside integer arithmetic (`i + (int)x`): the same node-by-node conversion as at the top
            ScalarExpr::Cast(..) if self.is_float_to_int_cast(e) => match self.eval_mixed(e)? {
                Val::Raw(bits, dt) => raw_to_i128(bits, dt),
                Val::Int(i) => i,
                _ => Err(KernelTrap::Unsupported(
                    "a float-to-integer cast that is not an integer",
                ))?,
            },
            // a float read as bits inside integer arithmetic (`bits(half) << 16`)
            ScalarExpr::Bitcast(..) if self.is_float_bitcast(e) => match self.eval_mixed(e)? {
                Val::Raw(bits, _) => wrap(t, bits as i128),
                Val::Int(i) => wrap(t, i),
                _ => Err(KernelTrap::Unsupported("a float bitcast that is not bits"))?,
            },
            // a packed value read as one integer (`float4e2m1x2` as a byte): its lanes, lane 0 least significant
            ScalarExpr::Bitcast(x, _) if self.packed_ty_of(x).is_some() => {
                let packed = self.packed_ty_of(x).expect("guarded");
                wrap(t, self.packed_word(x, packed)? as i128)
            }
            ScalarExpr::Add(a, b) => {
                let (x, y) = two(a, b)?;
                wrap(t, x + y)
            }
            ScalarExpr::Sub(a, b) => {
                let (x, y) = two(a, b)?;
                wrap(t, x - y)
            }
            ScalarExpr::Mul(a, b) => {
                let (x, y) = two(a, b)?;
                // the product of two 64-bit values can exceed i128; the low bits are all `wrap` keeps
                wrap(t, x.wrapping_mul(y))
            }
            ScalarExpr::Div(a, b) => {
                let (x, y) = two(a, b)?;
                int_div(t, x, y)
            }
            ScalarExpr::Binary(op, a, b) if is_int_binary(*op) => {
                let (x, y) = two(a, b)?;
                int_binary(t, *op, x, y)
            }
            ScalarExpr::Binary(op, a, b) if op.is_cmp() => self.eval_cmp(*op, a, b)?,
            ScalarExpr::Select(c, a, b) => self.eval_int_select(c, a, b, t)?,
            // an integer bit operation reads its operand at the result's own type (the typing rule: same type)
            ScalarExpr::Unary(op, x) if op.is_bit_op() => int_bit_op(*op, t, self.eval_int(x, t)?),
            ScalarExpr::IntOp3(op, a, b, c) => {
                // each operand is read at its own type (`U32` or `I32`) and taken as its 32-bit pattern
                let word = |x| {
                    self.eval_operand_int(x)
                        .map(|v| (v as u128 & 0xFFFF_FFFF) as u32)
                };
                i128::from(super::int_op3::apply(*op, word(a)?, word(b)?, word(c)?))
            }
            _ => Err(KernelTrap::Unsupported(
                "integer expression outside the v0 subset",
            ))?,
        })
    }

    /// An integer `Select`: the integer condition tested `!= 0`, then ONE arm evaluated at `t` (the
    /// other is not, as in the float path). This is what an integer `Rem` composes from.
    fn eval_int_select(
        &self,
        c: &ScalarExpr,
        a: &ScalarExpr,
        b: &ScalarExpr,
        t: ElementKind,
    ) -> Result<i128, KernelTrap> {
        // A comparison is the condition most `Select`s have, and its inferred type is the compute type (`1.0`/`0.0` in an `f32`
        // kernel), not an integer: evaluate it as the comparison it is, over its own operands' integer types.
        let taken = match c {
            ScalarExpr::Binary(op, x, y) if op.is_cmp() => self.eval_cmp(*op, x, y)? != 0,
            _ if self.wide_ty_of(c).is_some() => !self.wide_operand(c)?.0.is_zero(),
            _ => self.value_taken(c)?,
        };
        let arm = if taken { a } else { b };
        self.eval_int(arm, t)
    }

    /// An integer local read inside an integer expression.
    fn int_local(&self, i: u32) -> Result<i128, KernelTrap> {
        match self.local_val(i) {
            Val::Raw(b, dt) => Ok(raw_to_i128(b, dt)),
            _ => Err(KernelTrap::Unsupported(
                "non-integer local in an integer expression",
            )),
        }
    }

    /// A comparison inside an integer expression: `1` or `0`. Float operands compare as they do anywhere else.
    fn eval_cmp(&self, op: BinaryOp, a: &ScalarExpr, b: &ScalarExpr) -> Result<i128, KernelTrap> {
        if self.is_f128(a) {
            return Ok(i128::from(self.f128_cmp(op, a, b)?));
        }
        if self.wide_ty_of(a).is_some() {
            let ((x, t), (y, _)) = (self.wide_operand(a)?, self.wide_operand(b)?);
            return Ok(i128::from(wide_compare(op, x, y, t).expect("a comparison")));
        }
        let a_ty = types::infer_ty_in(a, self.k.compute, &self.local_tys);
        if matches!(a_ty, Ok(Ty::Scalar(t)) if !types::is_subbyte_int(t) && types::int_range(t).is_none())
        {
            let e = ScalarExpr::Binary(op, Box::new(a.clone()), Box::new(b.clone()));
            return Ok(i128::from(
                self.eval_float(&e, self.k.compute)?.f64() != 0.0,
            ));
        }
        let (x, y) = (self.eval_operand_int(a)?, self.eval_operand_int(b)?);
        Ok(i128::from(match op {
            BinaryOp::CmpEq => x == y,
            BinaryOp::CmpNe => x != y,
            BinaryOp::CmpLt => x < y,
            BinaryOp::CmpLe => x <= y,
            BinaryOp::CmpGt => x > y,
            _ => x >= y,
        }))
    }

    /// The wide integer dtype of `e`, or `None` when `e` is any other type.
    fn wide_ty_of(&self, e: &ScalarExpr) -> Option<ElementKind> {
        match types::infer_ty_in(e, self.k.compute, &self.local_tys) {
            Ok(Ty::Scalar(t)) if crate::wide_int::wide_int_bits(t).is_some() => Some(t),
            _ => None,
        }
    }

    /// `e`, a wide integer expression, as its 256-bit pattern and dtype.
    fn wide_operand(&self, e: &ScalarExpr) -> Result<(W256, ElementKind), KernelTrap> {
        let t = self.wide_ty_of(e).ok_or(KernelTrap::Unsupported(
            "comparison of mixed wide and other operands",
        ))?;
        Ok((as_wide(self.eval_expr(e)?, t), t))
    }

    /// An operand of a wide operation, brought to the wide type `t` (a narrow integer operand is sign- or zero-extended;
    /// the type checker admits only operands of one type, so this is the identity for every checked kernel).
    fn wide_at(&self, e: &ScalarExpr, t: ElementKind) -> Result<W256, KernelTrap> {
        Ok(as_wide(self.eval_expr(e)?, t))
    }

    /// Whether the condition `c` of a `Select` over wide arms is taken (`!= 0`): a comparison by its operands' type, a wide value by
    /// its pattern, any other integer by value.
    fn wide_taken(&self, c: &ScalarExpr) -> Result<bool, KernelTrap> {
        Ok(match c {
            ScalarExpr::Binary(op, x, y) if op.is_cmp() => self.eval_cmp(*op, x, y)? != 0,
            _ if self.wide_ty_of(c).is_some() => !self.wide_operand(c)?.0.is_zero(),
            other => self.value_taken(other)?,
        })
    }

    /// A `Cast` whose result is a wide integer: the operand is a wide pattern or a narrow integer extended from `i128`.
    fn wide_cast_node(&self, x: &ScalarExpr, spec: &CastSpec) -> Result<Val, KernelTrap> {
        let (src, from) = match self.wide_ty_of(x) {
            Some(from) => (as_wide(self.eval_expr(x)?, from), from),
            None => match types::infer_ty_in(x, self.k.compute, &self.local_tys) {
                Ok(Ty::Scalar(from)) if types::int_range(from).is_some() => {
                    (W256::from_i128(self.eval_int(x, from)?), from)
                }
                _ => Err(KernelTrap::Unsupported(
                    "a cast into a wide integer from a non-integer",
                ))?,
            },
        };
        Ok(wide_cast(src, from, spec.to, spec.sat))
    }

    /// A wide integer expression at type `t`: wrapping arithmetic, the total `Div`, shifts modulo the width, ordering and
    /// bitwise operators, `Select`, and a `Cast` into the wide type (`wide_ops`). The value is the canonical pattern of `t`.
    fn eval_wide(&self, e: &ScalarExpr, t: ElementKind) -> Result<Val, KernelTrap> {
        let two = |a: &ScalarExpr, b: &ScalarExpr| -> Result<(W256, W256), KernelTrap> {
            Ok((self.wide_at(a, t)?, self.wide_at(b, t)?))
        };
        let w = match e {
            ScalarExpr::Local(i) => return Ok(self.local_val(*i)),
            ScalarExpr::ConstInt(v, _) => W256::from_i128(*v).wrap_to(t),
            ScalarExpr::Cast(x, spec) => return self.wide_cast_node(x, spec),
            ScalarExpr::Add(a, b) => {
                let (x, y) = two(a, b)?;
                wide_add(x, y, t)
            }
            ScalarExpr::Sub(a, b) => {
                let (x, y) = two(a, b)?;
                wide_sub(x, y, t)
            }
            ScalarExpr::Mul(a, b) => {
                let (x, y) = two(a, b)?;
                wide_mul(x, y, t)
            }
            ScalarExpr::Div(a, b) => {
                let (x, y) = two(a, b)?;
                wide_div(x, y, t)
            }
            ScalarExpr::Binary(op, a, b) if is_int_binary(*op) => {
                let (x, y) = two(a, b)?;
                wide_binary(*op, x, y, t)
            }
            ScalarExpr::Select(c, a, b) => {
                self.wide_at(if self.wide_taken(c)? { a } else { b }, t)?
            }
            _ => Err(KernelTrap::Unsupported(
                "wide integer expression outside the v0 subset",
            ))?,
        };
        Ok(Val::Wide(w, t))
    }

    /// A sub-byte integer expression (`I4`, `U4`, `I2`, `U2`): only a local, a constant or a narrowing `Cast` of an integer exists
    /// (a sub-byte value is read, widened and narrowed, never computed on). The value is in the type's range.
    fn eval_subbyte(&self, e: &ScalarExpr, t: ElementKind) -> Result<i128, KernelTrap> {
        let (lo, hi) = types::subbyte_range(t).expect("a sub-byte type");
        let wrap = |v: i128| (v - lo).rem_euclid(hi - lo + 1) + lo;
        match e {
            ScalarExpr::Local(i) => match self.local_val(*i) {
                Val::Raw(b, dt) => Ok(raw_to_i128(b, dt)),
                _ => Err(KernelTrap::Unsupported(
                    "a non-raw value in a sub-byte local",
                )),
            },
            ScalarExpr::ConstInt(v, _) => Ok(wrap(*v)),
            // a lane of a packed value is read as it is held (ROADMAP U15)
            ScalarExpr::Extract(x, i) => match self.packed_value_lane(x, *i)? {
                Val::Raw(b, dt) if dt == t => Ok(raw_to_i128(b, dt)),
                _ => Err(KernelTrap::Unsupported(
                    "a lane that is not a sub-byte value",
                )),
            },
            ScalarExpr::Cast(x, spec) if spec.to == t && spec.sat == Saturation::Wrap => {
                Ok(wrap(self.eval_operand_int(x)?))
            }
            _ => Err(KernelTrap::Unsupported(
                "arithmetic on a sub-byte value (widen it with a Cast first)",
            )),
        }
    }

    /// An integer operand evaluated at its own inferred type.
    pub(super) fn eval_operand_int(&self, e: &ScalarExpr) -> Result<i128, KernelTrap> {
        match types::infer_ty_in(e, self.k.compute, &self.local_tys) {
            Ok(Ty::Scalar(t)) if types::is_subbyte_int(t) => self.eval_subbyte(e, t),
            Ok(Ty::Scalar(t)) if types::int_range(t).is_some() => self.eval_int(e, t),
            _ => Err(KernelTrap::Unsupported(
                "comparison of a non-integer operand",
            )),
        }
    }

    /// A floating-point expression of type `t`.
    ///
    /// When `t` and every local it reads are the compute dtype, this is exactly what the oracle
    /// does to an `OpDef` body: rewrite `Local(i)` to `Input(slot)` and evaluate. Otherwise (an
    /// `f64` accumulator inside an `f32` kernel, a cast of an integer local) the oracle's
    /// compute-dtype machinery would round at the wrong width, so the expression is evaluated
    /// node by node, each node at the type of its operands ([`Self::eval_mixed`]).
    fn eval_float(&self, e: &ScalarExpr, t: ElementKind) -> Result<Val, KernelTrap> {
        // `Leniency::per_op_rounding` (U45) turns the one-rounding-per-statement fast path off: every node then rounds at its own type
        if t == self.k.compute && !self.per_op_rounding() && self.reads_only_compute_locals(e) {
            let mut slots: Vec<u32> = Vec::new();
            let rewritten = self.rewrite(e, &mut slots)?;
            let leaf = |s: u8| self.local_val(slots[usize::from(s)]);
            return Ok(self.run_oracle(&rewritten, self.k.compute, &leaf));
        }
        self.eval_mixed(e)
    }

    /// Whether this launch rounds every operation at its own type (`Leniency::per_op_rounding`, ROADMAP U45).
    fn per_op_rounding(&self) -> bool {
        self.ctx.as_ref().is_some_and(|c| c.block.per_op_rounding)
    }

    fn reads_only_compute_locals(&self, e: &ScalarExpr) -> bool {
        match e {
            ScalarExpr::Local(i) => self.local_tys[*i as usize] == Ty::Scalar(self.k.compute),
            // An execution id is a U32, never a compute-dtype local; its parent runs node by node.
            ScalarExpr::Exec(_) => false,
            // an integer value made inside a float kernel (a `Cast` to an integer) is computed by the integer rules
            _ if types::int_range(self.k.compute).is_none() && self.is_int_valued(e) => false,
            _ => types::operands(e)
                .into_iter()
                .all(|c| self.reads_only_compute_locals(c)),
        }
    }

    fn is_int_valued(&self, e: &ScalarExpr) -> bool {
        matches!(
            types::infer_ty_in(e, self.k.compute, &self.local_tys),
            Ok(Ty::Scalar(t)) if types::int_range(t).is_some()
        )
    }

    fn run_oracle(&self, e: &ScalarExpr, dtype: ElementKind, leaf: &dyn Fn(u8) -> Val) -> Val {
        let coord = |_d: u8| -> Val { unreachable!("check_kernel rejects Coord inside a kernel") };
        let ev = Eval {
            dtype,
            params: &[],
            leaf,
            reduced: &panic_reduced,
            coord: &coord,
        };
        if self.k.fast_math {
            return eval(&fast_math_reading(e, dtype, true), &ev);
        }
        // the module's f32 denormal mode Ftz flushes as an operation's own `ftz` does, with no approximation
        if self
            .module
            .is_some_and(|m| m.numerics.f32 == crate::kernel::DenormMode::Ftz)
        {
            return eval(&fast_math_reading(e, dtype, false), &ev);
        }
        eval(e, &ev)
    }

    /// A lane of a packed local (its bits hold the lanes, lane 0 least significant, as a `BitcastPacked` slices them), of a
    /// `BitcastPacked`, or of a `Pack` or lane-wise operator over `Pack`s and packed locals; `None` for any other operand.
    fn extract_lane(&self, x: &ScalarExpr, lane: u8) -> Result<Option<Val>, KernelTrap> {
        if let ScalarExpr::Local(p) = x {
            if let Ty::Packed(elem, lanes) = self.local_tys[*p as usize] {
                return self.packed_local_lane(*p, (elem, lanes), lane).map(Some);
            }
        }
        if matches!(*x, ScalarExpr::BitcastPacked(..)) {
            return self.packed_value_lane(x, lane).map(Some);
        }
        // a lane of a `Pack`, or of a lane-wise operator over `Pack`s and packed locals
        if let Ok(one) = types::lane_of(&self.expand_packed_locals(x)?, lane) {
            return self.eval_expr(&one).map(Some);
        }
        Ok(None)
    }

    /// Evaluate `e` one node at a time: children first (each by [`Self::eval_expr`], so a pure
    /// compute-dtype subtree still takes the fast path), then the node itself under the oracle,
    /// with the children's values as its leaves and the node's operand type as the evaluation
    /// dtype. So `Add` of two `f64` locals is rounded at `f64`, and a `Cast` of an `i32` local
    /// reads its operand as `i32`.
    fn eval_mixed(&self, e: &ScalarExpr) -> Result<Val, KernelTrap> {
        if let ScalarExpr::Extract(x, lane) = e {
            if let Some(v) = self.extract_lane(x, *lane)? {
                return Ok(v);
            }
        }
        match e {
            ScalarExpr::Local(i) => return Ok(self.local_val(*i)),
            ScalarExpr::Const(v) => return Ok(Val::Float(*v)),
            ScalarExpr::Qualified(..) => {
                return Err(KernelTrap::Unsupported(
                    "a Qualified node over a mixed-type operand",
                ));
            }
            _ => {}
        }
        let kids = types::operands(e);
        if kids.is_empty() {
            return Err(KernelTrap::Unsupported(
                "a leaf with no mixed-type evaluation",
            ));
        }
        let (mut vals, tys) = self.eval_scalar_operands(&kids)?;
        // a `Select` takes its condition as an `If` does, at the condition's own type
        if matches!(e, ScalarExpr::Select(..)) {
            vals[0] = Val::Float(f64::from(u8::from(self.value_taken(kids[0])?)));
        }
        // The dtype the node runs at: its operands' (a `Select`'s arms are operands 1 and 2).
        let dtype = if matches!(e, ScalarExpr::Select(..)) {
            tys[1]
        } else {
            tys[0]
        };
        let mut next = 0u8;
        let node = map_children(e, &mut |_| {
            let slot = next;
            next += 1;
            Ok::<_, KernelTrap>(ScalarExpr::Input(slot))
        })?;
        let leaf = |s: u8| vals[usize::from(s)];
        let v = self.run_oracle(&node, dtype, &leaf);
        // per-operation rounding (U45): the node's own result is rounded to its own float type before its parent reads it
        Ok(self.round_node(e, v))
    }

    /// The values and scalar types of a node's operands; a packed or ill-typed operand is unsupported here.
    fn eval_scalar_operands(
        &self,
        kids: &[&ScalarExpr],
    ) -> Result<(Vec<Val>, Vec<ElementKind>), KernelTrap> {
        let mut vals = Vec::with_capacity(kids.len());
        let mut tys = Vec::with_capacity(kids.len());
        for k in kids {
            let ty = types::infer_ty_in(k, self.k.compute, &self.local_tys)
                .map_err(|_| KernelTrap::Unsupported("ill-typed operand"))?;
            let Ty::Scalar(t) = ty else {
                return Err(KernelTrap::Unsupported("packed operand"));
            };
            tys.push(t);
            vals.push(self.eval_expr(k)?);
        }
        Ok((vals, tys))
    }

    /// With per-operation rounding, a node's result is rounded to its own float type before its parent reads it.
    fn round_node(&self, e: &ScalarExpr, v: Val) -> Val {
        if self.per_op_rounding() {
            if let (Val::Float(f), Ok(Ty::Scalar(rt))) =
                (v, types::infer_ty_in(e, self.k.compute, &self.local_tys))
            {
                if types::int_range(rt).is_none() {
                    return Val::Float(super::round_to_compute(f, rt));
                }
            }
        }
        v
    }

    /// `value` for local `local`: a packed local takes the lanes of a packed expression as one word of bits (lane 0 least
    /// significant, the layout of `BitcastPacked`), every other local the expression's value.
    fn eval_value(&mut self, local: u32, value: &ScalarExpr) -> Result<Val, KernelTrap> {
        let Ty::Packed(elem, lanes) = self.local_tys[local as usize] else {
            return self.eval_expr(value);
        };
        let words = self.packed_lanes(value, (elem, lanes))?;
        self.packed_val(&words[..usize::from(lanes)], elem)
    }

    /// The packed value of `words`, one per lane: one word of bits where it fits 128, an entry of the wide table otherwise.
    fn packed_val(&mut self, words: &[u128], elem: ElementKind) -> Result<Val, KernelTrap> {
        let width = lane_width(elem)?;
        if width as usize * words.len() <= 128 {
            let bits = words
                .iter()
                .enumerate()
                .fold(0, |acc, (i, w)| acc | w << (i as u32 * width));
            return Ok(Val::Raw(bits, elem));
        }
        Ok(Val::Lanes(self.wide.intern(words)))
    }

    /// [`Self::packed_val`] of the little-endian bytes of `lanes` elements.
    fn packed_of_bytes(
        &mut self,
        bytes: &[u8],
        (elem, lanes): (ElementKind, u8),
    ) -> Result<Val, KernelTrap> {
        if bytes.len() <= 16 {
            return Ok(Val::Raw(le_word(bytes), elem));
        }
        let words: Vec<u128> = bytes
            .chunks(bytes.len() / usize::from(lanes))
            .map(le_word)
            .collect();
        self.packed_val(&words, elem)
    }

    /// The lanes of the packed expression `value` as one word of bits, lane 0 least significant; refused when they are
    /// wider than that (an atomic and a bitcast take only such a word).
    fn packed_word(
        &self,
        value: &ScalarExpr,
        (elem, lanes): (ElementKind, u8),
    ) -> Result<u128, KernelTrap> {
        let width = lane_width(elem)?;
        if width * u32::from(lanes) > 128 {
            return Err(KernelTrap::Unsupported(
                "a packed value wider than 128 bits as one word",
            ));
        }
        let words = self.packed_lanes(value, (elem, lanes))?;
        Ok(words[..usize::from(lanes)]
            .iter()
            .enumerate()
            .fold(0, |acc, (i, w)| acc | w << (i as u32 * width)))
    }

    /// The bits of each lane of the packed expression `value`.
    fn packed_lanes(
        &self,
        value: &ScalarExpr,
        (elem, lanes): (ElementKind, u8),
    ) -> Result<[u128; 16], KernelTrap> {
        let width = lane_width(elem)?;
        let mut words = [0u128; 16];
        for i in 0..lanes {
            let raw = match self.packed_value_lane(value, i)? {
                Val::Raw(b, dt) if dt == elem => b,
                Val::Float(f) if types::int_range(elem).is_none() => super::encode_float(f, elem),
                _ => {
                    return Err(KernelTrap::Unsupported(
                        "a packed lane that is not an element of the local",
                    ));
                }
            };
            words[usize::from(i)] = raw & (u128::MAX >> (128 - width));
        }
        Ok(words)
    }

    /// The raw bits of `v` as an element of type `elem`.
    fn element_bits(v: Val, elem: ElementKind) -> Result<u128, KernelTrap> {
        match v {
            Val::Raw(b, _) => Ok(b),
            Val::Float(f) if types::int_range(elem).is_none() => Ok(super::encode_float(f, elem)),
            _ => Err(KernelTrap::Unsupported("a vector element that is not bits")),
        }
    }

    /// A vector `Load` (ROADMAP U15): `lanes` consecutive elements from `place`, one access whose first element is a multiple of `lanes`,
    /// as the lanes of one word (lane 0 least significant). Buffers and `Shared` or `Private` allocations, named by element, byte
    /// offset or pointer (the checker refuses any other place).
    fn load_packed(
        &mut self,
        place: &Place,
        (elem, lanes): (ElementKind, u8),
    ) -> Result<Val, KernelTrap> {
        if let Place::Ptr { local, offset } = place {
            let at = self.ptr_place(*local, offset, false)?;
            return self.load_packed(&at, (elem, lanes));
        }
        if let Some(at) = self.bound_raw(place) {
            let bytes = self.alloc_raw_load_packed(&at, lanes)?;
            return self.packed_of_bytes(&bytes, (elem, lanes));
        }
        match place {
            Place::Raw { .. } => {
                let bytes = self.raw_load_packed(place, lanes)?;
                return self.packed_of_bytes(&bytes, (elem, lanes));
            }
            Place::AllocRaw { .. } => {
                let bytes = self.alloc_raw_load_packed(place, lanes)?;
                return self.packed_of_bytes(&bytes, (elem, lanes));
            }
            _ => {}
        }
        let mask = u128::MAX >> (128 - lane_width(elem)?);
        match self.element_of_alloc(place) {
            Some(at) => self.load_packed_alloc(at, (elem, lanes), mask),
            None => self.load_packed_buffer(place, (elem, lanes), mask),
        }
    }

    /// [`Self::load_packed`] of an allocation element.
    fn load_packed_alloc(
        &mut self,
        (alloc, index): (u32, &ScalarExpr),
        (elem, lanes): (ElementKind, u8),
        mask: u128,
    ) -> Result<Val, KernelTrap> {
        let n = usize::from(lanes);
        let mut words = [0u128; 16];
        self.require_flat(alloc)?;
        let at = self.alloc_index(alloc, index)?;
        if at % n != 0 {
            return Err(KernelTrap::UnalignedVectorAccess { lanes });
        }
        for (j, word) in words[..n].iter_mut().enumerate() {
            let i = ScalarExpr::ConstInt((at + j) as i128, ElementKind::I64);
            let raw = Self::element_bits(self.alloc_load(alloc, &i)?, elem)?;
            *word = raw & mask;
        }
        self.packed_val(&words[..n], elem)
    }

    /// [`Self::load_packed`] of a buffer parameter.
    fn load_packed_buffer(
        &mut self,
        place: &Place,
        (elem, lanes): (ElementKind, u8),
        mask: u128,
    ) -> Result<Val, KernelTrap> {
        let n = usize::from(lanes);
        let mut words = [0u128; 16];
        let (b, off) = self.offset(place)?;
        if off % n != 0 {
            return Err(KernelTrap::UnalignedVectorAccess { lanes });
        }
        let (count, dt) = match &self.args[b] {
            KernelArg::Buffer(tb) => (tb.bytes.len() * 8 / types::elem_bits(tb.dtype), tb.dtype),
            _ => unreachable!("offset() returned a buffer"),
        };
        if dt != elem {
            return Err(KernelTrap::Unsupported(
                "a vector load of another element type",
            ));
        }
        if off + n > count {
            return Err(KernelTrap::OutOfBounds { buffer: b as u32 });
        }
        for (j, word) in words[..n].iter_mut().enumerate() {
            self.note_global(b, off + j, AccessKind::Read)?;
            let KernelArg::Buffer(tb) = &self.args[b] else {
                unreachable!("offset() returned a buffer");
            };
            *word = read_elem(&tb.bytes, off + j, dt) & mask;
        }
        self.packed_val(&words[..n], elem)
    }

    /// The allocation element `place` names: an `Alloc`, or an element of a buffer parameter bound to one.
    fn element_of_alloc<'p>(&self, place: &'p Place) -> Option<(u32, &'p ScalarExpr)> {
        match place {
            Place::Alloc { alloc, index } => Some((*alloc, index)),
            _ => self.alloc_bound(place),
        }
    }

    /// A vector `Store` (ROADMAP U15): the lanes of `value` into `lanes` consecutive elements of `place`, one access aligned to its width.
    fn store_packed(
        &mut self,
        place: &Place,
        value: &ScalarExpr,
        (elem, lanes): (ElementKind, u8),
    ) -> Result<(), KernelTrap> {
        if let Place::Ptr { local, offset } = place {
            let at = self.ptr_place(*local, offset, true)?;
            return self.store_packed(&at, value, (elem, lanes));
        }
        let words = self.packed_lanes(value, (elem, lanes))?;
        let n = usize::from(lanes);
        let bytes = packed_bytes(&words[..n], lane_width(elem)?);
        if let Some(at) = self.bound_raw(place) {
            return self.alloc_raw_store_packed(&at, lanes, &bytes);
        }
        match place {
            Place::Raw { .. } => return self.raw_store_packed(place, lanes, &bytes),
            Place::AllocRaw { .. } => return self.alloc_raw_store_packed(place, lanes, &bytes),
            _ => {}
        }
        if let Some(bound) = self.element_of_alloc(place) {
            return self.store_packed_alloc(bound, (elem, lanes), &words[..n]);
        }
        let (b, off) = self.offset(place)?;
        if off % n != 0 {
            return Err(KernelTrap::UnalignedVectorAccess { lanes });
        }
        let (count, dt) = match &self.args[b] {
            KernelArg::Buffer(tb) => (tb.bytes.len() * 8 / types::elem_bits(tb.dtype), tb.dtype),
            _ => unreachable!("offset() returned a buffer"),
        };
        if dt != elem {
            return Err(KernelTrap::Unsupported(
                "a vector store of another element type",
            ));
        }
        if off + n > count {
            return Err(KernelTrap::OutOfBounds { buffer: b as u32 });
        }
        for (j, &word) in words[..n].iter().enumerate() {
            self.note_global_write(b, off + j, AccessKind::Write, false)?;
            let KernelArg::Buffer(tb) = &mut self.args[b] else {
                unreachable!("offset() returned a buffer");
            };
            store_val(Val::Raw(word, elem), dt, &mut tb.bytes, off + j);
        }
        Ok(())
    }

    /// The allocation half of [`Self::store_packed`]: `lanes` consecutive elements from `at`, each a store of the generic proxy.
    fn store_packed_alloc(
        &mut self,
        (alloc, index): (u32, &ScalarExpr),
        (elem, lanes): (ElementKind, u8),
        words: &[u128],
    ) -> Result<(), KernelTrap> {
        let n = usize::from(lanes);
        self.require_flat(alloc)?;
        let at = self.alloc_index(alloc, index)?;
        if at % n != 0 {
            return Err(KernelTrap::UnalignedVectorAccess { lanes });
        }
        let space = self.alloc_k.allocs[alloc as usize].space;
        let len = self
            .ctx
            .as_ref()
            .and_then(|c| c.mem(alloc, space))
            .map_or(0, |m| m.init.len());
        if at + n > len {
            return Err(KernelTrap::AllocOutOfBounds { alloc });
        }
        for (j, &word) in words.iter().take(n).enumerate() {
            self.require_not_in_flight(alloc, at + j)?;
            let i = ScalarExpr::ConstInt((at + j) as i128, ElementKind::I64);
            self.alloc_store(alloc, &i, Val::Raw(word, elem))?;
        }
        Ok(())
    }

    /// Lane `i` of the packed expression `value`: a `Pack` or a lane-wise operator is its scalar meaning (`types::lane_of`), a
    /// `BitcastPacked` slices its operand's bits (lane 0 least significant), and a packed local its own bits.
    fn packed_value_lane(&self, value: &ScalarExpr, i: u8) -> Result<Val, KernelTrap> {
        match value {
            ScalarExpr::Local(p) => match self.local_tys[*p as usize] {
                Ty::Packed(elem, lanes) => self.packed_local_lane(*p, (elem, lanes), i),
                Ty::Scalar(_) => Err(KernelTrap::Unsupported(
                    "a scalar local where a packed value is expected",
                )),
            },
            ScalarExpr::BitcastPacked(y, elem, lanes) => {
                if i >= *lanes {
                    return Err(KernelTrap::Unsupported("a lane outside a packed value"));
                }
                let width = lane_width(*elem)?;
                let Ty::Scalar(from) = types::infer_ty_in(y, self.k.compute, &self.local_tys)
                    .map_err(|_| KernelTrap::Unsupported("ill-typed packed operand"))?
                else {
                    return Err(KernelTrap::Unsupported("a packed operand of a bitcast"));
                };
                let bits = match self.eval_expr(y)? {
                    Val::Raw(b, _) => b,
                    Val::Float(f) => super::encode_float(f, from),
                    Val::Complex(re, im) => super::value::encode_complex(re, im, from),
                    _ => {
                        return Err(KernelTrap::Unsupported(
                            "a packed operand that is not bits or a float",
                        ));
                    }
                };
                Ok(Val::Raw(
                    (bits >> (u32::from(i) * width)) & ((1u128 << width) - 1),
                    *elem,
                ))
            }
            _ => {
                let whole = self.expand_packed_locals(value)?;
                let lane = types::lane_of(&whole, i).map_err(|_| {
                    KernelTrap::Unsupported("a packed expression with no lane form")
                })?;
                self.eval_expr(&lane)
            }
        }
    }

    /// `e` with each packed local written as the `Pack` of its own lanes, so [`types::lane_of`] can take a lane of a
    /// lane-wise operator over packed locals.
    fn expand_packed_locals(&self, e: &ScalarExpr) -> Result<ScalarExpr, KernelTrap> {
        match e {
            ScalarExpr::Local(p) => Ok(match self.local_tys[*p as usize] {
                Ty::Packed(_, lanes) => ScalarExpr::Pack(
                    (0..lanes)
                        .map(|j| ScalarExpr::Extract(Box::new(e.clone()), j))
                        .collect(),
                ),
                Ty::Scalar(_) => e.clone(),
            }),
            // already a lane: its operand stays a packed local
            ScalarExpr::Extract(..) => Ok(e.clone()),
            // a `BitcastPacked` under a lane-wise operator: the `Pack` of its lanes, each sliced from the operand's bits
            ScalarExpr::BitcastPacked(_, _, lanes) => Ok(ScalarExpr::Pack(
                (0..*lanes)
                    .map(|j| ScalarExpr::Extract(Box::new(e.clone()), j))
                    .collect(),
            )),
            _ => map_children(e, &mut |c| self.expand_packed_locals(c)),
        }
    }

    /// Lane `lane` of the packed local `p`, as an element of type `elem`.
    fn packed_local_lane(
        &self,
        p: u32,
        (elem, lanes): (ElementKind, u8),
        lane: u8,
    ) -> Result<Val, KernelTrap> {
        if lane >= lanes {
            return Err(KernelTrap::Unsupported("a lane outside a packed local"));
        }
        let width = lane_width(elem)?;
        let bits = match self.local_val(p) {
            Val::Raw(bits, _) => (bits >> (u32::from(lane) * width)) & (u128::MAX >> (128 - width)),
            Val::Lanes(index) => self.wide.words[index as usize][usize::from(lane)],
            _ => return Err(KernelTrap::Unsupported("a packed local that holds no bits")),
        };
        Ok(Val::Raw(bits, elem))
    }

    fn rewrite(&self, e: &ScalarExpr, slots: &mut Vec<u32>) -> Result<ScalarExpr, KernelTrap> {
        if let ScalarExpr::Local(i) = e {
            if self.local_tys[*i as usize] != Ty::Scalar(self.k.compute) {
                return Err(KernelTrap::Unsupported(
                    "a float expression reads a local that is not a compute-dtype scalar",
                ));
            }
            let slot = slots.iter().position(|s| s == i).unwrap_or_else(|| {
                slots.push(*i);
                slots.len() - 1
            });
            let slot = u8::try_from(slot)
                .map_err(|_| KernelTrap::Unsupported("more than 256 locals in one expression"))?;
            return Ok(ScalarExpr::Input(slot));
        }
        map_children(e, &mut |c| self.rewrite(c, slots))
    }
}

/// The refusal of a marked access or an ordered atomic load or store, naming which: only an NVIDIA emitter lowers one.
pub(super) fn nvidia_only_refusal(st: &Stmt) -> KernelTrap {
    KernelTrap::Unsupported(match st {
        Stmt::MarkedLoad { .. } => "a MarkedLoad is lowered only by an NVIDIA emitter",
        Stmt::MarkedMaskedLoad { .. } => "a MarkedMaskedLoad is lowered only by an NVIDIA emitter",
        Stmt::AtomicRmwL2 { .. } => "an AtomicRmwL2 is lowered only by an NVIDIA emitter",
        Stmt::SurfaceStore { .. } => "a SurfaceStore is lowered only by an NVIDIA emitter",
        Stmt::ReleaseAsyncGlobal { .. } => {
            "a ReleaseAsyncGlobal is lowered only by an NVIDIA emitter"
        }
        Stmt::MarkedStore { .. } => "a MarkedStore is lowered only by an NVIDIA emitter",
        Stmt::AtomicLoad { .. } => "an AtomicLoad is lowered only by an NVIDIA emitter",
        _ => "an AtomicStore is lowered only by an NVIDIA emitter",
    })
}

/// A 128-bit operand of an atomic as the raw pattern the step works on; any other value as it is.
fn atomic_operand(v: Val) -> Val {
    match v {
        Val::Wide(w, dt) => Val::Raw(w.low_u128(), dt),
        v => v,
    }
}

/// The value an atomic returns, a 128-bit one back in the wide form a local of it holds.
fn atomic_old(v: Val) -> Val {
    match v {
        Val::Raw(b, dt) if types::is_wide_int(dt) => {
            Val::Wide(crate::wide_int::W256::from_u128(b).wrap_to(dt), dt)
        }
        v => v,
    }
}

/// `x / y` at integer type `t`, total (`docs/int-div-shift-semantics.md`, rules 1 and 2): `y == 0` gives
/// `x`; so does `MIN / -1` (the wrapping result); otherwise the quotient truncated toward zero.
/// The 128-bit `Add` (wrapping), `Max`, `Min` (signed for `I128`, unsigned for `U128`), `And`, `Or` and `Xor` on the raw bits.
fn wide_atomic_bits(
    op: AtomicOp,
    t: ElementKind,
    old: u128,
    new: u128,
) -> Result<u128, KernelTrap> {
    let less = |a: u128, b: u128| match t {
        ElementKind::I128 => (a as i128) < (b as i128),
        _ => a < b,
    };
    Ok(match op {
        AtomicOp::Add => old.wrapping_add(new),
        AtomicOp::Max => {
            if less(old, new) {
                new
            } else {
                old
            }
        }
        AtomicOp::Min => {
            if less(new, old) {
                new
            } else {
                old
            }
        }
        AtomicOp::And => old & new,
        AtomicOp::Or => old | new,
        AtomicOp::Xor => old ^ new,
        AtomicOp::Exchange | AtomicOp::Inc | AtomicOp::Dec | AtomicOp::AddFtz => {
            return Err(KernelTrap::Unsupported(
                "a 128-bit atomic other than the listed ones",
            ));
        }
    })
}

/// An atomic read-modify-write of an integer element: `old` as `t`, `new` as `new_ty`, the result wrapped to `t`.
fn int_atomic(
    op: AtomicOp,
    (t, new_ty): (ElementKind, ElementKind),
    old: u128,
    new: u128,
) -> Result<Val, KernelTrap> {
    let (a, b) = (raw_to_i128(old, t), raw_to_i128(new, new_ty));
    Ok(int_val(
        match op {
            AtomicOp::Add => wrap(t, a + b),
            AtomicOp::Max => a.max(b),
            AtomicOp::Min => a.min(b),
            AtomicOp::And => a & b,
            AtomicOp::Or => a | b,
            AtomicOp::Xor => a ^ b,
            AtomicOp::Exchange => b,
            AtomicOp::AddFtz => {
                return Err(KernelTrap::Unsupported("an AddFtz of integers"));
            }
            AtomicOp::Inc => {
                if a >= b {
                    0
                } else {
                    a + 1
                }
            }
            AtomicOp::Dec => {
                if a == 0 || a > b {
                    b
                } else {
                    a - 1
                }
            }
        },
        t,
    ))
}

/// The sum of two `f32` bit patterns with subnormal operands and result flushed to a signed zero.
fn add_ftz_f32(old: u128, new: u128) -> Val {
    let flush = |v: f32| {
        if v.is_subnormal() {
            0.0f32.copysign(v)
        } else {
            v
        }
    };
    let of = |b: u128| flush(f32::from_bits(b as u32));
    Val::Raw(
        u128::from(flush(of(old) + of(new)).to_bits()),
        ElementKind::F32,
    )
}

/// `old (op) new` at the element type `t`, from the raw bits of both. Integers: `Add` wraps,
/// `Max`/`Min` select, `And`/`Or`/`Xor` are the bitwise operations, `Exchange` takes the new value.
/// `F16`/`Bf16` `Add`: the exact sum, rounded once to the element (ROADMAP U12b); `Exchange` moves the bits.
/// `F32`/`F64` `Add`: one correctly rounded add in the element type (an `f32` sum of two `f32` is
/// exact in an `f64`, so adding there and rounding once is the same number); `F32`/`F64` `Exchange`
/// moves the bits unchanged. A floating-point `Max`/`Min` is [`float_extremum`].
pub(super) fn atomic_apply(
    op: AtomicOp,
    t: ElementKind,
    old: u128,
    new: u128,
    new_ty: ElementKind,
) -> Result<Val, KernelTrap> {
    match (t, op) {
        (
            ElementKind::F32 | ElementKind::F64 | ElementKind::F16 | ElementKind::Bf16,
            AtomicOp::Exchange,
        )
        | (ElementKind::I128 | ElementKind::U128, AtomicOp::Exchange) => Ok(Val::Raw(new, t)),
        (ElementKind::I128 | ElementKind::U128, op) => {
            Ok(Val::Raw(wide_atomic_bits(op, t, old, new)?, t))
        }
        (ElementKind::F16 | ElementKind::Bf16, AtomicOp::Add) => {
            // the sum of two 16-bit floats is exact in an `f64` for `F16` (and rounds like the exact sum for `Bf16`,
            // whose far-apart operands differ by far more than a `Bf16` half-ulp), so one rounding to `t` is the result
            let of = |b: u128| super::raw_to_f64(b, t);
            Ok(Val::Raw(super::encode_float(of(old) + of(new), t), t))
        }
        (ElementKind::F32, AtomicOp::Add) => {
            let sum = f32::from_bits(old as u32) + f32::from_bits(new as u32);
            Ok(Val::Raw(u128::from(sum.to_bits()), t))
        }
        (ElementKind::F32, AtomicOp::AddFtz) => Ok(add_ftz_f32(old, new)),
        (ElementKind::F64, AtomicOp::Add) => {
            let sum = f64::from_bits(old as u64) + f64::from_bits(new as u64);
            Ok(Val::Raw(u128::from(sum.to_bits()), t))
        }
        (
            ElementKind::F32 | ElementKind::F64 | ElementKind::F16 | ElementKind::Bf16,
            AtomicOp::Max | AtomicOp::Min,
        ) => Ok(Val::Raw(float_extremum(op, t, old, new), t)),
        _ if types::int_range(t).is_some() => int_atomic(op, (t, new_ty), old, new),
        _ => Err(KernelTrap::Unsupported("an atomic outside the v1 form")),
    }
}

/// `Max` or `Min` of two floating-point elements as [`BinaryOp::Max`] and [`BinaryOp::Min`] define it with `old` first:
/// a NaN operand wins (`old`'s if both are), and `old` is kept on a tie, `-0.0` against `+0.0` included. The winner's bits
/// move unchanged.
fn float_extremum(op: AtomicOp, t: ElementKind, old: u128, new: u128) -> u128 {
    let (a, b) = (super::raw_to_f64(old, t), super::raw_to_f64(new, t));
    let keep = if a.is_nan() || b.is_nan() {
        a.is_nan()
    } else if op == AtomicOp::Max {
        a >= b
    } else {
        a <= b
    };
    if keep { old } else { new }
}

/// The reduction by `op` of the raw values `seen` (one per device, in device order) of an element of type `dt`
/// (`multimem.ld_reduce`). Integers and `F32` fold through [`atomic_apply`] (an integer `Add` wraps; `F32` `Add` is one
/// rounded add per device, in order: the order is unspecified in a band). `F16` and `Bf16` accumulate in `f32` and round
/// to the element once (`Add`, `Min`, `Max`; a NaN operand of `Min`/`Max` is unspecified).
fn reduce_devices(op: AtomicOp, dt: ElementKind, seen: &[u128]) -> Result<Val, KernelTrap> {
    let (&first, rest) = seen
        .split_first()
        .ok_or(KernelTrap::Unsupported("a multicast place on no device"))?;
    match dt {
        ElementKind::F16 | ElementKind::Bf16 => {
            let of = |b: u128| super::raw_to_f64(b, dt) as f32;
            let mut acc = of(first);
            for &b in rest {
                let x = of(b);
                acc = match op {
                    AtomicOp::Add => acc + x,
                    AtomicOp::Min => acc.min(x),
                    AtomicOp::Max => acc.max(x),
                    _ => return Err(KernelTrap::Unsupported("a multicast reduce op")),
                };
            }
            Ok(Val::Raw(super::encode_float(f64::from(acc), dt), dt))
        }
        _ => {
            let mut acc = Val::Raw(first, dt);
            for &b in rest {
                let Val::Raw(a, _) = acc else {
                    unreachable!("atomic_apply returns a raw value");
                };
                acc = atomic_apply(op, dt, a, b, dt)?;
            }
            Ok(acc)
        }
    }
}

/// Whether a matrix-vector factor is one of the two 8-bit integers (the checker admits no other integer).
fn is_int_factor(v: Val) -> bool {
    matches!(
        v,
        Val::Int(_) | Val::Raw(_, ElementKind::I8 | ElementKind::U8)
    )
}

/// One row of a `MatVec`: integer terms summed exactly and wrapped to `I32`, floating-point terms added in order with
/// every product and sum rounded to `F32`.
fn row_sum(bias: Option<Val>, row: &[Val], x: &[Val]) -> Val {
    let terms = row.iter().zip(x);
    if row.first().is_some_and(|v| is_int_factor(*v)) {
        let start = bias.map_or(0, Val::i128);
        let sum = terms.fold(start, |s, (a, b)| s + a.i128() * b.i128());
        Val::Int(wrap(ElementKind::I32, sum))
    } else {
        let start = bias.map_or(0.0, |b| b.f64() as f32);
        let sum = terms.fold(start, |s, (a, b)| s + a.f64() as f32 * b.f64() as f32);
        Val::Float(f64::from(sum))
    }
}

/// One element of an `OuterAccumulate`, encoded at the accumulator's element.
fn product(a: Val, b: Val) -> Val {
    if is_int_factor(a) {
        let p = wrap(ElementKind::I32, a.i128() * b.i128());
        Val::Raw(u128::from(p as i32 as u32), ElementKind::I32)
    } else {
        let p = a.f64() as f32 * b.f64() as f32;
        Val::Raw(u128::from(p.to_bits()), ElementKind::F32)
    }
}

fn int_div(t: ElementKind, x: i128, y: i128) -> i128 {
    let (lo, _) = types::int_range(t).expect("int_div is called with an integer type");
    if y == 0 || (lo < 0 && x == lo && y == -1) {
        return x;
    }
    x / y
}

/// The integer binary ops `eval_int` folds with both operands already at the type `t`.
fn is_int_binary(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Shl
            | BinaryOp::Shr
            | BinaryOp::Min
            | BinaryOp::Max
            | BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::BitXor
    )
}

/// One of [`is_int_binary`]'s ops on `x` and `y`. The bitwise ops act on the type's values (sign- or
/// zero-extended), so their results are values of the type too.
fn int_binary(t: ElementKind, op: BinaryOp, x: i128, y: i128) -> i128 {
    match op {
        BinaryOp::Min => x.min(y),
        BinaryOp::Max => x.max(y),
        BinaryOp::BitAnd => x & y,
        BinaryOp::BitOr => x | y,
        BinaryOp::BitXor => x ^ y,
        _ => int_shift(t, matches!(op, BinaryOp::Shl), x, y),
    }
}

/// `x << y` or `x >> y` at integer type `t` (rule 3): the count's bits read as unsigned, taken modulo
/// the promoted width, which is 64 for a 64-bit type and 32 for every narrower one (an 8- or 16-bit
/// operand promotes to `int`, PM ruling 2026-10-31). `<<` discards the bits shifted out and is defined
/// for a negative or overflowing `x`; `>>` is arithmetic on a signed type and logical on an unsigned one.
fn int_shift(t: ElementKind, left: bool, x: i128, y: i128) -> i128 {
    let width: u128 = if types::typed_bits(t) == Some(64) {
        64
    } else {
        32
    };
    // `y as u128` sign-extends a negative count, whose low bits are its two's-complement bits.
    let k = (y as u128 & (width - 1)) as u32;
    if left { wrap(t, x << k) } else { x >> k }
}

/// `v` wrapped to `t`'s width (two's complement for signed, modulo for unsigned).
pub(super) fn wrap(t: ElementKind, v: i128) -> i128 {
    let (lo, hi) = types::int_range(t).expect("wrap is called with an integer type");
    if (lo..=hi).contains(&v) {
        return v;
    }
    let m = hi - lo + 1;
    (v - lo).rem_euclid(m) + lo
}

/// `Popc`/`Clz`/`Brev` of `v` at the integer type `t` (`UnaryOp::is_bit_op`): the operand's `w`-bit two's-complement pattern
/// (`w` is `t`'s width), the result wrapped back into `t`. `Popc` counts set bits, `Clz` counts leading zero bits (`w` for a
/// zero pattern), `Brev` moves bit `i` to bit `w - 1 - i`.
pub(super) fn int_bit_op(op: UnaryOp, t: ElementKind, v: i128) -> i128 {
    let (lo, hi) = types::int_range(t).expect("an integer type");
    let w = (hi + 1).trailing_zeros() + u32::from(lo < 0);
    let mask = if w == 128 {
        u128::MAX
    } else {
        (1u128 << w) - 1
    };
    let pat = (v as u128) & mask;
    let out = match op {
        UnaryOp::Popc => i128::from(pat.count_ones()),
        UnaryOp::Clz => i128::from(pat.leading_zeros() - (128 - w)),
        UnaryOp::Brev => (pat.reverse_bits() >> (128 - w)) as i128,
        other => panic!("oracle: {other:?} is not an integer bit operation"),
    };
    wrap(t, out)
}

/// The bits one lane of a packed value takes: [`types::lane_bits`], and 4 for `F4E2M1`.
/// The width of one lane of a packed value; an untyped lane and one wider than a word are refused.
fn lane_width(elem: ElementKind) -> Result<u32, KernelTrap> {
    let width = if elem == ElementKind::F4E2M1 {
        Some(4)
    } else {
        types::lane_bits(elem)
    };
    width
        .filter(|w| (1..=128).contains(w))
        .ok_or(KernelTrap::Unsupported("a packed value of an untyped lane"))
}

/// The bytes a vector store writes: the lanes packed from bit 0, lane 0 first.
fn packed_bytes(words: &[u128], width: u32) -> Vec<u8> {
    let mut out = vec![0u8; (words.len() * width as usize).div_ceil(8).max(16)];
    for (i, w) in words.iter().enumerate() {
        for bit in 0..width as usize {
            let to = i * width as usize + bit;
            out[to / 8] |= (((w >> bit) & 1) as u8) << (to % 8);
        }
    }
    out
}

/// `e` as a [`KernelFn::fast_math`](crate::kernel::KernelFn::fast_math) function reads it: each qualifiable operation on `f32`
/// operands, without a `Qualified` of its own, gets `ftz`, and `approx` where the operation takes it. `dtype` types the leaves.
fn fast_math_reading(e: &ScalarExpr, dtype: ElementKind, approx: bool) -> ScalarExpr {
    // a node that already states its qualifiers keeps them: only what is under it is read again
    if let ScalarExpr::Qualified(x, n) = e {
        let inner = map_children(x, &mut |c| Ok::<_, ()>(fast_math_reading(c, dtype, approx)))
            .unwrap_or_else(|()| unreachable!("the reading never fails"));
        return ScalarExpr::Qualified(Box::new(inner), *n);
    }
    let node = map_children(e, &mut |c| Ok::<_, ()>(fast_math_reading(c, dtype, approx)))
        .unwrap_or_else(|()| unreachable!("the reading never fails"));
    let Some((op, _)) = crate::ir::QualOp::of(&node) else {
        return node;
    };
    if types::infer_ty_in(&node, dtype, &[]) != Ok(Ty::Scalar(ElementKind::F32)) {
        return node;
    }
    let n = crate::ir::Numerics {
        ftz: true,
        approx: approx && op.takes_approx(),
        ..Default::default()
    };
    ScalarExpr::Qualified(Box::new(node), n)
}
