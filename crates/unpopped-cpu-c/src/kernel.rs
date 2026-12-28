// SPDX-License-Identifier: MIT OR Apache-2.0
//! The cpu_c emitter for a kernel-layer [`KernelFn`] (`docs/e1-emit-from-the-kernel-layer.md`,
//! stage E1a): **serial C**, one logical thread, the statements spelled as C statements.
//!
//! This is a correctness reference, not a fast kernel: nothing here maps a loop to threads, and
//! its output is never a performance or a device-timing claim (PM ruling 2026-10-30).
//!
//! # The C function
//!
//! `int NAME(args)`, returning `0` when the kernel finished, `1` when an access fell outside its
//! buffer (the interpreter's `OutOfBounds` trap) and `2` for a zero loop step (its `ZeroStep`).
//! Arguments, in `KernelFn::params` order:
//!
//! - a buffer `i` is four arguments, `T* bI, const long long* bI_shape, const long long* bI_stride,
//!   long long bI_base` (`const T*` for a `Read` buffer): the storage, the per-axis extents and
//!   signed element strides, and the element offset added before address math, exactly the
//!   fields of the oracle's `TypedBuffer`;
//! - a scalar `i` is `T pI`, bound to its local.
//!
//! A packed local and its vector accesses are `packed.rs`.
//!
//! A kernel the emitter has not been taught (a packed narrow-float local, an unsupported dtype, a form of launch
//! `launch.rs` does not spell) is [`LowerError::UnsupportedKernel`]; nothing is spelled by default.
//!
//! A kernel with a [`unpopped::exec::LaunchShape`] is spelled by `launch.rs` as a **serialized thread
//! loop**: the blocks one after another and, in a block, the threads one after another, the loop split at
//! each barrier. Everything here that is not about launches is shared with it.

use std::fmt::Write as _;

use unpopped::backend::{Decline, DeclinedOp, GeneratedKernel, LowerError};
use unpopped::backend::{Lowering, Spelling, lower_expr};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, CallArg, KernelFn, ParamKind, Place, Stmt, check_kernel};
use unpopped::types::Ty;
use unpopped_vocab::ElementKind;

use crate::base::{
    Emitter, LaunchInfo, ModuleCtx, ctype, ident, refuse, res_name, scalar_args, signature,
};
use crate::{cpu_binary, cpu_fma, cpu_select, cpu_unary, qualified, typed};

/// Everything about `k` the emitter cannot do, refused before any text is written.
fn admit(k: &KernelFn, in_module: bool) -> Result<(), LowerError> {
    if !in_module {
        check_kernel(k).map_err(|e| refuse(format!("kernel `{}` is ill-formed: {e:?}", k.name)))?;
    }
    if !k.groups.is_empty() {
        return Err(refuse(
            "a local group (`KernelFn::groups`, ROADMAP U52): this emitter does not reassemble a struct, optional or enum, and it never drops a member local",
        ));
    }
    if !k.shared_pointer_arrays.is_empty() {
        return Err(refuse(
            "a pointer array in Shared memory (`KernelFn::shared_pointer_arrays`): this emitter keeps a pointer array per thread",
        ));
    }
    if !k.spec_consts.is_empty() {
        return Err(refuse(
            "a specialization constant (`KernelFn::spec_consts`): this emitter does not bake one into the C signature yet",
        ));
    }
    if k.fast_math {
        return Err(refuse(
            "a fast-math function (`KernelFn::fast_math`): this emitter does not spell the flushed and approximate forms for a whole kernel",
        ));
    }
    if k.launch.is_some() {
        crate::launch::admit_launch(k)?;
        crate::launch::admit_dyn_layout(k, in_module)?;
    } else if !k.allocs.is_empty() {
        return Err(refuse("an allocation without a launch shape"));
    }
    if !matches!(
        k.compute,
        ElementKind::F32
            | ElementKind::F16
            | ElementKind::Bf16
            | ElementKind::F64
            | ElementKind::I32
            | ElementKind::I64
            | ElementKind::U32
            | ElementKind::U64
    ) {
        return Err(refuse(format!(
            "compute dtype {:?}; only F32, F16, Bf16, F64, I32, I64, U32 and U64",
            k.compute
        )));
    }
    admit_types(k)
}

/// The C type of every parameter, field and local of `k`, or the refusal of the first one with none.
fn admit_types(k: &KernelFn) -> Result<(), LowerError> {
    for p in &k.params {
        match &p.kind {
            ParamKind::Buffer { elem, .. } => {
                ctype(*elem, &format!("buffer `{}`", p.name))?;
            }
            ParamKind::Scalar { ty, .. } => {
                ctype(*ty, &format!("scalar `{}`", p.name))?;
            }
            ParamKind::Struct { fields } => {
                for f in fields {
                    if f.pointer.is_some() {
                        return Err(refuse("a pointer field of a struct parameter"));
                    }
                    ctype(f.ty, &format!("field `{}.{}`", p.name, f.name))?;
                }
            }
            _ => return Err(refuse("a parameter kind this emitter has not been taught")),
        };
    }
    for (i, d) in k.locals.iter().enumerate() {
        crate::packed::admit_local(i, d)?;
        ctype(d.elem, &format!("local {i}"))?;
    }
    Ok(())
}

impl Emitter<'_> {
    pub(crate) fn line(&mut self, text: &str) {
        for _ in 0..self.depth {
            self.out.push_str("    ");
        }
        self.out.push_str(text);
        self.out.push('\n');
    }

    pub(crate) fn expr(&self, e: &ScalarExpr) -> Result<String, LowerError> {
        // lanes first: the narrow-float rewrite types each lane, not the packed value
        let e = crate::packed::scalarize(self.k, e)?;
        let e = crate::narrow::operand(self.k, &e);
        self.refuse_narrowed_double(&e)?;
        lower_expr(&e, self.lo)?.spelled().map_err(LowerError::from)
    }

    /// A value that is bound, assigned or stored: a narrow float's bit pattern may be this whole expression.
    pub(crate) fn value_expr(&self, e: &ScalarExpr) -> Result<String, LowerError> {
        let e = crate::packed::scalarize(self.k, e)?;
        let e = crate::narrow::moved(self.k, &e);
        self.refuse_narrowed_double(&e)?;
        lower_expr(&e, self.lo)?.spelled().map_err(LowerError::from)
    }

    fn refuse_narrowed_double(&self, e: &ScalarExpr) -> Result<(), LowerError> {
        let tys: Vec<Ty> = self.k.locals.iter().map(|d| d.ty()).collect();
        if crate::double_math::narrows_a_double(e, self.k.compute, &tys) {
            return Err(refuse(format!(
                "a math function on a double value in a {:?} kernel: this emitter would spell the float form and narrow it",
                self.k.compute
            )));
        }
        Ok(())
    }

    pub(crate) fn local_ctype(&self, id: u32) -> Result<&'static str, LowerError> {
        ctype(self.k.locals[id as usize].elem, "a local")
    }

    pub(crate) fn block(&mut self, b: &Block) -> Result<(), LowerError> {
        for s in &b.0 {
            self.stmt(s)?;
        }
        Ok(())
    }

    /// `local` as C reads and writes it: a plain variable, or this thread's element of a per-thread array.
    pub(crate) fn local_ref(&self, local: u32) -> String {
        if self.launch.is_some() {
            format!("l{local}[t]")
        } else {
            format!("l{local}")
        }
    }

    /// `local = (T)(value);`, declaring it when the kernel is serial and assigning its array element
    /// when it is launched (the array is declared once, up front).
    pub(crate) fn bind_local(&mut self, local: u32, value: &str) -> Result<(), LowerError> {
        if self.packed_local(local).is_some() {
            return Err(refuse(
                "a statement that writes a packed local lane by lane",
            ));
        }
        let t = self.local_ctype(local)?;
        if self.launch.is_some() || self.results.contains(&local) {
            let r = self.local_ref(local);
            self.line(&format!("{r} = ({t})({value});"));
        } else {
            self.line(&format!("{t} l{local} = ({t})({value});"));
        }
        Ok(())
    }

    pub(crate) fn stmt(&mut self, s: &Stmt) -> Result<(), LowerError> {
        match s {
            Stmt::Let { local, init: value } | Stmt::Assign { local, value }
                if self.packed_local(*local).is_some() =>
            {
                let shape = self.packed_local(*local).unwrap_or((self.k.compute, 1));
                self.bind_packed(*local, value, shape)?;
            }
            Stmt::Load { local, place } if self.packed_local(*local).is_some() => {
                let shape = self.packed_local(*local).unwrap_or((self.k.compute, 1));
                self.vector_load(*local, place, shape)?;
            }
            Stmt::Store { place, value } if self.is_packed_value(value) => {
                self.vector_store(place, value)?;
            }
            Stmt::Let { local, init } => {
                let v = self.value_expr(init)?;
                self.bind_local(*local, &v)?;
            }
            Stmt::Assign { local, value } => {
                let (t, v) = (self.local_ctype(*local)?, self.value_expr(value)?);
                let r = self.local_ref(*local);
                self.line(&format!("{r} = ({t})({v});"));
            }
            Stmt::Load { local, place } => {
                let at = self.address(place)?;
                let at = self.unpack_nibble(place, at)?;
                self.bind_local(*local, &at)?;
            }
            Stmt::MulticastLoadReduce { .. } => self.multicast_load_reduce(s)?,
            Stmt::Store {
                place: place @ Place::Multicast { .. },
                value,
            } => self.multicast_store(place, value)?,
            Stmt::Store { place, value } => {
                let (at, v) = (self.address(place)?, self.value_expr(value)?);
                self.line(&format!("{at} = {v};"));
            }
            Stmt::MaskedLoad {
                local,
                place,
                mask,
                fill,
            } => {
                // the memory is touched (and bounds-checked) only where the mask holds
                let n = self.fresh;
                self.fresh += 1;
                let (t, m, f) = (
                    self.local_ctype(*local)?,
                    self.expr(mask)?,
                    self.value_expr(fill)?,
                );
                self.line(&format!("{t} mv{n} = ({t})({f});"));
                self.line(&format!("if (({m}) != 0) {{"));
                self.depth += 1;
                let at = self.address(place)?;
                let at = self.unpack_nibble(place, at)?;
                self.line(&format!("mv{n} = ({t})({at});"));
                self.depth -= 1;
                self.line("}");
                self.bind_local(*local, &format!("mv{n}"))?;
            }
            Stmt::MaskedStore { place, value, mask } => {
                let m = self.expr(mask)?;
                self.line(&format!("if (({m}) != 0) {{"));
                self.depth += 1;
                let (at, v) = (self.address(place)?, self.value_expr(value)?);
                self.line(&format!("{at} = {v};"));
                self.depth -= 1;
                self.line("}");
            }
            Stmt::If { cond, then, els } => self.if_stmt(cond, then, els)?,
            Stmt::For {
                local,
                start,
                end,
                step,
                body,
                ..
            } => {
                self.for_stmt(*local, [start, end, step], body)?;
            }
            Stmt::While { cond, body } => {
                let c = self.expr(cond)?;
                self.line(&format!("while (({c}) != 0) {{"));
                self.nested_loop(body)?;
                self.line("}");
            }
            Stmt::SetPtr { local, value } => self.set_ptr(*local, value)?,
            Stmt::StorePtr { array, index, from } => self.store_ptr(*array, index, *from)?,
            Stmt::PtrToInt { local, from } => self.ptr_to_int(*local, *from)?,
            Stmt::PtrCompare { .. } => {
                return Err(refuse(
                    "a PtrCompare (this emitter spells no Bool local for its result)",
                ));
            }
            Stmt::Break | Stmt::Continue => self.escape(matches!(s, Stmt::Break))?,
            Stmt::Return => self.ret()?,
            Stmt::Trap => self.line("return 3;"),
            Stmt::TileMap { .. } => return Err(refuse("Stmt::TileMap: a register fragment value")),
            Stmt::TileBind { .. } => {
                return Err(refuse("a tile value: call KernelFn::resolve_aggregates first"));
            }
            Stmt::LetGroup { .. }
            | Stmt::AssignGroup { .. }
            | Stmt::StoreAggregate { .. }
            | Stmt::LoadGroup { .. }
            | Stmt::LoadLanes { .. }
            | Stmt::StoreLanes { .. } => {
                return Err(refuse(
                    "a whole-aggregate statement: call KernelFn::resolve_aggregates first",
                ));
            }
            // no duration is promised, so the serial C does not wait
            Stmt::Sleep { .. } => {}
            Stmt::ActiveMask { .. } => {
                return Err(refuse(
                    "Stmt::ActiveMask is lowered only by an NVIDIA emitter",
                ));
            }
            Stmt::ReadCounter { .. } => {
                return Err(refuse(
                    "Stmt::ReadCounter is lowered only by an NVIDIA emitter",
                ));
            }
            Stmt::StreamKShare { .. } => {
                return Err(refuse(
                    "Stmt::StreamKShare is lowered only by an NVIDIA emitter",
                ));
            }
            Stmt::WorkRequest { .. } => {
                return Err(refuse(
                    "Stmt::WorkRequest is lowered only by an NVIDIA emitter",
                ));
            }
            Stmt::GridRegisters { .. } => {
                return Err(refuse(
                    "Stmt::GridRegisters is lowered only by an NVIDIA emitter",
                ));
            }
            Stmt::Print { .. } => {
                return Err(refuse("a Print: the serial C has no output channel (U48)"));
            }
            Stmt::Sample { .. } => return Err(refuse("a Sample: no lowering yet")),
            Stmt::ImageQuery { .. } => return Err(refuse("an ImageQuery: no lowering yet")),
            Stmt::BindlessLoad { .. } | Stmt::BindlessStore { .. } => {
                return Err(refuse("a bindless access: no lowering yet"));
            }
            Stmt::MatVec { .. } | Stmt::OuterAccumulate { .. } => {
                return Err(refuse("a matrix-vector statement: no lowering yet"));
            }
            Stmt::Barrier { .. } => return Err(refuse("a Barrier needs a launch (U3 row 4)")),
            Stmt::MarkedLoad { .. } => {
                return Err(refuse("a MarkedLoad is lowered only by an NVIDIA emitter"));
            }
            Stmt::AtomicRmwL2 { .. } => {
                return Err(refuse("an AtomicRmwL2 is lowered only by an NVIDIA emitter"));
            }
            Stmt::ReleaseAsyncGlobal { .. } => {
                return Err(refuse(
                    "a ReleaseAsyncGlobal is lowered only by an NVIDIA emitter",
                ));
            }
            Stmt::SurfaceStore { .. } => {
                return Err(refuse("a SurfaceStore is lowered only by an NVIDIA emitter"));
            }
            Stmt::MarkedMaskedLoad { .. } => {
                return Err(refuse("a MarkedMaskedLoad is lowered only by an NVIDIA emitter"));
            }
            Stmt::MarkedStore { .. } => {
                return Err(refuse("a MarkedStore is lowered only by an NVIDIA emitter"));
            }
            Stmt::AtomicLoad { .. } => {
                return Err(refuse("an AtomicLoad is lowered only by an NVIDIA emitter"));
            }
            Stmt::AtomicStore { .. } => {
                return Err(refuse("an AtomicStore is lowered only by an NVIDIA emitter"));
            }
            Stmt::AtomicRmw { .. } => self.atomic_rmw(s)?,
            Stmt::AtomicCas { .. } => self.atomic_cas(s)?,
            Stmt::AtomicCasWeak { .. } => {
                return Err(refuse(
                    "an AtomicCasWeak (this emitter spells no Bool local for its `stored` flag)",
                ));
            }
            // an `Assume` is a fact for an optimiser, undefined behaviour when false: the serial C ignores it (a correct kernel
            // cannot tell), the oracle is what checks it
            Stmt::Assume { .. }
            // a cross-lane fact is as an `Assume` is: the serial C ignores it, the oracle checks it
            | Stmt::LaneFact { .. }
            // a scheduling hint has no meaning: ignoring it is always correct (ROADMAP U55)
            | Stmt::ScheduleHint { .. }
            // a prefetch hint fills a cache the serial C does not have
            | Stmt::PrefetchBulk { .. }
            | Stmt::Prefetch { .. }
            // serial C has no register file to divide
            | Stmt::RegisterBudget { .. }
            | Stmt::Fence { .. }
            | Stmt::ProxyFence { .. }
            | Stmt::AsyncCommit
            | Stmt::AsyncWait { .. }
            | Stmt::GridDepWait
            | Stmt::GridDepLaunchDependents => {}
            Stmt::CopyAsync {
                dst,
                src,
                elems,
                valid,
                ..
            } => {
                // the sequential reference performs the copy at issue; commit and wait order nothing here. Elements
                // from `valid` on are zero-filled and never read (the cache and prefetch hints mean nothing here).
                let (d, s) = (self.address(dst)?, self.address(src)?);
                // a sub-byte source is packed two to a byte, so its element is indexed by `cp_` before it is unpacked
                let element = self.nth_element(src, &s)?;
                let copy = match valid {
                    None => format!(
                        "for (int cp_ = 0; cp_ < {elems}; cp_++) (&({d}))[cp_] = {element};"
                    ),
                    Some(e) => {
                        let v = self.expr(e)?;
                        format!(
                            "for (int cp_ = 0; cp_ < {elems}; cp_++) (&({d}))[cp_] = cp_ < ({v}) ? {element} : 0;"
                        )
                    }
                };
                self.line(&copy);
            }
            Stmt::Collective { .. } | Stmt::CollectiveTuple { .. } => {
                return Err(refuse("a Collective is block-level only"));
            }
            Stmt::ExternCall {
                decl,
                args,
                results,
                places,
            } => self.extern_stmt(*decl, args, results, places)?,
            // CireSnave 2026-12-02 (board 539): only CUDA targets spell a device-side launch
            Stmt::LaunchGrid { .. } => {
                return Err(refuse(
                    "a LaunchGrid is CUDA only and is not spelled for other targets (see Stmt::LaunchGrid)",
                ));
            }
            Stmt::LaneShuffle { .. } => {
                return Err(refuse(
                    "a LaneShuffle (a vector lane shuffle or rotate) is not spelled by this emitter",
                ));
            }
            Stmt::Mma { .. } => return Err(refuse("a Stmt::Mma is block-level only")),
            Stmt::TileLoad { .. }
            | Stmt::TileMma { .. }
            | Stmt::TileFill { .. }
            | Stmt::TileConvert { .. }
            | Stmt::TileAxpby { .. }
            | Stmt::TileShape { .. }
            | Stmt::TileStore { .. } => {
                return Err(refuse(
                    "an opaque-tile statement (TileLoad, TileMma, TileFill, TileStore, TileConvert, TileShape, TileAxpby; ROADMAP T2) is not spelled by this emitter",
                ));
            }
            Stmt::MatrixLoad { .. } => {
                return Err(refuse("a Stmt::MatrixLoad is block-level only"));
            }
            Stmt::MbarInit { .. }
            | Stmt::MbarArrive { .. }
            | Stmt::MbarArriveDrop { .. }
            | Stmt::MbarCompleteTx { .. }
            | Stmt::MbarExpectTx { .. }
            | Stmt::MbarTestWait { .. }
            | Stmt::MbarInitFence
            | Stmt::MbarInval { .. }
            | Stmt::MbarWait { .. } => {
                return Err(refuse(
                    "an mbarrier waits for another thread, and the serial C runs the threads of a block one after another",
                ));
            }
            Stmt::MatrixStore { .. } => {
                return Err(refuse("a Stmt::MatrixStore is block-level only"));
            }
            Stmt::Wgmma { .. } | Stmt::WgmmaFence | Stmt::WgmmaCommit | Stmt::WgmmaWait { .. } => {
                return Err(refuse(
                    "a wgmma is a warpgroup-wide asynchronous operation the serial C does not spell",
                ));
            }
            Stmt::MaskedSync { .. } | Stmt::MaskedCollective { .. } => {
                return Err(refuse(
                    "a barrier or collective with a member mask is lowered by an NVIDIA emitter only",
                ));
            }
            Stmt::Tcgen05MmaPair { .. } => {
                return Err(refuse(
                    "a two-block tcgen05.mma (Tcgen05MmaPair, cta_group::2) is lowered by an NVIDIA emitter only",
                ));
            }
            Stmt::Tcgen05Cp { .. } => {
                return Err(refuse(
                    "tcgen05.cp (Tcgen05Cp) is lowered by an NVIDIA emitter only",
                ));
            }
            Stmt::MmaRawDescriptor { .. } => {
                return Err(refuse(
                    "a matrix multiply given descriptor words (MmaRawDescriptor) is lowered by an NVIDIA emitter only",
                ));
            }
            Stmt::WgmmaSparse { .. } => {
                return Err(refuse(
                    "a sparse warpgroup multiply (WgmmaSparse, wgmma.mma_async.sp) is lowered by an NVIDIA emitter only",
                ));
            }
            Stmt::Tcgen05Shift { .. } => {
                return Err(refuse("tcgen05.shift (Tcgen05Shift) is not lowered here"));
            }
            Stmt::Tcgen05CommitMulticast { .. } => {
                return Err(refuse(
                    "tcgen05.commit.multicast::cluster (Tcgen05CommitMulticast) is lowered by an NVIDIA emitter only",
                ));
            }
            Stmt::Tcgen05Mma { .. }
            | Stmt::Tcgen05Commit { .. }
            | Stmt::Tcgen05Ld { .. }
            | Stmt::Tcgen05St { .. }
            | Stmt::Tcgen05Alloc { .. }
            | Stmt::Tcgen05Dealloc { .. }
            | Stmt::Tcgen05RelinquishPermit
            | Stmt::Tcgen05WaitLd
            | Stmt::Tcgen05WaitSt
            | Stmt::Tcgen05Fence { .. } => {
                return Err(refuse(
                    "tcgen05 works on tensor memory, which the serial C does not spell",
                ));
            }
            Stmt::CopyUnpack { .. } => {
                return Err(refuse(
                    "a tile-fill copy completes on an mbarrier, which the serial C cannot block a thread on",
                ));
            }
            Stmt::CopyBulkStore { .. } | Stmt::BulkCommit | Stmt::BulkWait { .. } => {
                return Err(refuse("the serial C does not lower a bulk store or its group"));
            }
            Stmt::CopyBulkReduce { .. } => {
                return Err(refuse(
                    "a reducing bulk copy (CopyBulkReduce) is lowered by an NVIDIA emitter only",
                ));
            }
            Stmt::CopyBulkCluster { .. } => {
                return Err(refuse(
                    "a bulk copy into another block (CopyBulkCluster) is lowered by an NVIDIA emitter only",
                ));
            }
            Stmt::StoreAsyncCluster { .. } => {
                return Err(refuse(
                    "a store into another block (StoreAsyncCluster) is lowered by an NVIDIA emitter only",
                ));
            }
            Stmt::AsyncCopyArrive { .. } => {
                return Err(refuse(
                    "a barrier arrival after asynchronous copies (AsyncCopyArrive) is lowered by an NVIDIA emitter only",
                ));
            }
            Stmt::MbarCluster { .. } => {
                return Err(refuse(
                    "an mbarrier operation on other blocks (MbarCluster) is lowered by an NVIDIA emitter only",
                ));
            }
            Stmt::CopyBulkMulticast { .. } => {
                return Err(refuse(
                    "a multicast bulk copy (CopyBulkMulticast) is lowered by an NVIDIA emitter only",
                ));
            }
            Stmt::CopyTensor { .. } => {
                return Err(refuse(
                    "a tensor-map copy (CopyTensor) is lowered by an NVIDIA emitter only",
                ));
            }
            Stmt::CopyTensorMulticast { .. } => {
                return Err(refuse(
                    "a multicast tensor-map copy (CopyTensorMulticast) is lowered by an NVIDIA emitter only",
                ));
            }
            Stmt::PrefetchTensor { .. } => {
                return Err(refuse(
                    "a tensor-map prefetch (PrefetchTensor) is lowered by an NVIDIA emitter only",
                ));
            }
            Stmt::CopyTensorStore { .. } => {
                return Err(refuse(
                    "a tensor-map store (CopyTensorStore) is lowered by an NVIDIA emitter only",
                ));
            }
            Stmt::GatherTensor { .. } => {
                return Err(refuse(
                    "a four-row tensor-map gather (GatherTensor) is lowered by an NVIDIA emitter only",
                ));
            }
            Stmt::ScatterTensor { .. } => {
                return Err(refuse(
                    "a four-row tensor-map scatter (ScatterTensor) is lowered by an NVIDIA emitter only",
                ));
            }
            Stmt::TensorMapReplace { .. } => {
                return Err(refuse(
                    "a tensor-map change (TensorMapReplace) is lowered by an NVIDIA emitter only",
                ));
            }
            Stmt::TensorMapFence { .. } => {
                return Err(refuse(
                    "a tensor-map fence (TensorMapFence) is lowered by an NVIDIA emitter only",
                ));
            }
            Stmt::ClusterProxyFence { .. } => {
                return Err(refuse(
                    "a cluster proxy fence (ClusterProxyFence) is lowered by an NVIDIA emitter only",
                ));
            }
            Stmt::TensorMapCopyFence { .. } => {
                return Err(refuse(
                    "a tensor-map copy and fence (TensorMapCopyFence) is lowered by an NVIDIA emitter only",
                ));
            }
            Stmt::CopyBulk { .. } => {
                return Err(refuse(
                    "a bulk copy completes on an mbarrier, which the serial C cannot block a thread on",
                ));
            }
            Stmt::Call {
                callee,
                args,
                result,
            } => self.call_stmt(*callee, args, result.as_slice())?,
            Stmt::CallTuple {
                callee,
                args,
                results,
            } => self.call_stmt(*callee, args, results)?,
        }
        Ok(())
    }

    /// `results = decl(args...)` as a C call of the declaration's **reference** kernel (ROADMAP U11 step 2): cpu-c cannot
    /// spell asm, so a declaration without a reference, or with a body of its own target (`"cpu-c"`) that it would
    /// have to honour, is refused with a typed error rather than silently replaced.
    fn extern_stmt(
        &mut self,
        decl: u32,
        args: &[unpopped::ir::ScalarExpr],
        results: &[u32],
        places: &[Place],
    ) -> Result<(), LowerError> {
        if !places.is_empty() {
            return Err(refuse(
                "an ExternCall with memory operands (ExternCall) is lowered by a target body only",
            ));
        }
        let Some(m) = self.module else {
            return Err(refuse("an ExternCall outside a module (use lower_module)"));
        };
        let d = &m.externs[decl as usize];
        if d.bodies.iter().any(|b| b.target == "cpu-c") {
            return Err(refuse(format!(
                "extern `{}` has a body for target cpu-c, which this emitter does not spell (it spells the reference)",
                d.name
            )));
        }
        let Some(reference) = d.reference else {
            return Err(refuse(format!(
                "extern `{}` has no reference body (cpu-c cannot spell asm)",
                d.name
            )));
        };
        let call_args: Vec<CallArg> = args.iter().cloned().map(CallArg::Scalar).collect();
        self.call_stmt(reference, &call_args, results)
    }

    /// `Break` or `Continue`. In a launch it must target a loop inside the current thread run: one that
    /// targets a block-level loop (a loop holding a barrier) cannot be spelled as a thread loop.
    fn escape(&mut self, is_break: bool) -> Result<(), LowerError> {
        if self.launch.is_some() && self.thread_loops == 0 {
            return Err(refuse(
                "a Break or Continue that leaves a loop holding a Barrier (the thread loop cannot spell it)",
            ));
        }
        self.line(if is_break { "break;" } else { "continue;" });
        Ok(())
    }

    /// `Return`: leave the kernel, or in a launch end this thread's run (a kernel with a barrier
    /// refuses it before this is reached).
    fn ret(&mut self) -> Result<(), LowerError> {
        if self.launch.is_some() {
            self.line("goto thread_end;");
        } else if !self.results.is_empty() {
            let stores = self.result_stores();
            self.line(&format!("{{ {stores}return 0; }}"));
        } else {
            self.line("return 0;");
        }
        Ok(())
    }

    /// The statements that store every result local through its out-pointer: `*res = l<a>; *res1 = l<b>; ...`.
    fn result_stores(&self) -> String {
        self.results
            .iter()
            .enumerate()
            .map(|(i, r)| self.result_store(&res_name(i), *r))
            .collect()
    }

    /// `results = callee(args...)` as a C call: the arguments forwarded or cast, a nonzero status returned at
    /// once, each of the callee's values bound to the caller's local of the same position.
    fn call_stmt(
        &mut self,
        callee: u32,
        args: &[CallArg],
        results: &[u32],
    ) -> Result<(), LowerError> {
        let Some(m) = self.module else {
            return Err(refuse("a Call outside a module (use lower_module)"));
        };
        let f = &m.fns[callee as usize];
        let mut actuals = self.call_actuals(f, args)?;
        actuals.extend(self.id_actuals(m)?);
        let n = self.fresh;
        self.fresh += 1;
        let rtypes = f
            .all_results()
            .map(|r| {
                let d = &f.locals[r as usize];
                ctype(d.elem, "a callee result").map(|t| (t, d.lanes))
            })
            .collect::<Result<Vec<_>, _>>()?;
        for (i, shape) in rtypes.iter().enumerate() {
            actuals.push(self.declare_return(&ret_name(n, i), *shape));
        }
        self.line(&format!(
            "int st{n} = {}({});",
            m.names[callee as usize],
            actuals.join(", ")
        ));
        self.line(&format!("if (st{n}) return st{n};"));
        for (i, dst) in results.iter().take(rtypes.len()).enumerate() {
            self.bind_return(*dst, &ret_name(n, i))?;
        }
        Ok(())
    }

    /// The thread's ids handed to a callee when the module is launched: `ThreadIdx` then `BlockIdx`, each of
    /// the three axes. The launched entry spells them from its thread loop; a callee forwards its own.
    fn id_actuals(&self, m: &ModuleCtx<'_>) -> Result<Vec<String>, LowerError> {
        if m.launch.is_none() {
            return Ok(Vec::new());
        }
        let Some(info) = self.launch else {
            return Ok(["ti0", "ti1", "ti2", "bi0", "bi1", "bi2"]
                .map(String::from)
                .to_vec());
        };
        let ids = [0u8, 1, 2]
            .map(unpopped::exec::ExecId::ThreadIdx)
            .into_iter();
        let blocks = [0u8, 1, 2].map(unpopped::exec::ExecId::BlockIdx);
        ids.chain(blocks)
            .map(|id| crate::launch::exec_c(info, id))
            .collect()
    }

    /// The C arguments of a call, in the callee's parameter order.
    fn call_actuals(&self, f: &KernelFn, args: &[CallArg]) -> Result<Vec<String>, LowerError> {
        let mut out = Vec::new();
        for (a, p) in args.iter().zip(&f.params) {
            match (a, &p.kind) {
                (CallArg::Scalar(e), ParamKind::Scalar { ty, .. }) => {
                    out.push(format!("({})({})", ctype(*ty, "a scalar")?, self.expr(e)?));
                }
                (CallArg::Struct(vals), ParamKind::Struct { fields }) => {
                    for (e, field) in vals.iter().zip(fields) {
                        let t = ctype(field.ty, "a struct field")?;
                        out.push(format!("({t})({})", self.expr(e)?));
                    }
                }
                (CallArg::Buffer(b), ParamKind::Buffer { .. }) => {
                    out.push(format!("b{b}, b{b}_shape, b{b}_stride, b{b}_base"));
                }
                (CallArg::Alloc(a), ParamKind::Buffer { .. }) if self.launch.is_some() => {
                    out.push(self.alloc_actual(*a)?);
                }
                (CallArg::Alloc(_), _) => return Err(refuse("an allocation passed to a callee")),
                _ => return Err(refuse("a call argument and its parameter differ in kind")),
            }
        }
        Ok(out)
    }

    fn nested(&mut self, b: &Block) -> Result<(), LowerError> {
        self.depth += 1;
        let r = self.block(b);
        self.depth -= 1;
        r
    }

    /// [`Self::nested`] for the body of a C loop inside a thread run, where `Break`/`Continue` are legal.
    fn nested_loop(&mut self, b: &Block) -> Result<(), LowerError> {
        self.thread_loops += 1;
        let r = self.nested(b);
        self.thread_loops -= 1;
        r
    }

    fn if_stmt(&mut self, cond: &ScalarExpr, then: &Block, els: &Block) -> Result<(), LowerError> {
        let c = self.expr(cond)?;
        self.line(&format!("if (({c}) != 0) {{"));
        self.nested(then)?;
        if els.0.is_empty() {
            self.line("}");
        } else {
            self.line("} else {");
            self.nested(els)?;
            self.line("}");
        }
        Ok(())
    }

    /// A counted loop. The counter is a 64-bit temporary the body never sees; the declared local
    /// is a fresh copy per pass, so a narrow counter type cannot overflow the loop itself.
    fn for_stmt(
        &mut self,
        local: u32,
        [start, end, step]: [&ScalarExpr; 3],
        body: &Block,
    ) -> Result<(), LowerError> {
        self.local_ctype(local)?;
        let n = self.fresh;
        self.fresh += 1;
        let (s, e, st) = (self.expr(start)?, self.expr(end)?, self.expr(step)?);
        self.line("{");
        self.depth += 1;
        self.line(&format!(
            "long long s{n} = (long long)({s}), e{n} = (long long)({e}), t{n} = (long long)({st});"
        ));
        self.line(&format!("if (t{n} == 0) return 2;"));
        self.line(&format!(
            "for (long long k{n} = s{n}; t{n} > 0 ? k{n} < e{n} : k{n} > e{n}; k{n} += t{n}) {{"
        ));
        self.depth += 1;
        self.bind_local(local, &format!("k{n}"))?;
        self.thread_loops += 1;
        let r = self.block(body);
        self.thread_loops -= 1;
        r?;
        self.depth -= 1;
        self.line("}");
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    /// The element `cp_` places after the one `place` (spelled `at`) names, unpacked if its buffer is sub-byte.
    pub(crate) fn nth_element(&self, place: &Place, at: &str) -> Result<String, LowerError> {
        let plain = || Ok(format!("(&({at}))[cp_]"));
        let Place::Logical { buffer, .. } = place else {
            return plain();
        };
        let ParamKind::Buffer { elem, .. } = &self.k.params[*buffer as usize].kind else {
            return plain();
        };
        if !unpopped::types::is_subbyte_int(*elem) {
            return plain();
        }
        let off = at
            .strip_prefix(&format!("b{buffer}["))
            .and_then(|s| s.strip_suffix(']'))
            .ok_or_else(|| {
                refuse("a sub-byte copy through an address this emitter does not unpack")
            })?;
        self.unpack_nibble(place, format!("b{buffer}[({off}) + cp_]"))
    }

    /// The element a load reads: `at` itself, or for a sub-byte buffer the field of the byte `at` indexes
    /// (`b[o]` becomes `b[o >> 1]` shifted by `4 * (o & 1)`, or `b[o >> 2]` by `2 * (o & 3)`; a signed element is
    /// sign-extended by the xor-and-subtract).
    fn unpack_nibble(&self, place: &Place, at: String) -> Result<String, LowerError> {
        let Place::Logical { buffer, .. } = place else {
            return Ok(at);
        };
        let ParamKind::Buffer { elem, .. } = &self.k.params[*buffer as usize].kind else {
            return Ok(at);
        };
        if !unpopped::types::is_subbyte_int(*elem) {
            return Ok(at);
        }
        let off = at
            .strip_prefix(&format!("b{buffer}["))
            .and_then(|s| s.strip_suffix(']'))
            .ok_or_else(|| {
                refuse("a sub-byte load through an address this emitter does not unpack")
            })?;
        // the byte shift, the mask and the sign bit of an element of a buffer holding two (4-bit) or four (2-bit) per byte
        let (log2, width) = match elem {
            ElementKind::I2 | ElementKind::U2 => (2, 2),
            _ => (1, 4),
        };
        let (last, mask) = ((1 << log2) - 1, (1 << width) - 1);
        let field =
            format!("((b{buffer}[({off}) >> {log2}] >> ((({off}) & {last}) * {width})) & {mask})");
        Ok(match elem {
            ElementKind::I4 => format!("(({field} ^ 8) - 8)"),
            ElementKind::I2 => format!("(({field} ^ 2) - 2)"),
            _ => field,
        })
    }

    /// An lvalue for `place`, after the statements that bounds-check its coordinates.
    pub(crate) fn address(&mut self, place: &Place) -> Result<String, LowerError> {
        if let Place::Ptr { local, offset } = place {
            return self.ptr_address(*local, offset);
        }
        let Place::Logical { buffer, coords } = place else {
            return self.alloc_address(place);
        };
        let n = self.fresh;
        self.fresh += 1;
        self.line(&format!("long long o{n} = b{buffer}_base;"));
        for (d, c) in coords.iter().enumerate() {
            let v = self.expr(c)?;
            self.line(&format!(
                "{{ long long c = (long long)({v}); if (c < 0 || c >= b{buffer}_shape[{d}]) return 1; o{n} += c * b{buffer}_stride[{d}]; }}"
            ));
        }
        Ok(format!("b{buffer}[o{n}]"))
    }
}

/// The caller's temporary for call `n`'s `i`-th value: `r<n>`, then `r<n>_1`, ...
fn ret_name(n: u32, i: usize) -> String {
    if i == 0 {
        format!("r{n}")
    } else {
        format!("r{n}_{i}")
    }
}

/// The leaf seam: a kernel has no `Input` leaves (the checker rejects them).
fn no_input_leaf(i: u8) -> Result<Spelling, LowerError> {
    Ok(Spelling::Declined(Decline::UnsupportedOp {
        op: DeclinedOp::Kernel,
        why: format!("an Input({i}) leaf inside a kernel; the checker rejects it"),
    }))
}

/// A literal, cast to the compute type: a bare C literal is a `double`, and a `float` expression
/// containing one would be evaluated in double and rounded once at the end.
fn literal(dtype: ElementKind, v: f64) -> Result<Spelling, LowerError> {
    Ok(match crate::nan::spell(v, dtype == ElementKind::F32) {
        Spelling::Spelled(s) if dtype == ElementKind::F32 => {
            Spelling::Spelled(format!("((float){s})"))
        }
        other => other,
    })
}

/// Infix arithmetic: a plain C operator on a float compute dtype, a wrapping integer form on an
/// integer one (C's signed overflow is undefined).
fn infix(
    dtype: ElementKind,
    op: unpopped::ir::ArithOp,
    a: String,
    b: String,
) -> Result<Spelling, LowerError> {
    if typed::is_int_compute(dtype) {
        return typed::cpu_int_arith(op, a, b, dtype);
    }
    Ok(Spelling::Spelled(format!("({a} {} {b})", op.c_operator())))
}

/// This emitter honours no schedule field (ROADMAP S2): a kernel that sets one is declined by the field's name, never run with
/// the field silently ignored.
pub(crate) fn admit_schedule(k: &KernelFn) -> Result<(), LowerError> {
    let Some(spec) = &k.schedule else {
        return Ok(());
    };
    match spec.set_fields().first() {
        Some(field) => Err(refuse(format!(
            "the kernel sets the schedule field `{}`; this emitter honours no schedule field and declines rather than ignore it",
            field.name()
        ))),
        None => Ok(()),
    }
}

/// Lower `k` to a C function. See the module docs for the contract.
pub(crate) fn lower_kernel(k: &KernelFn) -> Result<GeneratedKernel, LowerError> {
    admit_schedule(k)?;
    let name = format!("unpopped_cpu_kernel_{}", ident(&k.name));
    let text = function_text(k, (None, &name, false))?;
    Ok(GeneratedKernel::new(name, with_prelude(&k.name, &text))
        .with_interface(unpopped::kernel_interface::KernelInterface::of(k)))
}

/// The file header and the shared helpers, then `body` (one or more C functions).
pub(crate) fn with_prelude(kernel_name: &str, body: &str) -> String {
    let mut src =
        String::from("// Generated by unpopped (cpu_c kernel emitter), serial C: do not edit.\n");
    let _ = writeln!(src, "// kernel: {kernel_name}\n#include <math.h>");
    if body.contains("calloc(") {
        src.push_str("#include <stdlib.h>\n");
    }
    if body.contains("memcmp(") || body.contains("memcpy(") {
        src.push_str("#include <string.h>\n");
    }
    src.push('\n');
    src.push_str(typed::TYPED_HELPERS);
    src.push('\n');
    src.push_str(qualified::FTZ_HELPER);
    src.push('\n');
    src.push_str(&crate::narrow::helpers_for(body));
    src.push_str(body);
    src
}

/// The C function for `k` alone (signature and body), with the seams of its compute dtype. `module` is
/// the module its `Call`s resolve in; `callee` makes the function return its result through `res`.
pub(crate) fn function_text(
    k: &KernelFn,
    (module, name, callee): (Option<&ModuleCtx<'_>>, &str, bool),
) -> Result<String, LowerError> {
    // refused by name before the lowering would turn it into scalar statements
    if unpopped::kernel_tile_value::has_tile_map(&k.body) {
        return Err(refuse("Stmt::TileMap: a register fragment value"));
    }
    let resolved = k.resolve_aggregates();
    let k = &*resolved;
    admit(k, module.is_some())?;
    // a narrow compute dtype computes in `float` (operands decoded, one encode at the store: `narrow.rs`)
    let dtype = if crate::narrow::is_narrow(k.compute) {
        ElementKind::F32
    } else {
        k.compute
    };
    let tys: Vec<Ty> = crate::packed::local_types(k);
    let un = |op, x: String| cpu_unary(op, x, dtype);
    let bin = |op, a: String, b: String| kernel_binary(op, (a, b), dtype);
    let ar = |op, a: String, b: String| infix(dtype, op, a, b);
    let sel = |c, a, b| kernel_select(c, a, b, dtype);
    let fm = |a, b, c| cpu_fma(a, b, c, dtype);
    let cs = |x: String, from, spec| typed::cpu_cast(x, from, spec);
    let bc = |x: String, from, to| typed::cpu_bitcast(x, from, to);
    let tn = |t| typed::c_type(t).map(str::to_string);
    let ql = |op, operands, n| qualified::cpu_qualified(op, operands, n, dtype);
    let cst = |v| literal(dtype, v);
    let ci = |v, t| typed::cpu_const_int(v, t);
    let io = |op, t, operands: Vec<String>| typed::cpu_int_op(op, t, &operands, dtype);
    let launch = LaunchInfo::of(k);
    let local = |i: u32| local_spelling(k, launch, i);
    let ids = module.and_then(|m| m.launch).filter(|_| callee);
    let exec = |id| crate::launch::exec_spelling((launch, ids), id);
    let lowering = Lowering::builder(&no_input_leaf, &un, &bin)
        .exec(&exec)
        .arith(&ar)
        .select(&sel)
        .fma(&fm)
        .cast(&cs)
        .bitcast(&bc)
        .qualified(&ql)
        .compute_dtype(dtype)
        .type_name(&tn)
        .constant(&cst)
        .const_int(&ci)
        .int_op(&io)
        .local(&local)
        .local_types(&tys)
        .build();
    emit(k, &lowering, (module, name, callee))
}

/// A binary operator at the kernel's compute dtype: the integer spelling for an integer dtype, the float one otherwise.
fn kernel_binary(
    op: unpopped::ir::BinaryOp,
    (a, b): (String, String),
    dtype: ElementKind,
) -> Result<Spelling, LowerError> {
    if typed::is_int_compute(dtype) {
        typed::cpu_int_binary(op, a, b, dtype)
    } else {
        cpu_binary(op, a, b, dtype)
    }
}

/// How local `i` is written: a lane of a packed local is `name[lane]`, any other local is its own spelling.
fn local_spelling(
    k: &KernelFn,
    launch: Option<LaunchInfo>,
    i: u32,
) -> Result<Spelling, LowerError> {
    match crate::packed::lane_of_id(k, i) {
        Some((p, j)) => crate::launch::local_c(launch, p).map(|s| match s {
            Spelling::Spelled(s) => Spelling::Spelled(format!("{s}[{j}]")),
            declined => declined,
        }),
        None => crate::launch::local_c(launch, i),
    }
}

/// Spell the whole function with the seams `lo` carries.
fn emit(
    k: &KernelFn,
    lo: &Lowering<'_>,
    (module, name, callee): (Option<&ModuleCtx<'_>>, &str, bool),
) -> Result<String, LowerError> {
    let results: Vec<u32> = if callee {
        k.all_results().collect()
    } else {
        Vec::new()
    };
    let mut e = Emitter {
        k,
        lo,
        out: String::new(),
        depth: 1,
        fresh: 0,
        launch: LaunchInfo::of(k),
        thread_loops: 0,
        module,
        results,
    };
    let mut res_types = Vec::new();
    for r in e.results.clone() {
        let t = e.local_ctype(r)?;
        // a packed result is declared with the other packed locals
        if e.packed_local(r).is_none() {
            e.line(&format!("{t} l{r} = 0;"));
        }
        res_types.push(t);
    }
    match e.launch {
        Some(info) => e.launched_body(info)?,
        None => e.body()?,
    }
    let store = match e.result_stores() {
        s if s.is_empty() => String::new(),
        s => format!("    {}\n", s.trim_end()),
    };
    let sig = signature(
        k,
        name,
        (
            callee && module.is_some_and(|m| m.launch.is_some()),
            &res_types,
        ),
    )?;
    if crate::dynamic::dynamic_allocs(k).is_empty() {
        return Ok(format!("{sig} {{\n{}{store}    return 0;\n}}\n", e.out));
    }
    // a dynamic-extent allocation: the body takes its arrays, the entry point makes them (`dynamic.rs`)
    let body = format!("{}{store}", e.out);
    crate::dynamic::compose(k, (name, callee), (&sig, &body), &res_types)
}

impl Emitter<'_> {
    /// The scalar-parameter bindings, then the program.
    fn body(&mut self) -> Result<(), LowerError> {
        for (i, p) in self.k.params.iter().enumerate() {
            for (n, ty, local) in scalar_args(i, p) {
                let t = ctype(ty, "a scalar")?;
                self.line(&format!("{t} l{local} = {n};"));
            }
        }
        self.declare_serial_packed()?;
        self.declare_pointers()?;
        let body = &self.k.body;
        self.block(body)
    }
}

/// A kernel's `Select`: at a float compute type the condition is tested `!= 0` at its own C type, as an `If` tests it.
fn kernel_select(
    c: String,
    a: String,
    b: String,
    dtype: ElementKind,
) -> Result<Spelling, LowerError> {
    let t = match dtype {
        ElementKind::F32 | ElementKind::F32Strict => "float",
        ElementKind::F64 => "double",
        _ => return cpu_select(c, a, b, dtype),
    };
    Ok(Spelling::Spelled(format!(
        "((({c}) != 0) ? ({t})({a}) : ({t})({b}))"
    )))
}
