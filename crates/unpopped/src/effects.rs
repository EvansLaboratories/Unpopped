// SPDX-License-Identifier: MIT OR Apache-2.0
//! What a kernel touches and orders (ROADMAP U2b; D6 of `docs/options-u2-lift-declines.md`).
//!
//! [`effects`] walks one [`KernelFn`]; [`module_effects`] also follows its calls and launches. Both
//! are **may** analyses over the statements: every branch counts, indices are not looked at, and a
//! storage a statement could reach is reported even if no execution reaches it. They are meant for
//! a kernel that passed `check_kernel` or `check_module`; on an unchecked one they do not panic, but
//! the answer means nothing.
//!
//! Not to be confused with [`crate::kernel::Effects`], which is what an opaque extern *declares*.

use std::collections::{BTreeMap, BTreeSet};

use crate::exec::Scope;
use crate::ir::ScalarExpr;
use crate::kernel::{
    Block, CallArg, CollectiveKind, KernelFn, Module, Place, PrintPart, PtrBase, PtrExpr, Stmt,
    TileShapeOp,
};
use crate::kernel_extern_pure::address_exprs;
use crate::types::map_children;

/// A piece of storage a kernel can name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Storage {
    /// Buffer parameter by index into [`KernelFn::params`] (any device's copy of it).
    Buffer(u32),
    /// Allocation by index into [`KernelFn::allocs`].
    Alloc(u32),
}

/// What a kernel may do. Registers (locals) are not storage and are not reported.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct KernelEffects {
    /// Storage that may be read.
    pub reads: BTreeSet<Storage>,
    /// Storage that may be written.
    pub writes: BTreeSet<Storage>,
    /// Storage that may be accessed atomically (also listed in `reads` and `writes` as it applies).
    pub atomics: BTreeSet<Storage>,
    /// Scopes of the `Barrier` statements and of externs declared `sync`.
    pub barriers: Vec<Scope>,
    /// Scopes of the collectives.
    pub collectives: Vec<Scope>,
    /// Some other statement orders or waits: a fence, an `mbarrier` operation, a commit or wait of
    /// an asynchronous group, or a grid dependency.
    pub ordering: bool,
    /// Functions called, including a collective's combine function (indices into [`Module::fns`]).
    pub calls: BTreeSet<u32>,
    /// Functions launched as new grids.
    pub launches: BTreeSet<u32>,
    /// Extern declarations called (indices into [`Module::externs`]).
    pub externs: BTreeSet<u32>,
    /// An extern declared `volatile` is called. Only [`module_effects`] can know this.
    pub volatile: bool,
    /// A `Stmt::Trap` may end the launch.
    pub traps: bool,
    /// A `Stmt::Print` may write to the output channel.
    pub prints: bool,
}

/// A call or launch site, kept to map the callee's storage onto the caller's.
type Site<'a> = (u32, &'a [CallArg]);

struct Walk<'a> {
    out: KernelEffects,
    sites: Vec<Site<'a>>,
    /// Every base each pointer local can be set to.
    pointers: BTreeMap<u32, BTreeSet<Storage>>,
}

/// The effects of `k`'s own statements. A call, launch or extern is listed by index and what it does
/// is **not** included: use [`module_effects`] for that.
#[must_use]
pub fn effects(k: &KernelFn) -> KernelEffects {
    walk(&k.resolve_aggregates()).out
}

/// The effects of function `entry` of `m`, with everything it calls or launches, in `entry`'s own
/// storage: a callee's buffer parameter is the argument passed to it, and a callee's own allocations
/// are left out (no one else can name them). `None` when `entry` is not in the module.
#[must_use]
pub fn module_effects(m: &Module, entry: u32) -> Option<KernelEffects> {
    // view elements become the allocation elements they are before anything is collected
    let resolved: Vec<_> = m.fns.iter().map(KernelFn::resolve_aggregates).collect();
    let walks: Vec<Walk> = resolved.iter().map(|f| walk(f)).collect();
    let slots: Vec<Vec<crate::kernel::PointerSlot>> =
        resolved.iter().map(|f| f.pointer_slots()).collect();
    let mut all: Vec<KernelEffects> = walks.iter().map(|w| w.out.clone()).collect();
    for e in &mut all {
        for decl in e.externs.clone() {
            let Some(d) = m.externs.get(decl as usize) else {
                continue;
            };
            e.volatile |= d.effects.volatile;
            if let Some(s) = d.effects.sync {
                add_scope(&mut e.barriers, s);
            }
        }
    }
    // A fixed point rather than a recursion, because launches may be recursive. The sets only grow
    // and are bounded by the module, so it ends.
    let mut changed = true;
    while changed {
        changed = false;
        for (f, w) in walks.iter().enumerate() {
            let mut next = all[f].clone();
            for (callee, args) in &w.sites {
                if let Some(c) = all.get(*callee as usize) {
                    absorb(
                        &mut next,
                        c,
                        (args, &w.pointers),
                        (&slots[*callee as usize], &resolved[f].groups),
                    );
                }
            }
            if next != all[f] {
                all[f] = next;
                changed = true;
            }
        }
    }
    all.into_iter().nth(entry as usize)
}

fn add_scope(v: &mut Vec<Scope>, s: Scope) {
    if !v.contains(&s) {
        v.push(s);
    }
}

fn absorb(
    into: &mut KernelEffects,
    callee: &KernelEffects,
    (args, pointers): (&[CallArg], &BTreeMap<u32, BTreeSet<Storage>>),
    (slots, groups): (&[crate::kernel::PointerSlot], &[crate::kernel::LocalGroup]),
) {
    let map = |from: &BTreeSet<Storage>, to: &mut BTreeSet<Storage>| {
        for s in from {
            let Storage::Buffer(p) = s else { continue };
            // a slot past the parameters is a pointer field: the caller's group member names it
            let field = slots.iter().find(|x| x.slot == *p && x.field.is_some());
            let arg = field.map_or_else(
                || args.get(*p as usize).cloned(),
                |x| {
                    let CallArg::Group(g) = args.get(x.param as usize)? else {
                        return None;
                    };
                    let member = *groups.get(*g as usize)?.locals.get(x.field? as usize)?;
                    Some(CallArg::Ptr(member))
                },
            );
            match arg.as_ref() {
                Some(CallArg::Buffer(b)) => to.insert(Storage::Buffer(*b)),
                Some(CallArg::Alloc(a)) => to.insert(Storage::Alloc(*a)),
                // a pointer argument: whatever the caller's pointer may name
                Some(CallArg::Ptr(l)) => {
                    let named = pointers.get(l).into_iter().flatten().copied();
                    let before = to.len();
                    to.extend(named);
                    to.len() != before
                }
                _ => false,
            };
        }
    };
    map(&callee.reads, &mut into.reads);
    map(&callee.writes, &mut into.writes);
    map(&callee.atomics, &mut into.atomics);
    for s in &callee.barriers {
        add_scope(&mut into.barriers, *s);
    }
    for s in &callee.collectives {
        add_scope(&mut into.collectives, *s);
    }
    into.ordering |= callee.ordering;
    into.traps |= callee.traps;
    into.prints |= callee.prints;
    into.volatile |= callee.volatile;
    into.calls.extend(&callee.calls);
    into.launches.extend(&callee.launches);
    into.externs.extend(&callee.externs);
}

fn walk(k: &KernelFn) -> Walk<'_> {
    let mut sets = Vec::new();
    pointer_sets(&k.body, &mut sets);
    let pointers = pointer_storage(k, &sets);
    let mut w = Walk {
        out: KernelEffects::default(),
        sites: Vec::new(),
        pointers,
    };
    w.block(&k.body);
    w
}

/// The storage each pointer local, and each pointer array, may name over all its assignments.
fn pointer_storage(k: &KernelFn, sets: &PointerSets<'_>) -> BTreeMap<u32, BTreeSet<Storage>> {
    let mut pointers: BTreeMap<u32, BTreeSet<Storage>> = BTreeMap::new();
    // a pointer parameter names its own slot, which a caller's argument fills (`absorb`)
    for s in k.pointer_slots() {
        pointers
            .entry(s.local)
            .or_default()
            .insert(Storage::Buffer(s.slot));
    }
    let mut changed = true;
    while changed {
        changed = false;
        for (local, value) in sets {
            let from = match *value {
                Err(from) => bases(&pointers, from),
                Ok(value) => value_storage(k, &pointers, *local, value),
            };
            let set = pointers.entry(*local).or_default();
            for s in from {
                changed |= set.insert(s);
            }
        }
    }
    pointers
}

/// The storage the value of a `SetPtr` of `local` may name.
fn value_storage(
    k: &KernelFn,
    pointers: &BTreeMap<u32, BTreeSet<Storage>>,
    local: u32,
    value: &PtrExpr,
) -> Vec<Storage> {
    let storage = |b: PtrBase| match b {
        PtrBase::Buffer(b) => Storage::Buffer(b),
        PtrBase::Alloc(a) | PtrBase::Peer { alloc: a, .. } => Storage::Alloc(a),
    };
    match value {
        PtrExpr::Base { base, .. } | PtrExpr::ByteView { base, .. } => vec![storage(*base)],
        PtrExpr::FromArray { array, .. } => crate::kernel_check::pointer::array_targets(k, *array)
            .into_iter()
            .filter(|b| matches!(b, PtrBase::Buffer(_)))
            .map(storage)
            .collect(),
        // another block's copy of the same allocation: the same storage name, the block being a run-time value
        PtrExpr::Offset { from, .. } | PtrExpr::Peer { from, .. } => bases(pointers, *from),
        PtrExpr::Select { then, els, .. } => {
            let mut v = bases(pointers, *then);
            v.extend(bases(pointers, *els));
            v
        }
        PtrExpr::Element { array, .. } => bases(pointers, *array),
        // an integer may name any memory of the pointee the space takes
        PtrExpr::FromInt { .. } => k.locals.get(local as usize).map_or_else(Vec::new, |d| {
            d.pointer.map_or_else(Vec::new, |space| {
                crate::kernel_check::pointer::int_targets(k, d.elem, space)
                    .into_iter()
                    .map(storage)
                    .collect()
            })
        }),
    }
}

fn bases(p: &BTreeMap<u32, BTreeSet<Storage>>, local: u32) -> Vec<Storage> {
    p.get(&local).into_iter().flatten().copied().collect()
}

/// Every assignment to a pointer or to an element of a pointer array: `Ok` a `SetPtr` value, `Err` the local a
/// `StorePtr` copies.
type PointerSets<'a> = Vec<(u32, Result<&'a PtrExpr, u32>)>;

fn pointer_sets<'a>(b: &'a Block, out: &mut PointerSets<'a>) {
    for st in &b.0 {
        match st {
            Stmt::SetPtr { local, value } => out.push((*local, Ok(value))),
            Stmt::StorePtr { array, from, .. } => out.push((*array, Err(*from))),
            Stmt::If { then, els, .. } => {
                pointer_sets(then, out);
                pointer_sets(els, out);
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => pointer_sets(body, out),
            _ => {}
        }
    }
}

impl<'a> Walk<'a> {
    fn roots(&self, p: &Place) -> Vec<Storage> {
        match p {
            Place::Logical { buffer, .. }
            | Place::Raw { buffer, .. }
            | Place::Peer { buffer, .. }
            | Place::Multicast { buffer, .. } => vec![Storage::Buffer(*buffer)],
            Place::Alloc { alloc, .. }
            | Place::AllocRaw { alloc, .. }
            | Place::ClusterPeer { alloc, .. } => vec![Storage::Alloc(*alloc)],
            Place::Ptr { local, .. } | Place::PtrBytes { local, .. } => {
                bases(&self.pointers, *local)
            }
            // a view element is rewritten into its allocation element before this walk; one that was not is refused by
            // `check_kernel`
            Place::View { .. } | Place::Tile { .. } => Vec::new(),
        }
    }

    fn read(&mut self, p: &Place) {
        let r = self.roots(p);
        self.out.reads.extend(r);
    }

    fn write(&mut self, p: &Place) {
        let r = self.roots(p);
        self.out.writes.extend(r);
    }

    fn atomic(&mut self, p: &Place) {
        let r = self.roots(p);
        self.out.atomics.extend(r);
    }

    fn rmw(&mut self, p: &Place) {
        self.read(p);
        self.write(p);
        self.atomic(p);
    }

    /// A tile read through a tensor map: the map itself, and the buffer it describes.
    fn tensor_read(&mut self, buffer: u32, map: &Place, coords: &[ScalarExpr]) {
        self.read(map);
        self.read(&Place::Logical {
            buffer,
            coords: coords.to_vec(),
        });
    }

    fn read_alloc(&mut self, a: u32) {
        self.out.reads.insert(Storage::Alloc(a));
    }

    fn write_alloc(&mut self, a: u32) {
        self.out.writes.insert(Storage::Alloc(a));
    }

    fn collective(&mut self, kind: &CollectiveKind, scope: Scope) {
        add_scope(&mut self.out.collectives, scope);
        if let CollectiveKind::ReduceWith { combine } | CollectiveKind::ScanWith { combine } = kind
        {
            self.out.calls.insert(*combine);
            self.sites.push((*combine, &[]));
        }
    }

    /// The `ExternPure` calls in `e`. Only the expressions a checked kernel may hold one in are
    /// passed here (the values and conditions `hoist_extern_pure` rewrites).
    fn pure_calls(&mut self, e: &ScalarExpr) {
        if let ScalarExpr::ExternPure { decl, .. } = e {
            self.out.externs.insert(*decl);
        }
        let _ = map_children::<std::convert::Infallible>(e, &mut |c| {
            self.pure_calls(c);
            Ok(c.clone())
        });
    }

    fn block(&mut self, b: &'a Block) {
        for st in &b.0 {
            self.stmt(st);
        }
    }

    // No wildcard arm: a new statement must say here what it does.
    fn stmt(&mut self, st: &'a Stmt) {
        if let Stmt::Let { init: value, .. }
        | Stmt::Assign { value, .. }
        | Stmt::Store { value, .. }
        | Stmt::MarkedStore { value, .. }
        | Stmt::AtomicStore { value, .. }
        | Stmt::StoreAsyncCluster { value, .. }
        | Stmt::MaskedStore { value, .. }
        | Stmt::If { cond: value, .. }
        | Stmt::While { cond: value, .. } = st
        {
            self.pure_calls(value);
        }
        for e in address_exprs(st) {
            self.pure_calls(e);
        }
        if let Stmt::For {
            start, end, step, ..
        } = st
        {
            for bound in [start, end, step] {
                self.pure_calls(bound);
            }
        }
        match st {
            Stmt::Trap => self.out.traps = true,
            // lowered by `resolve_aggregates` before this walk
            Stmt::TileBind { .. } | Stmt::TileMap { .. } => {}
            Stmt::Sleep { nanos } => self.pure_calls(nanos),
            Stmt::ReadCounter { .. } | Stmt::WorkRequest { .. } | Stmt::GridRegisters { .. } => {}
            Stmt::StreamKShare {
                tiles,
                iters_per_tile,
                ..
            } => {
                self.pure_calls(tiles);
                self.pure_calls(iters_per_tile);
            }
            Stmt::LaneShuffle { values, .. } => {
                values.iter().for_each(|v| self.pure_calls(v));
            }
            Stmt::LetGroup { value, .. } | Stmt::AssignGroup { value, .. } => {
                self.pure_calls(value);
            }
            Stmt::StoreAggregate {
                buffer,
                byte_offset,
                value,
                ..
            } => {
                self.out.writes.insert(Storage::Buffer(*buffer));
                self.pure_calls(byte_offset);
                self.pure_calls(value);
            }
            Stmt::LoadGroup {
                buffer,
                byte_offset,
                ..
            } => {
                self.out.reads.insert(Storage::Buffer(*buffer));
                self.pure_calls(byte_offset);
            }
            Stmt::Print { parts } => {
                self.out.prints = true;
                for part in parts {
                    if let PrintPart::Value(v) = part {
                        self.pure_calls(v);
                    }
                }
            }
            Stmt::Let { .. }
            | Stmt::SetPtr { .. }
            | Stmt::StorePtr { .. }
            | Stmt::PtrToInt { .. }
            | Stmt::PtrCompare { .. }
            | Stmt::Assign { .. }
            | Stmt::Break
            | Stmt::Continue
            | Stmt::Return
            | Stmt::Assume { .. }
            | Stmt::LaneFact { .. }
            | Stmt::ScheduleHint { .. }
            | Stmt::RegisterBudget { .. }
            | Stmt::Tcgen05RelinquishPermit
            | Stmt::Tcgen05Alloc { .. }
            | Stmt::Tcgen05Dealloc { .. } => {}
            Stmt::Load { place, .. }
            | Stmt::MarkedLoad { place, .. }
            | Stmt::MaskedLoad { place, .. }
            | Stmt::MarkedMaskedLoad { place, .. }
            | Stmt::MulticastLoadReduce { place, .. }
            // rewritten into lane accesses before the effects are read; a malformed one names its place
            | Stmt::LoadLanes { place, .. } => self.read(place),
            Stmt::Store { place, .. }
            | Stmt::MarkedStore { place, .. }
            | Stmt::MaskedStore { place, .. }
            | Stmt::StoreLanes { place, .. } => self.write(place),
            // which entry is used is not known here, so every one is
            Stmt::BindlessLoad {
                table,
                handle,
                coords,
                ..
            } => {
                self.pure_calls(handle);
                for &buffer in table {
                    self.read(&Place::Logical {
                        buffer,
                        coords: coords.clone(),
                    });
                }
            }
            Stmt::BindlessStore {
                table,
                handle,
                coords,
                value,
                ..
            } => {
                self.pure_calls(handle);
                self.pure_calls(value);
                for &buffer in table {
                    self.write(&Place::Logical {
                        buffer,
                        coords: coords.clone(),
                    });
                }
            }
            // reads the buffer's shape, not a texel
            Stmt::ImageQuery { .. } => {}
            Stmt::ReleaseAsyncGlobal {
                kind, place, value, ..
            } => {
                for e in value {
                    self.pure_calls(e);
                }
                if matches!(kind, crate::kernel::ReleaseAsyncKind::Add) {
                    self.rmw(place);
                } else {
                    self.write(place);
                }
            }
            Stmt::SurfaceStore {
                buffer,
                coords,
                layer,
                value,
                ..
            } => {
                for e in layer.iter().chain(coords).chain(value) {
                    self.pure_calls(e);
                }
                self.write(&Place::Logical {
                    buffer: *buffer,
                    coords: layer.iter().chain(coords).cloned().collect(),
                });
            }
            Stmt::Sample {
                buffer,
                coords,
                layer,
                ..
            } => self.read(&Place::Logical {
                buffer: *buffer,
                coords: layer.iter().chain(coords).cloned().collect(),
            }),
            Stmt::MatVec {
                out,
                matrix,
                input,
                bias,
                ..
            } => {
                for p in [Some(matrix), Some(input), bias.as_ref()]
                    .into_iter()
                    .flatten()
                {
                    self.read(p);
                }
                self.write(out);
            }
            Stmt::OuterAccumulate {
                matrix, row, col, ..
            } => {
                self.read(row);
                self.read(col);
                self.rmw(matrix);
            }
            Stmt::If { then, els, .. } => {
                self.block(then);
                self.block(els);
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => self.block(body),
            Stmt::Barrier { scope, .. } => add_scope(&mut self.out.barriers, *scope),
            Stmt::MaskedSync { .. } => add_scope(&mut self.out.barriers, Scope::Subgroup),
            Stmt::MaskedCollective { kind, .. } => self.collective(kind, Scope::Subgroup),
            Stmt::AtomicRmw { place, .. }
            | Stmt::AtomicRmwL2 { place, .. }
            | Stmt::AtomicCas { place, .. }
            | Stmt::AtomicCasWeak { place, .. } => self.rmw(place),
            Stmt::AtomicLoad { place, .. } => {
                self.read(place);
                self.atomic(place);
            }
            Stmt::AtomicStore { place, .. } => {
                self.write(place);
                self.atomic(place);
            }
            Stmt::GridDepWait
            | Stmt::GridDepLaunchDependents
            | Stmt::Fence { .. }
            | Stmt::ProxyFence { .. }
            | Stmt::ClusterProxyFence { .. }
            | Stmt::TensorMapFence { .. }
            | Stmt::WgmmaFence
            | Stmt::ActiveMask { .. }
            | Stmt::WgmmaCommit
            | Stmt::WgmmaWait { .. }
            | Stmt::Tcgen05WaitLd
            | Stmt::Tcgen05WaitSt
            | Stmt::Tcgen05Fence { .. }
            | Stmt::AsyncCommit
            | Stmt::AsyncWait { .. }
            | Stmt::BulkCommit
            | Stmt::BulkWait { .. } => self.out.ordering = true,
            Stmt::Collective { kind, scope, .. } | Stmt::CollectiveTuple { kind, scope, .. } => {
                self.collective(kind, *scope);
            }
            Stmt::Mma {
                a, b, c, d, extra, ..
            } => {
                for x in [a, b, c].into_iter().chain(extra) {
                    self.read_alloc(*x);
                }
                self.write_alloc(*d);
            }
            Stmt::MatrixLoad { src, dst, .. } => {
                self.read(src);
                self.write_alloc(*dst);
            }
            Stmt::MatrixStore { dst, src, .. } => {
                self.read_alloc(*src);
                self.write(dst);
            }
            Stmt::MbarInit { bar, .. } | Stmt::MbarInval { bar } => {
                self.write(bar);
                self.out.ordering = true;
            }
            Stmt::MbarArrive { bar, .. }
            | Stmt::MbarArriveDrop { bar }
            | Stmt::MbarCompleteTx { bar, .. }
            | Stmt::MbarExpectTx { bar, .. }
            | Stmt::Tcgen05Commit { bar }
            | Stmt::Tcgen05CommitMulticast { bar, .. }
            | Stmt::MbarCluster { bar, .. }
            | Stmt::AsyncCopyArrive { bar, .. } => {
                self.rmw(bar);
                self.out.ordering = true;
            }
            Stmt::MbarInitFence => self.out.ordering = true,
            Stmt::MbarWait { bar, .. } | Stmt::MbarTestWait { bar, .. } => {
                self.read(bar);
                self.atomic(bar);
                self.out.ordering = true;
            }
            Stmt::TileLoad { d, src, .. } => {
                self.read(src);
                self.write_alloc(*d);
            }
            Stmt::TileMma { d, a, b, c } => {
                for x in [a, b, c] {
                    self.read_alloc(*x);
                }
                self.write_alloc(*d);
            }
            Stmt::TileFill { d, .. } => self.write_alloc(*d),
            Stmt::TileShape { d, op } => {
                match op {
                    TileShapeOp::Slice { a, .. }
                    | TileShapeOp::Flip { a, .. }
                    | TileShapeOp::Reshape { a } => self.read_alloc(*a),
                    TileShapeOp::Concat { a, b, .. }
                    | TileShapeOp::Interleave { a, b, .. }
                    | TileShapeOp::Gather { a, index: b, .. } => {
                        self.read_alloc(*a);
                        self.read_alloc(*b);
                    }
                    TileShapeOp::Arange { .. } => {}
                }
                self.write_alloc(*d);
            }
            Stmt::TileAxpby { d, x, .. } => {
                self.read_alloc(*x);
                self.read_alloc(*d);
                self.write_alloc(*d);
            }
            Stmt::TileConvert { d, a } => {
                self.read_alloc(*a);
                self.write_alloc(*d);
            }
            Stmt::TileStore { a, dst, .. } => {
                self.read_alloc(*a);
                self.write(dst);
            }
            // `D` is read too: `scale_d` is a runtime value.
            Stmt::Wgmma {
                a, b, d, a_regs, ..
            } => {
                match a_regs {
                    Some(r) => self.read_alloc(*r),
                    None => self.read(a),
                }
                self.read(b);
                self.read_alloc(*d);
                self.write_alloc(*d);
            }
            Stmt::Tcgen05Mma {
                a,
                b,
                d,
                block_scale,
                a_tmem,
                ..
            } => {
                match a_tmem {
                    Some(t) => self.read_alloc(t.alloc),
                    None => self.read(a),
                }
                self.read(b);
                if let Some(bs) = block_scale {
                    self.read_alloc(bs.sfa);
                    self.read_alloc(bs.sfb);
                }
                self.read_alloc(*d);
                self.write_alloc(*d);
            }
            Stmt::Tcgen05MmaPair {
                a,
                b,
                d,
                a_tmem,
                block_scale,
                ..
            } => {
                match a_tmem {
                    Some(t) => self.read_alloc(t.alloc),
                    None => self.read(a),
                }
                self.read(b);
                if let Some(bs) = block_scale {
                    self.read_alloc(bs.sfa);
                    self.read_alloc(bs.sfb);
                }
                self.read_alloc(*d);
                self.write_alloc(*d);
            }
            Stmt::Tcgen05Cp { src, d, .. } => {
                self.read(src);
                self.write_alloc(*d);
            }
            Stmt::MmaRawDescriptor { op, a_desc, b_desc } => {
                for word in [a_desc, b_desc].into_iter().flatten() {
                    self.pure_calls(word);
                }
                self.stmt(op);
            }
            Stmt::WgmmaSparse { op, meta, .. } => {
                self.pure_calls(meta);
                self.stmt(op);
            }
            Stmt::Tcgen05Shift { d, .. } => {
                self.read_alloc(*d);
                self.write_alloc(*d);
            }
            Stmt::Tcgen05Ld {
                src,
                dst,
                red,
                compress,
                ..
            } => {
                self.read_alloc(*src);
                self.write_alloc(*dst);
                if let Some(r) = red {
                    self.write_alloc(r.dst);
                }
                if let Some(c) = compress {
                    self.write_alloc(c.mdata);
                }
            }
            Stmt::Tcgen05St { dst, src, .. } => {
                self.read_alloc(*src);
                self.write_alloc(*dst);
            }
            Stmt::CopyAsync { dst, src, .. } | Stmt::CopyBulkStore { dst, src, .. } => {
                self.read(src);
                self.write(dst);
            }
            Stmt::CopyBulkReduce { dst, src, .. } => {
                self.read(src);
                self.rmw(dst);
            }
            Stmt::CopyBulkCluster {
                dst, src, op, bar, ..
            } => {
                self.read(src);
                if op.is_some() {
                    self.rmw(dst);
                } else {
                    self.write(dst);
                }
                self.rmw(bar);
                self.out.ordering = true;
            }
            Stmt::StoreAsyncCluster { dst, op, bar, .. } => {
                if op.is_some() {
                    self.rmw(dst);
                } else {
                    self.write(dst);
                }
                self.rmw(bar);
                self.out.ordering = true;
            }
            Stmt::CopyBulk { dst, src, bar, .. }
            | Stmt::CopyBulkMulticast { dst, src, bar, .. }
            | Stmt::CopyUnpack { dst, src, bar, .. } => {
                self.read(src);
                self.write(dst);
                self.rmw(bar);
                self.out.ordering = true;
            }
            Stmt::CopyTensor {
                dst,
                src,
                map,
                coords,
                bar,
                ..
            }
            | Stmt::CopyTensorMulticast {
                dst,
                src,
                map,
                coords,
                bar,
                ..
            } => {
                self.tensor_read(*src, map, coords);
                self.write(dst);
                self.rmw(bar);
                self.out.ordering = true;
            }
            Stmt::PrefetchTensor {
                src, map, coords, ..
            } => self.tensor_read(*src, map, coords),
            Stmt::PrefetchBulk { src, .. } => self.read(src),
            Stmt::Prefetch { src, .. } => self.read(src),
            Stmt::TensorMapReplace { map, .. } => self.write(map),
            Stmt::CopyTensorStore {
                dst,
                map,
                coords,
                src,
                reduce,
                ..
            } => {
                self.read(map);
                self.read(src);
                let tensor = Place::Logical {
                    buffer: *dst,
                    coords: coords.clone(),
                };
                if reduce.is_some() {
                    self.rmw(&tensor);
                } else {
                    self.write(&tensor);
                }
            }
            Stmt::GatherTensor {
                dst,
                src,
                map,
                col,
                rows,
                bar,
            } => {
                self.tensor_read(*src, map, &four_rows(col, rows));
                self.write(dst);
                self.rmw(bar);
                self.out.ordering = true;
            }
            Stmt::ScatterTensor {
                dst,
                map,
                col,
                rows,
                src,
            } => {
                self.read(map);
                self.read(src);
                self.write(&Place::Logical {
                    buffer: *dst,
                    coords: four_rows(col, rows),
                });
            }
            Stmt::TensorMapCopyFence { dst, src, .. } => {
                self.read(src);
                self.write(dst);
                self.out.ordering = true;
            }
            Stmt::Call { callee, args, .. } | Stmt::CallTuple { callee, args, .. } => {
                self.out.calls.insert(*callee);
                self.sites.push((*callee, args));
            }
            Stmt::LaunchGrid { callee, args, .. } => {
                self.out.launches.insert(*callee);
                self.sites.push((*callee, args));
            }
            Stmt::ExternCall { decl, places, .. } => {
                self.out.externs.insert(*decl);
                // the declaration is not in reach here, so each memory operand counts as read and written
                for p in places {
                    self.read(p);
                    self.write(p);
                }
            }
        }
    }
}

/// The coordinates of a four-row tensor copy as one list: the column, then the four rows.
fn four_rows(col: &ScalarExpr, rows: &[ScalarExpr; 4]) -> Vec<ScalarExpr> {
    std::iter::once(col).chain(rows).cloned().collect()
}
