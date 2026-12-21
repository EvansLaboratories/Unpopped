// SPDX-License-Identifier: MIT OR Apache-2.0
//! Buffer roles from use (ROADMAP U19 slice 5). C marks a read-only buffer `const`, but real code often does not (`half* q`
//! that the kernel only reads), and a role of `ReadWrite` everywhere hides what the kernel does from the checker: its
//! barrier-uniformity rule treats a load from a buffer no statement writes as uniform when the index is, which the decode
//! kernel's `block_valid_mask[bx]` early exit needs. After the body is built, a non-`const` buffer **no statement stores to**
//! becomes `Read`. The scan knows only the statements the walker emits; any other kind keeps every role as declared.

use std::collections::BTreeSet;
use unpopped::kernel::{Block, BufferRole, KernelFn, ParamKind, Place, Stmt};

/// Collect the buffers written by `b`. `false` if `b` holds a statement the scan does not understand.
fn writes(b: &Block, out: &mut BTreeSet<u32>) -> bool {
    let mut known = true;
    for s in &b.0 {
        match s {
            Stmt::Store { place, .. }
            | Stmt::MarkedStore { place, .. }
            | Stmt::AtomicStore { place, .. }
            | Stmt::AtomicRmw { place, .. }
            | Stmt::AtomicRmwL2 { place, .. }
            | Stmt::AtomicCas { place, .. }
            | Stmt::AtomicCasWeak { place, .. } => {
                if let Place::Logical { buffer, .. } | Place::Raw { buffer, .. } = place {
                    out.insert(*buffer);
                } else if !matches!(place, Place::Alloc { .. } | Place::AllocRaw { .. }) {
                    known = false;
                }
            }
            Stmt::If { then, els, .. } => {
                known &= writes(then, out);
                known &= writes(els, out);
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => known &= writes(body, out),
            Stmt::Let { .. }
            | Stmt::Assign { .. }
            | Stmt::Load { .. }
            | Stmt::MarkedLoad { .. }
            | Stmt::MarkedMaskedLoad { .. }
            | Stmt::AtomicLoad { .. }
            | Stmt::Barrier { .. }
            | Stmt::CopyAsync { .. }
            | Stmt::AsyncCommit
            | Stmt::AsyncWait { .. }
            | Stmt::Collective { .. }
            | Stmt::GridDepWait
            | Stmt::GridDepLaunchDependents
            | Stmt::ProxyFence { .. }
            | Stmt::ClusterProxyFence { .. }
            | Stmt::Return
            | Stmt::Break
            | Stmt::Continue => {}
            _ => known = false,
        }
    }
    known
}

/// The stores to each buffer parameter in `b`, all routes counted (`None` entry never: an unknown statement is the caller's).
fn store_counts(b: &Block, out: &mut std::collections::BTreeMap<u32, usize>) {
    for s in &b.0 {
        match s {
            Stmt::Store { place, .. }
            | Stmt::MarkedStore { place, .. }
            | Stmt::AtomicStore { place, .. }
            | Stmt::AtomicRmw { place, .. }
            | Stmt::AtomicRmwL2 { place, .. }
            | Stmt::AtomicCas { place, .. }
            | Stmt::AtomicCasWeak { place, .. } => {
                if let Place::Logical { buffer, .. } | Place::Raw { buffer, .. } = place {
                    *out.entry(*buffer).or_default() += 1;
                }
            }
            Stmt::If { then, els, .. } => {
                store_counts(then, out);
                store_counts(els, out);
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => store_counts(body, out),
            _ => {}
        }
    }
}

/// A kernel that reads a buffer through a caller-stated struct layout may write it only through the layout's own stores
/// (a field, a field's array element, a whole struct; `layout_stores` counts what the walker emitted that way), never by any
/// other route (a pointer decayed from a field, a raw cast pointer into the same bytes, an atomic, a helper, a `memcpy`): the
/// scan cannot tell whether those overlap a field. A statement the scan does not know refuses too.
pub(super) fn refuse_layout_writes(
    k: &KernelFn,
    layout_read: &BTreeSet<u32>,
    layout_stores: &std::collections::BTreeMap<u32, usize>,
) -> Result<(), String> {
    if layout_read.is_empty() {
        return Ok(());
    }
    let mut written = BTreeSet::new();
    if !writes(&k.body, &mut written) {
        return Err(
            "a struct layout in a kernel with a statement whose writes are not known".into(),
        );
    }
    let mut counts = std::collections::BTreeMap::new();
    store_counts(&k.body, &mut counts);
    let stray = layout_read.intersection(&written).find(|b| {
        counts.get(*b).copied().unwrap_or(0) != layout_stores.get(*b).copied().unwrap_or(0)
    });
    match stray {
        None => Ok(()),
        Some(i) => Err(format!(
            "a write to the buffer `{}`, which is read through a struct layout, by a route other than a field or whole-struct store through that layout (struct stores are not lifted)",
            k.params.get(*i as usize).map_or("?", |p| p.name.as_str())
        )),
    }
}

/// Mark every buffer parameter that no statement writes as `Read`.
pub(super) fn refine_roles(k: &mut KernelFn) {
    let mut written = BTreeSet::new();
    if !writes(&k.body, &mut written) {
        return;
    }
    for (i, p) in k.params.iter_mut().enumerate() {
        if let ParamKind::Buffer { role, .. } = &mut p.kind
            && *role == BufferRole::ReadWrite
            && !written.contains(&u32::try_from(i).unwrap_or(u32::MAX))
        {
            *role = BufferRole::Read;
        }
    }
}
