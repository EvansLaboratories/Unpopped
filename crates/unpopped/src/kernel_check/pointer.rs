// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checker for pointer locals, `Stmt::SetPtr` and `Place::Ptr` (ROADMAP U9c; `docs/design-u9c-place-ptr.md`).
//! A pointer is opaque: no expression reads one, and nothing here says how it is represented.

use unpopped_vocab::ElementKind;

use super::{Scope, check_expr, scalar_cond};
use crate::exec::MemorySpace;
use crate::ir::ScalarExpr;
use crate::kernel::{Block, BufferRole, KernelError, KernelFn, ParamKind, PtrBase, PtrExpr, Stmt};
use crate::types::{self, Ty};

fn refuse<T>(local: u32, why: &'static str) -> Result<T, KernelError> {
    Err(KernelError::Pointer { local, why })
}

/// Whether `local` is declared as a pointer.
pub(super) fn is_pointer(k: &KernelFn, local: u32) -> bool {
    k.locals
        .get(local as usize)
        .is_some_and(|d| d.pointer.is_some())
}

/// The pointee element and space of the pointer local `local`.
fn pointee(k: &KernelFn, local: u32) -> Result<(ElementKind, MemorySpace), KernelError> {
    let Some(d) = k.locals.get(local as usize) else {
        return Err(KernelError::UnknownLocal { local });
    };
    match (d.pointer, d.array) {
        (Some(space), None) => Ok((d.elem, space)),
        (_, Some(_)) => refuse(local, "a pointer array used as one pointer"),
        (None, None) => refuse(local, "a local that is not declared as a pointer"),
    }
}

/// The pointee element and space of the pointer array `local`.
fn array(k: &KernelFn, local: u32) -> Result<(ElementKind, MemorySpace), KernelError> {
    let Some(d) = k.locals.get(local as usize) else {
        return Err(KernelError::UnknownLocal { local });
    };
    match (d.pointer, d.array) {
        (Some(space), Some(_)) => Ok((d.elem, space)),
        _ => refuse(local, "a local that is not declared as a pointer array"),
    }
}

/// Each shared pointer array is a pointer array, listed once, of a stated space that every thread of a block can reach (neither
/// `Generic` nor `Private`).
fn check_shared_arrays(k: &KernelFn) -> Result<(), KernelError> {
    for (n, &l) in k.shared_pointer_arrays.iter().enumerate() {
        let Some(d) = k.locals.get(l as usize) else {
            return Err(KernelError::UnknownLocal { local: l });
        };
        if d.array.is_none() || d.pointer.is_none() {
            return refuse(l, "a shared pointer array that is not a pointer array");
        }
        if k.shared_pointer_arrays[..n].contains(&l) {
            return refuse(l, "a pointer array listed twice as shared");
        }
        match d.pointer {
            Some(MemorySpace::Generic) => {
                return refuse(l, "a shared pointer array in the Generic space");
            }
            Some(MemorySpace::Private) => {
                return refuse(l, "a shared pointer array of Private pointers");
            }
            _ => {}
        }
    }
    Ok(())
}

/// A shared pointer array is used by the entry function only (a callee's slots do not mean the entry's).
fn shared_array_use(k: &KernelFn, array: u32, sc: &Scope) -> Result<(), KernelError> {
    if k.shared_pointer_arrays.contains(&array) {
        return entry_only(array, sc);
    }
    Ok(())
}

/// Every pointer declaration is a scalar of a whole number of bytes, and no function result is a pointer.
pub(super) fn check_decls(k: &KernelFn) -> Result<(), KernelError> {
    for (i, d) in k.locals.iter().enumerate() {
        if d.pointer.is_some() && (d.lanes != 1 || types::raw_access_bytes(d.elem).is_none()) {
            return refuse(
                i as u32,
                "a pointer to something other than a scalar of a whole number of bytes",
            );
        }
        if d.array.is_some_and(|n| n == 0 || d.pointer.is_none()) {
            return refuse(
                i as u32,
                "a local array that is not a pointer array of a positive length",
            );
        }
    }
    check_shared_arrays(k)?;
    if let Some(&l) = k
        .result
        .iter()
        .chain(&k.results)
        .find(|&&l| is_pointer(k, l))
    {
        return refuse(l, "a pointer as a function result");
    }
    Ok(())
}

/// Every base each local (a pointer, or a pointer array's elements) may point at, over all `SetPtr` and `StorePtr`
/// statements, whatever the control flow. A pointer made from an integer adds nothing here: what it names is known only
/// when it runs, and the interpreter applies the base's role then.
pub(super) fn bases(k: &KernelFn) -> Vec<Vec<PtrBase>> {
    let mut sets = Vec::new();
    collect(&k.body, &mut sets);
    let mut out = vec![Vec::new(); k.locals.len()];
    // a pointer parameter names its own slot, which the caller's argument fills
    for slot in k.pointer_slots() {
        if let Some(v) = out.get_mut(slot.local as usize) {
            v.push(PtrBase::Buffer(slot.slot));
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for &(local, from) in &sets {
            let new: Vec<PtrBase> = match from {
                Source::Local(from) => of(&out, from),
                Source::Expr(value) => match value {
                    PtrExpr::Base { base, .. } | PtrExpr::ByteView { base, .. } => vec![*base],
                    PtrExpr::FromArray { array, .. } => array_targets(k, *array),
                    // the rank is a run-time value: the checker sees the allocation alone
                    PtrExpr::Offset { from, .. } | PtrExpr::Peer { from, .. } => of(&out, *from),
                    PtrExpr::Select { then, els, .. } => {
                        let mut v = of(&out, *then);
                        v.extend(of(&out, *els));
                        v
                    }
                    PtrExpr::Element { array, .. } => of(&out, *array),
                    PtrExpr::FromInt { .. } => Vec::new(),
                },
            };
            let Some(have) = out.get_mut(local as usize) else {
                continue;
            };
            for b in new {
                if !have.contains(&b) {
                    have.push(b);
                    changed = true;
                }
            }
        }
    }
    out
}

/// Every base an integer converted to a pointer of `elem` in `space` may name: a buffer of that element type (space
/// `Global`), or a `Shared`, `Private` or `Constant` allocation of it without a layout.
pub(crate) fn int_targets(k: &KernelFn, elem: ElementKind, space: MemorySpace) -> Vec<PtrBase> {
    let buffers = k
        .params
        .iter()
        .enumerate()
        .filter_map(|(i, p)| match &p.kind {
            ParamKind::Buffer { elem: e, .. }
                if *e == elem && takes(space, MemorySpace::Global) =>
            {
                Some(PtrBase::Buffer(i as u32))
            }
            _ => None,
        });
    let allocs = k.allocs.iter().enumerate().filter_map(|(i, a)| {
        let kind = matches!(
            a.space,
            MemorySpace::Shared | MemorySpace::Private | MemorySpace::Constant
        );
        (kind
            && a.elem == elem
            && a.layout.is_none()
            && a.dyn_layout.is_none()
            && takes(space, a.space))
        .then_some(PtrBase::Alloc(i as u32))
    });
    buffers.chain(allocs).collect()
}

/// Every buffer parameter a pointer from the array parameter `array` may name: same element type, and a role that allows
/// whatever the array's role allows (ROADMAP U107). Empty when `array` is not a pointer array.
pub(crate) fn array_targets(k: &KernelFn, array: u32) -> Vec<PtrBase> {
    let Some(ParamKind::PtrArray { elem, role, .. }) =
        k.params.get(array as usize).map(|p| &p.kind)
    else {
        return Vec::new();
    };
    k.params
        .iter()
        .enumerate()
        .filter_map(|(i, p)| match &p.kind {
            ParamKind::Buffer {
                elem: e, role: r, ..
            } if e == elem && (!role.reads() || r.reads()) && (!role.writes() || r.writes()) => {
                Some(PtrBase::Buffer(i as u32))
            }
            _ => None,
        })
        .collect()
}

fn of(out: &[Vec<PtrBase>], local: u32) -> Vec<PtrBase> {
    out.get(local as usize).cloned().unwrap_or_default()
}

/// What a pointer (or an array element) is assigned from.
#[derive(Clone, Copy)]
enum Source<'k> {
    Expr(&'k PtrExpr),
    Local(u32),
}

fn collect<'k>(b: &'k Block, sets: &mut Vec<(u32, Source<'k>)>) {
    for st in &b.0 {
        match st {
            Stmt::SetPtr { local, value } => sets.push((*local, Source::Expr(value))),
            Stmt::StorePtr { array, from, .. } => sets.push((*array, Source::Local(*from))),
            Stmt::If { then, els, .. } => {
                collect(then, sets);
                collect(els, sets);
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => collect(body, sets),
            _ => {}
        }
    }
}

/// A `SetPtr`: the value is checked first (so a pointer cannot be built from itself before it is set), then the
/// local is declared here unless it is already in scope.
pub(super) fn check_set_ptr(
    k: &KernelFn,
    local: u32,
    value: &PtrExpr,
    sc: &mut Scope,
    declared_here: &mut Vec<usize>,
) -> Result<(), KernelError> {
    check_ptr_value(k, local, value, sc)?;
    let i = local as usize;
    if sc.param_local[i] {
        return refuse(local, "a pointer parameter that the function sets");
    }
    if !sc.in_scope[i] {
        sc.in_scope[i] = true;
        sc.ever_declared[i] = true;
        declared_here.push(i);
    }
    Ok(())
}

/// The right-hand side of a `SetPtr` of `local`.
fn check_ptr_value(
    k: &KernelFn,
    local: u32,
    value: &PtrExpr,
    sc: &Scope,
) -> Result<(), KernelError> {
    let want = pointee(k, local)?;
    match value {
        PtrExpr::Base { base, index } => {
            check_base(k, local, *base, want, sc)?;
            integer(k, local, index, sc)?;
        }
        PtrExpr::ByteView { base, byte_offset } => {
            check_byte_view(k, local, *base, want, sc)?;
            integer(k, local, byte_offset, sc)?;
        }
        PtrExpr::Peer { from, rank } => check_peer(k, local, (*from, rank), want, sc)?,
        PtrExpr::FromArray { array, index } => {
            check_from_array(k, local, *array, want)?;
            integer(k, local, index, sc)?;
        }
        PtrExpr::Offset { from, by } => {
            source(k, local, *from, want, sc)?;
            integer(k, local, by, sc)?;
        }
        PtrExpr::Select { cond, then, els } => {
            scalar_cond(k, cond, sc)?;
            source(k, local, *then, want, sc)?;
            source(k, local, *els, want, sc)?;
        }
        PtrExpr::Element { array: from, index } => {
            let have = array(k, *from)?;
            shared_array_use(k, *from, sc)?;
            matches_want(local, have, want)?;
            integer(k, local, index, sc)?;
        }
        PtrExpr::FromInt { value } => {
            entry_only(local, sc)?;
            if int_targets(k, want.0, want.1).is_empty() {
                return refuse(
                    local,
                    "a pointer from an integer with no memory it could name",
                );
            }
            integer(k, local, value, sc)?;
        }
    }
    Ok(())
}

/// A pointer array parameter a `SetPtr` of `local` reads: of the pointee, `Global`, and satisfiable.
fn check_from_array(
    k: &KernelFn,
    local: u32,
    array: u32,
    want: (ElementKind, MemorySpace),
) -> Result<(), KernelError> {
    match k.params.get(array as usize).map(|p| &p.kind) {
        Some(ParamKind::PtrArray { elem, .. }) if *elem == want.0 => {}
        Some(ParamKind::PtrArray { .. }) => {
            return refuse(
                local,
                "an array pointer whose element type is not the pointee",
            );
        }
        _ => return Err(KernelError::BadPlace { buffer: array }),
    }
    if !takes(want.1, MemorySpace::Global) {
        return refuse(
            local,
            "an array pointer set into a pointer of another memory space",
        );
    }
    if array_targets(k, array).is_empty() {
        return refuse(local, "a pointer array no buffer parameter can satisfy");
    }
    Ok(())
}

fn integer(k: &KernelFn, local: u32, e: &ScalarExpr, sc: &Scope) -> Result<(), KernelError> {
    match check_expr(k, e, sc)? {
        Ty::Scalar(t) if types::int_range(t).is_some() => Ok(()),
        _ => refuse(local, "a pointer index or offset that is not an integer"),
    }
}

fn in_scope(k: &KernelFn, local: u32, sc: &Scope) -> Result<(), KernelError> {
    let i = local as usize;
    if i >= k.locals.len() {
        Err(KernelError::UnknownLocal { local })
    } else if sc.in_scope[i] {
        Ok(())
    } else if sc.ever_declared[i] {
        Err(KernelError::OutOfScope { local })
    } else {
        Err(KernelError::UseBeforeLet { local })
    }
}

/// Whether a pointer declared in `want` may be set from something in `have`: its own space, or any space for a
/// `Generic` pointer. Not the reverse.
fn takes(want: MemorySpace, have: MemorySpace) -> bool {
    // a Generic pointer never takes the cluster-shared space: the join over it is not built (piece 5b)
    want == have || (want == MemorySpace::Generic && have != MemorySpace::ClusterShared)
}

/// A source pointer of `local`'s `SetPtr`: set, in scope, of the same pointee, and in a space `local` takes.
fn source(
    k: &KernelFn,
    local: u32,
    from: u32,
    want: (ElementKind, MemorySpace),
    sc: &Scope,
) -> Result<(), KernelError> {
    let have = pointee(k, from)?;
    in_scope(k, from, sc)?;
    matches_want(local, have, want)
}

fn matches_want(
    local: u32,
    have: (ElementKind, MemorySpace),
    want: (ElementKind, MemorySpace),
) -> Result<(), KernelError> {
    if have.0 == want.0 && takes(want.1, have.1) {
        Ok(())
    } else {
        refuse(
            local,
            "a source pointer of another pointee element or memory space",
        )
    }
}

/// Pointer and integer conversion is the entry function's only: an integer names memory by the entry's parameters.
fn entry_only(local: u32, sc: &Scope) -> Result<(), KernelError> {
    if sc.entry {
        Ok(())
    } else {
        refuse(local, "pointer and integer conversion in a called function")
    }
}

/// A `Peer` expression: the same element and offset, in another block of the cluster. `from` is a set pointer into a `Shared`
/// allocation of the pointee's type and `local` is declared in the cluster-shared space; the launch names cluster dimensions.
fn check_peer(
    k: &KernelFn,
    local: u32,
    (from, rank): (u32, &ScalarExpr),
    want: (ElementKind, MemorySpace),
    sc: &Scope,
) -> Result<(), KernelError> {
    if want.1 != MemorySpace::ClusterShared {
        return refuse(
            local,
            "a Peer expression into a pointer that is not in the ClusterShared space",
        );
    }
    let have = pointee(k, from)?;
    if have != (want.0, MemorySpace::Shared) {
        return refuse(
            local,
            "a Peer expression of a pointer that is not into Shared memory of the same pointee",
        );
    }
    entry_only(local, sc)?;
    in_scope(k, from, sc)?;
    if !k.launch.is_some_and(|l| l.cluster.is_some()) {
        return Err(KernelError::ClusterPeerUnsupported {
            what: "a cluster-shared pointer in a launch that names no cluster dimensions",
        });
    }
    integer(k, local, rank, sc)
}

/// A `StorePtr`: a set pointer the array's elements take, at an integer index.
pub(super) fn check_store_ptr(
    k: &KernelFn,
    into: u32,
    index: &ScalarExpr,
    from: u32,
    sc: &Scope,
) -> Result<(), KernelError> {
    let want = array(k, into)?;
    shared_array_use(k, into, sc)?;
    source(k, into, from, want, sc)?;
    integer(k, into, index, sc)
}

/// The pointer a `PtrToInt` converts: a set one, in the entry function.
pub(super) fn check_ptr_to_int(k: &KernelFn, from: u32, sc: &Scope) -> Result<(), KernelError> {
    if pointee(k, from)?.1 == MemorySpace::ClusterShared {
        return refuse(from, "an integer address of a cluster-shared pointer");
    }
    entry_only(from, sc)?;
    in_scope(k, from, sc)
}

/// A pointer parameter's local: declared as a pointer to the parameter's element in its (written) space, in scope everywhere, and
/// never set by the function.
pub(super) fn declare_param(
    k: &KernelFn,
    sc: &mut Scope,
    (elem, space): (ElementKind, MemorySpace),
    local: u32,
) -> Result<(), KernelError> {
    let i = local as usize;
    let Some(d) = k.locals.get(i) else {
        return Err(KernelError::UnknownLocal { local });
    };
    if sc.in_scope[i] {
        return Err(KernelError::Redeclared { local });
    }
    if space == MemorySpace::Generic {
        return refuse(local, "a pointer parameter in the Generic space");
    }
    if !matches!(
        space,
        MemorySpace::Global | MemorySpace::Constant | MemorySpace::ClusterShared
    ) {
        return refuse(
            local,
            "a pointer parameter in a space other than Global, Constant or ClusterShared",
        );
    }
    if d.pointer != Some(space) || d.elem != elem || d.array.is_some() {
        return refuse(local, "a pointer parameter and its local differ");
    }
    sc.in_scope[i] = true;
    sc.ever_declared[i] = true;
    sc.param_local[i] = true;
    Ok(())
}

/// Why the caller's pointer local `l` cannot be passed to a pointer parameter `(elem, space, role)`: it is set, in scope, of the
/// same element and written space, and every base it may name allows the role the callee uses it with. This is a fact about the
/// call and nothing is rewritten by it.
pub(super) fn check_ptr_arg(
    k: &KernelFn,
    l: u32,
    (elem, space, role): (ElementKind, MemorySpace, BufferRole),
    sc: &Scope,
) -> Option<&'static str> {
    let Ok((have_elem, have_space)) = pointee(k, l) else {
        return Some("a pointer argument that is not a pointer local");
    };
    if in_scope(k, l, sc).is_err() {
        return Some("a pointer argument that is not set here");
    }
    if have_elem != elem {
        return Some("a pointer argument of a different element type than its parameter");
    }
    if have_space != space {
        return Some("a pointer argument in a different space than its parameter");
    }
    let bases = &sc.ptr_bases[l as usize];
    if bases.is_empty() {
        return Some("a pointer argument that names no base the checker knows");
    }
    match role_of(k, l, bases) {
        Ok(have) if (role.reads() && !have.reads()) || (role.writes() && !have.writes()) => {
            Some("a pointer argument whose bases do not allow what the callee does with it")
        }
        Ok(_) => None,
        Err(_) => Some("a pointer argument that may name both a read-only and a write-only base"),
    }
}

/// The two pointers a `PtrCompare` compares: set, with one pointee type (their spaces may differ).
pub(super) fn check_ptr_compare(
    k: &KernelFn,
    lhs: u32,
    rhs: u32,
    sc: &Scope,
) -> Result<(), KernelError> {
    let (a, _) = pointee(k, lhs)?;
    let (b, _) = pointee(k, rhs)?;
    if a != b {
        return refuse(
            rhs,
            "a pointer compared with a pointer to another element type",
        );
    }
    in_scope(k, lhs, sc)?;
    in_scope(k, rhs, sc)
}

/// A `ByteView`: the base is a byte allocation (`Shared` or `Private`) or a byte buffer, and the pointee a scalar of whole bytes.
fn check_byte_view(
    k: &KernelFn,
    local: u32,
    base: PtrBase,
    want: (ElementKind, MemorySpace),
    sc: &Scope,
) -> Result<(), KernelError> {
    let have = match base {
        PtrBase::Buffer(b) => match k.params.get(b as usize).map(|p| &p.kind) {
            Some(ParamKind::Buffer { elem, .. }) => *elem,
            _ => return Err(KernelError::BadPlace { buffer: b }),
        },
        PtrBase::Alloc(a) => match k.allocs.get(a as usize) {
            Some(d) if d.space == MemorySpace::Constant => {
                return refuse(local, "a byte view of a constant allocation");
            }
            Some(d) => d.elem,
            None => return Err(KernelError::BadPlace { buffer: a }),
        },
        PtrBase::Peer { .. } => {
            return refuse(local, "a byte view of a peer pointer's memory");
        }
    };
    if !matches!(have, ElementKind::U8 | ElementKind::I8) {
        return refuse(local, "a byte view of a base whose element is not U8 or I8");
    }
    if types::raw_access_bytes(want.0).is_none() {
        return refuse(
            local,
            "a byte view whose pointee is not a whole number of bytes",
        );
    }
    check_base(k, local, base, (have, want.1), sc)
}

fn check_base(
    k: &KernelFn,
    local: u32,
    base: PtrBase,
    (elem, space): (ElementKind, MemorySpace),
    sc: &Scope,
) -> Result<(), KernelError> {
    let (have_elem, have_space) = match base {
        PtrBase::Peer { .. } => {
            return refuse(
                local,
                "a peer pointer is made by a Peer expression, never named as a base",
            );
        }
        PtrBase::Buffer(buffer) => match k.params.get(buffer as usize).map(|p| &p.kind) {
            Some(ParamKind::Buffer { elem, .. }) => (*elem, MemorySpace::Global),
            _ => return Err(KernelError::BadPlace { buffer }),
        },
        PtrBase::Alloc(alloc) => {
            let Some(a) = k.allocs.get(alloc as usize) else {
                return Err(KernelError::BadPlace { buffer: alloc });
            };
            if !matches!(
                a.space,
                MemorySpace::Shared | MemorySpace::Private | MemorySpace::Constant
            ) {
                return refuse(local, "a pointer into Tensor or Tile memory");
            }
            if a.layout.is_some() || a.dyn_layout.is_some() {
                return refuse(local, "a pointer into an allocation that has a layout");
            }
            if a.space == MemorySpace::Shared && k.launch.is_none() {
                return Err(KernelError::SharedWithoutLaunch { alloc });
            }
            (a.elem, a.space)
        }
    };
    debug_assert!(sc.tys.len() == k.locals.len());
    if have_elem != elem {
        refuse(local, "a base whose element type is not the pointee")
    } else if !takes(space, have_space) {
        refuse(local, "a base in another memory space than the pointer's")
    } else {
        Ok(())
    }
}

/// What may be done through a pointer: loads only if every base it can name is readable, stores only if every one
/// is writable.
fn role_of(k: &KernelFn, local: u32, bases: &[PtrBase]) -> Result<BufferRole, KernelError> {
    let of = |b: &PtrBase| match *b {
        PtrBase::Buffer(p) => match k.params.get(p as usize).map(|p| &p.kind) {
            Some(ParamKind::Buffer { role, .. } | ParamKind::Pointer { role, .. }) => {
                (role.reads(), role.writes())
            }
            // a slot past the parameters is a pointer field of a struct parameter
            None => k
                .pointer_slots()
                .iter()
                .find(|s| s.slot == p)
                .map_or((false, false), |s| (s.role.reads(), s.role.writes())),
            _ => (false, false),
        },
        PtrBase::Alloc(a) | PtrBase::Peer { alloc: a, .. } => {
            let constant = k
                .allocs
                .get(a as usize)
                .is_some_and(|a| a.space == MemorySpace::Constant);
            (true, !constant)
        }
    };
    let (reads, writes) = bases
        .iter()
        .map(of)
        .fold((true, true), |(r, w), (br, bw)| (r && br, w && bw));
    match (reads, writes) {
        (true, true) => Ok(BufferRole::ReadWrite),
        (true, false) => Ok(BufferRole::Read),
        (false, true) => Ok(BufferRole::Write),
        (false, false) => refuse(
            local,
            "a pointer that may name both a read-only and a write-only base",
        ),
    }
}

/// A `Place::PtrBytes`: a set pointer local, an integer byte offset, and a whole-byte scalar to read there (a `Load` only).
pub(super) fn check_ptr_bytes_place(
    k: &KernelFn,
    local: u32,
    byte_offset: &ScalarExpr,
    elem: ElementKind,
    sc: &Scope,
) -> Result<(ElementKind, BufferRole), KernelError> {
    pointee(k, local)?;
    in_scope(k, local, sc)?;
    integer(k, local, byte_offset, sc)?;
    if crate::types::raw_access_bytes(elem).is_none() {
        return refuse(
            local,
            "a PtrBytes read of a type that is not a scalar of a whole number of bytes",
        );
    }
    let role = role_of(k, local, &sc.ptr_bases[local as usize])?;
    Ok((elem, role))
}

/// A `Place::Ptr`: a set pointer local and an integer element offset.
pub(super) fn check_ptr_place(
    k: &KernelFn,
    local: u32,
    offset: &ScalarExpr,
    sc: &Scope,
) -> Result<(ElementKind, BufferRole), KernelError> {
    let (elem, _) = pointee(k, local)?;
    in_scope(k, local, sc)?;
    integer(k, local, offset, sc)?;
    let role = role_of(k, local, &sc.ptr_bases[local as usize])?;
    Ok((elem, role))
}
