// SPDX-License-Identifier: MIT OR Apache-2.0
//! The scope and type checker for [`crate::kernel::KernelFn`] ([`check_kernel`]), split from
//! `kernel.rs` so neither file outgrows the size the analysers accept.

mod async_copy;
mod bindless;
mod bulk_peer;
mod collective;
mod extern_call;
mod grid_work;
mod launch_grid;
mod matrix;
mod matvec;
mod mbar;
mod mma;
mod participants;
pub(crate) mod pointer;
mod register_budget;
mod sample;
mod store_async;
mod tcgen05;
mod tensor_map;
mod tile;
mod warp_role;
mod wgmma;

use unpopped_vocab::ElementKind;

use crate::exec::{Extent, GridDim, LaunchShape, MemorySpace, Scope as ExecScope};
use crate::ir::{BinaryOp, ScalarExpr};
use crate::kernel::{
    AccessMark, AtomicOp, BarrierKind, Block, BufferRole, CallArg, GroupField, GroupKind,
    KernelError, KernelFn, LocalGroup, MemoryOrder, Param, ParamKind, Place, PrintPart, SpecValue,
    Stmt, StructField,
};
use crate::kernel_extern::ExternSig;
use crate::types::{self, Ty};

/// Per-walk state: which locals are in scope, which are protected from `Assign`.
struct Scope {
    in_scope: Vec<bool>,
    ever_declared: Vec<bool>,
    param_local: Vec<bool>,
    counter_local: Vec<bool>,
    tys: Vec<Ty>,
    /// For each local, every base a `SetPtr` can give it.
    ptr_bases: Vec<Vec<crate::kernel::PtrBase>>,
    loop_depth: u32,
    /// Whether nothing in the module calls the function being checked.
    entry: bool,
    /// The signatures of the module's functions; empty outside a module (a `Call` is then refused).
    callees: Vec<CalleeSig>,
    /// The signatures of the module's extern declarations.
    externs: Vec<ExternSig>,
}

/// What a `Call` is checked against: a callee's parameters and the type of its result local.
#[derive(Clone)]
pub(crate) struct CalleeSig {
    pub(crate) params: Vec<ParamKind>,
    pub(crate) result: Option<Ty>,
    /// The types of the values after `result` (`KernelFn::results`), for a `CallTuple`.
    pub(crate) extra: Vec<Ty>,
    /// The function reaches a `Barrier`, directly or through its own calls: a call of it is a barrier site.
    pub(crate) barrier: bool,
    /// The function reaches a synchronization across blocks (`Cluster` scope or wider), directly or through its calls.
    pub(crate) cross_block: bool,
}

/// Check that `k` is well formed (`docs/ir-kernel-layer.md` section 4).
///
/// # Errors
///
/// The first [`KernelError`], walking statements in program order and each statement's
/// expressions before its effects.
pub fn check_kernel(k: &KernelFn) -> Result<(), KernelError> {
    check_kernel_with(k, Vec::new(), Vec::new(), true)
}

/// Puts every parameter local (and the locals of a struct parameter's fields) in scope; a pointer parameter is in a space its
/// function can bind.
fn declare_params(k: &KernelFn, sc: &mut Scope, entry: bool) -> Result<(), KernelError> {
    for p in &k.params {
        match &p.kind {
            ParamKind::Scalar { ty, local } => declare_param_local(k, sc, *ty, *local)?,
            ParamKind::Struct { fields } => {
                for f in fields {
                    match f.pointer {
                        None => declare_param_local(k, sc, f.ty, f.local)?,
                        Some((space, _)) => {
                            entry_space(entry, space)?;
                            pointer::declare_param(k, sc, (f.ty, space), f.local)?;
                        }
                    }
                }
            }
            ParamKind::Pointer {
                elem, space, local, ..
            } => {
                entry_space(entry, *space)?;
                pointer::declare_param(k, sc, (*elem, *space), *local)?;
            }
            ParamKind::Buffer { .. } | ParamKind::PtrArray { .. } => {}
        }
    }
    Ok(())
}

/// [`check_kernel`] with the signatures of the module the function lives in, so a `Call` resolves.
///
/// `entry` is whether nothing in the module calls `k`: only then are its buffer parameters bound by the launcher (distinct
/// storage, `docs/ir-kernel-layer.md`), so only then may the barrier-uniformity check call a load from a `Read` buffer uniform.
/// A function reached through a `Call` may receive the same buffer under two parameters (`CallArg::Buffer` aliases).
pub(crate) fn check_kernel_with(
    k: &KernelFn,
    callees: Vec<CalleeSig>,
    externs: Vec<ExternSig>,
    entry: bool,
) -> Result<(), KernelError> {
    // the tile statements are gone from the resolved kernel, so their faults are found first
    let (mut body, mut locals, mut allocs) = (k.body.clone(), k.locals.clone(), k.allocs.clone());
    crate::kernel_tile::check_tiles(k).map_err(KernelError::TileDecl)?;
    crate::kernel_tile_value::check_objects(k).map_err(KernelError::TileValue)?;
    crate::kernel_tile_value::lower(k, &mut body, &mut locals, &mut allocs)
        .map_err(KernelError::TileValue)?;
    let resolved = k.resolve_aggregates();
    let k = &*resolved;
    check_launch(k)?;
    warp_role::check(k)?;
    if let Some(s) = &k.schedule {
        crate::schedule::check_schedule(s).map_err(KernelError::Schedule)?;
    }
    check_declared_dtypes(k)?;
    pointer::check_decls(k)?;
    let n = k.locals.len();
    let mut sc = Scope {
        // a pointer array is in scope everywhere, as an allocation is
        in_scope: k.locals.iter().map(|d| d.array.is_some()).collect(),
        ever_declared: k.locals.iter().map(|d| d.array.is_some()).collect(),
        param_local: vec![false; n],
        counter_local: vec![false; n],
        tys: k.locals.iter().map(|d| d.ty()).collect(),
        ptr_bases: pointer::bases(k),
        loop_depth: 0,
        entry,
        callees,
        externs,
    };
    declare_params(k, &mut sc, entry)?;
    check_allocs(k)?;
    check_spec_consts(k)?;
    check_restrict(k)?;
    check_groups(k)?;
    check_block(k, &k.body, &mut sc)?;
    let barrier_callees: Vec<bool> = sc.callees.iter().map(|c| c.barrier).collect();
    participants::check_split_cluster(&k.body, &barrier_callees, &sc.externs)?;
    let cross_callees: Vec<bool> = sc.callees.iter().map(|c| c.cross_block).collect();
    crate::kernel_uniform::check_barriers(k, &barrier_callees, &cross_callees, &sc.externs, entry)
}

/// A pointer a launch binds (a function nothing calls) is in a stated `Global` or `Constant` space: it names a buffer parameter,
/// which no other space has.
fn entry_space(entry: bool, space: MemorySpace) -> Result<(), KernelError> {
    if entry && !matches!(space, MemorySpace::Global | MemorySpace::Constant) {
        return Err(KernelError::TypeMismatch {
            what: "a pointer parameter on a function nothing calls, in a space a launch cannot bind (only Global and Constant)",
        });
    }
    Ok(())
}

/// The stored-only floats are no compute type: `F8E3M4` (ROADMAP U68), `F8UE4M3` (U47, the NVFP4 scale), `F8UE5M3` (U47) and `F8E8M0` (the MX
/// block scale). A parameter, local or allocation of one is held in one byte, copied, and read and written through a `Cast`
/// (`types::node_ty` refuses arithmetic on it).
fn check_declared_dtypes(k: &KernelFn) -> Result<(), KernelError> {
    if matches!(
        k.compute,
        ElementKind::F8E3M4 | ElementKind::F8UE4M3 | ElementKind::F8UE5M3 | ElementKind::F8E8M0
    ) {
        return Err(KernelError::DtypeNotComputed { dtype: k.compute });
    }
    Ok(())
}

/// A launch has no zero extent, a subgroup range is non-empty and starts at 1 or more, and clusters (if any) tile the grid.
fn check_launch(k: &KernelFn) -> Result<(), KernelError> {
    let Some(l) = &k.launch else { return Ok(()) };
    let sg_ok = l.subgroup.is_none_or(|s| s.min >= 1 && s.min <= s.max);
    // clusters tile the grid: every cluster extent is positive and divides the grid's
    if l.devices == 0 {
        return Err(KernelError::BadLaunch);
    }
    let cluster_ok = l
        .cluster
        .is_none_or(|c| (0..3).all(|a| c[a] >= 1 && l.grid[a] % c[a] == 0));
    if l.block.contains(&0) || l.grid.contains(&0) || !sg_ok || !cluster_ok || !fallback_ok(l) {
        return Err(KernelError::BadLaunch);
    }
    if let Some(dims) = &l.grid_dims {
        // a grid read from scalar arguments: each extent names an integer scalar parameter, a divisor is positive, and a
        // cluster cannot be checked against a grid that is not known until launch
        let ok = l.cluster.is_none()
            && dims.iter().all(|d| {
                let by_ok = match *d {
                    GridDim::Static(n) => n >= 1,
                    GridDim::CeilDiv { by, .. } => by >= 1,
                    _ => false,
                };
                // a scalar parameter or an integer field of a struct parameter (ROADMAP U23)
                let param_ok = d.param().is_none_or(|p| {
                    k.argument_of_local(p)
                        .is_some_and(|(_, _, ty)| types::int_range(ty).is_some())
                });
                (by_ok || matches!(d, GridDim::Param(_))) && param_ok
            });
        if !ok {
            return Err(KernelError::BadLaunch);
        }
    }
    Ok(())
}

/// A fallback cluster shape is smaller than the cluster it stands in for, on some axis and on none larger, and tiles the
/// grid like it.
fn fallback_ok(l: &LaunchShape) -> bool {
    let Some(f) = l.fallback_cluster else {
        return true;
    };
    l.cluster.is_some_and(|c| {
        f != c && (0..3).all(|a| f[a] >= 1 && f[a] <= c[a] && l.grid[a] % f[a] == 0)
    })
}

/// Bind scalar parameter local `local` (of type `ty`) in `sc`: it must exist, be declared once and carry that type.
fn declare_param_local(
    k: &KernelFn,
    sc: &mut Scope,
    ty: ElementKind,
    local: u32,
) -> Result<(), KernelError> {
    let i = local as usize;
    let Some(decl) = k.locals.get(i) else {
        return Err(KernelError::UnknownLocal { local });
    };
    if sc.in_scope[i] {
        return Err(KernelError::Redeclared { local });
    }
    if decl.ty() != Ty::Scalar(ty) || decl.pointer.is_some() {
        return Err(KernelError::TypeMismatch {
            what: "scalar parameter and its local",
        });
    }
    sc.in_scope[i] = true;
    sc.ever_declared[i] = true;
    sc.param_local[i] = true;
    Ok(())
}

/// Every allocation is in a declarable space and has a usable extent.
fn check_allocs(k: &KernelFn) -> Result<(), KernelError> {
    for (i, a) in k.allocs.iter().enumerate() {
        let alloc = i as u32;
        // `Generic` is a kind of pointer, not a memory anything can be declared in
        if matches!(a.space, MemorySpace::Generic | MemorySpace::ClusterShared) {
            return Err(KernelError::AllocSpace { alloc });
        }
        // a `Global` allocation is launch-wide scratch, so it needs a launch
        if a.space == MemorySpace::Global && k.launch.is_none() {
            return Err(KernelError::AllocSpace { alloc });
        }
        let ok = match a.extent {
            Extent::Static(n) => n > 0,
            Extent::Param(local) => k
                .argument_of_local(local)
                .is_some_and(|(_, _, ty)| types::int_range(ty).is_some()),
        };
        if !ok {
            return Err(KernelError::AllocExtent { alloc });
        }
        check_alloc_layout(k, a, alloc)?;
        check_alloc_init(a, alloc)?;
        tile::check_tile_alloc(a, alloc)?;
    }
    Ok(())
}

/// The largest layout the checker proves injective by enumerating it (4 Mi elements, far above any shared array).
const LAYOUT_ENUMERATION_CAP: i64 = 1 << 22;

/// 3 and 4. range and injective, by one enumeration: every offset lies below the extent and no two logical indices share an
/// offset (the swizzle is a bijection, so injectivity is the layout's alone).
pub(crate) fn check_layout_offsets(
    layout: &unpopped_vocab::layout_algebra::Layout,
    extent: u32,
) -> Result<(), &'static str> {
    if layout.size() > LAYOUT_ENUMERATION_CAP {
        return Err("the layout is too large to prove injective");
    }
    let mut seen = vec![false; extent as usize];
    for i in 0..layout.size() {
        let Ok(o) = layout.call(i) else {
            return Err("the layout is not defined over its own size");
        };
        match usize::try_from(o).ok().and_then(|o| seen.get_mut(o)) {
            Some(slot) if !*slot => *slot = true,
            Some(_) => return Err("the layout is not injective: two indices share an offset"),
            None => return Err("the layout's cosize exceeds the allocation's extent"),
        }
    }
    Ok(())
}

/// The rules of `docs/design-swizzled-allocation.md` section 3 for one allocation's `align_bytes` and `layout`, each with its
/// accepted control in `tests/kernel_alloc_layout.rs`.
fn check_alloc_layout(
    k: &KernelFn,
    a: &crate::exec::AllocDecl,
    alloc: u32,
) -> Result<(), KernelError> {
    let bad = |why: &'static str| Err(KernelError::AllocLayout { alloc, why });
    if let Some(al) = a.align_bytes {
        if al == 0 || !al.is_power_of_two() {
            return bad("align_bytes is a power of two");
        }
    }
    if let Some(d) = &a.dyn_layout {
        return check_dyn_layout(k, a, d, alloc);
    }
    let Some(l) = &a.layout else { return Ok(()) };
    // 1. space: a layout (and a swizzle) belongs to a `Shared` array; the other spaces keep the identity until a row asks
    if !matches!(a.space, MemorySpace::Shared | MemorySpace::Private) {
        return bad(
            "a layout is only on a Shared or Private allocation (a Global array is a buffer's own shape and stride)",
        );
    }
    if a.space == MemorySpace::Private && l.swizzle.is_some() {
        return bad("a swizzle is a shared-memory bank pattern: a Private array has no banks");
    }
    // 2. size: a Static extent equal to the layout's size (a Param extent is not known here)
    let Extent::Static(n) = a.extent else {
        return bad("a layout needs a Static extent (a dynamic extent is not known at check time)");
    };
    if i64::from(n) != l.layout.size() {
        return bad("the layout's size must equal the allocation's extent");
    }
    if let Err(why) = check_layout_offsets(&l.layout, n) {
        return bad(why);
    }
    match l.swizzle {
        Some(sw) => check_alloc_swizzle(a, alloc, sw, n),
        None => Ok(()),
    }
}

/// The swizzle rules of [`check_alloc_layout`], for an allocation of `n` elements.
fn check_alloc_swizzle(
    a: &crate::exec::AllocDecl,
    alloc: u32,
    sw: unpopped_vocab::layout_algebra::Swizzle,
    n: u32,
) -> Result<(), KernelError> {
    let bad = |why: &'static str| Err(KernelError::AllocLayout { alloc, why });
    // swizzle rules: the element width must not be above the swizzle base, the period must divide the extent, and the base
    // address must be a multiple of the period (the pattern is anchored at address zero)
    let width = u32::try_from(types::elem_size(a.elem)).unwrap_or(0);
    let Ok(in_elems) = sw.in_elements(width) else {
        return bad(
            "the swizzle base is below the element width (or the width is not a power of two)",
        );
    };
    let period_elems =
        1u64 << (in_elems.base() + in_elems.shift().unsigned_abs() + in_elems.bits());
    if u64::from(n) % period_elems != 0 {
        return bad(
            "the swizzle period does not divide the extent, so a swizzled offset could leave it",
        );
    }
    let period_bytes = 1u64 << (sw.base() + sw.shift().unsigned_abs() + sw.bits());
    match a.align_bytes {
        Some(al) if u64::from(al) % period_bytes == 0 => Ok(()),
        _ => bad(
            "a swizzled allocation states an align_bytes that is a multiple of the swizzle period",
        ),
    }
}

/// The rules of `docs/options-u40-constant-tables.md` (option A) for an allocation's `init`: a `Constant` or `Private` allocation of a `Static`
/// extent, one value per element, each representable in the element type (an integer in its range, a float's bit pattern in its width), and
/// no layout beside it (the table is read by logical index; a layout would need its own rule, so it is refused until a row asks).
fn check_alloc_init(a: &crate::exec::AllocDecl, alloc: u32) -> Result<(), KernelError> {
    let bad = |why: &'static str| Err(KernelError::AllocInit { alloc, why });
    let Some(values) = &a.init else {
        return Ok(());
    };
    if !matches!(a.space, MemorySpace::Constant | MemorySpace::Private) {
        return bad(
            "an initial table is only on a Constant or Private allocation (no target has an initializer for Shared)",
        );
    }
    let Extent::Static(n) = a.extent else {
        return bad("an initial table needs a Static extent");
    };
    if values.len() != n as usize {
        return bad("an initial table has one value per element of the extent");
    }
    if a.layout.is_some() || a.dyn_layout.is_some() {
        return bad("an initial table and a layout on one allocation are not defined together");
    }
    let width = types::elem_size(a.elem);
    let fits = if let Some((lo, hi)) = types::int_range(a.elem) {
        values.iter().all(|v| (lo..=hi).contains(v))
    } else if matches!(
        a.elem,
        ElementKind::F16
            | ElementKind::Bf16
            | ElementKind::F32
            | ElementKind::F32Strict
            | ElementKind::F64
    ) {
        let max = 1i128 << (8 * width);
        values.iter().all(|v| (0..max).contains(v))
    } else {
        return bad(
            "an initial table of an element type this checker does not hold (a sub-byte, wide or exotic element)",
        );
    };
    if !fits {
        return bad(
            "an initial value is not representable in the element type (an integer in range, a float as its bit pattern)",
        );
    }
    Ok(())
}

/// The static half of the rules of `docs/design-dynamic-layout.md` section 3 for a `dyn_layout`: the launch binds the arguments and
/// runs the enumerating checker ([`check_layout_offsets`]) on the bound layout, so nothing here needs a value. Every parameter leaf
/// names an integer scalar parameter, and the allocation carries one layout, on a `Shared` space (a swizzle is not offered: its
/// period must divide an extent that is a value here, so it is refused until a row needs it).
fn check_dyn_layout(
    k: &KernelFn,
    a: &crate::exec::AllocDecl,
    d: &unpopped_vocab::layout_algebra::DynLayout,
    alloc: u32,
) -> Result<(), KernelError> {
    let bad = |why: &'static str| Err(KernelError::AllocLayout { alloc, why });
    if a.layout.is_some() {
        return bad("an allocation carries a layout or a dyn_layout, not both");
    }
    if !matches!(a.space, MemorySpace::Shared | MemorySpace::Private) {
        return bad(
            "a dyn_layout is only on a Shared or Private allocation (a Global array is a buffer's own shape and stride)",
        );
    }
    if a.space == MemorySpace::Private && d.swizzle().is_some() {
        return bad("a swizzle is a shared-memory bank pattern: a Private array has no banks");
    }
    for local in d.params() {
        let integer = k
            .argument_of_local(local)
            .is_some_and(|(_, _, ty)| types::int_range(ty).is_some());
        if !integer {
            return bad("a dyn_layout parameter names no integer scalar parameter of the kernel");
        }
    }
    // a byte swizzle (section 8): the rules that need no value are checked here, the period against the extent at the launch
    if let Some(sw) = d.swizzle() {
        let width = u32::try_from(types::elem_size(a.elem)).unwrap_or(0);
        if sw.in_elements(width).is_err() {
            return bad(
                "the swizzle base is below the element width (or the width is not a power of two)",
            );
        }
        let period_bytes = 1u64 << (sw.base() + sw.shift().unsigned_abs() + sw.bits());
        match a.align_bytes {
            Some(al) if u64::from(al) % period_bytes == 0 => {}
            _ => {
                return bad(
                    "a swizzled allocation states an align_bytes that is a multiple of the swizzle period",
                );
            }
        }
    }
    Ok(())
}

/// A specialization constant names a distinct scalar parameter and carries a default of that parameter's kind (an integer in
/// the type's range for an integer type, a float for a floating one).
/// The kernel's local groups (ROADMAP U52, `docs/options-u52-aggregate-locals.md`): every member is a declared scalar local that is
/// in no other group, and each group has the shape its kind requires.
fn check_groups(k: &KernelFn) -> Result<(), KernelError> {
    let mut owner: Vec<bool> = vec![false; k.locals.len()];
    for (g, grp) in k.groups.iter().enumerate() {
        let bad = |why| {
            Err(KernelError::LocalGroup {
                group: g as u32,
                why,
            })
        };
        if grp.name.is_empty() {
            return bad("a group with an empty name");
        }
        for &l in &grp.locals {
            match owner.get_mut(l as usize) {
                None => return bad("a member local the kernel does not declare"),
                Some(taken) if *taken => return bad("a local in two groups (or twice in one)"),
                Some(taken) => *taken = true,
            }
        }
        if let Some(why) = group_shape_error(k, grp) {
            return bad(why);
        }
    }
    Ok(())
}

/// Names that are empty or repeated.
fn names_bad(names: &[String]) -> bool {
    names
        .iter()
        .enumerate()
        .any(|(i, n)| n.is_empty() || names[..i].contains(n))
}

/// Why `grp`'s members do not form its kind (`None` when they do). Every member exists (checked by the caller).
fn group_shape_error(k: &KernelFn, grp: &LocalGroup) -> Option<&'static str> {
    let elem = |l: u32| match k.locals[l as usize].ty() {
        Ty::Scalar(e) => Some(e),
        Ty::Packed(..) => None,
    };
    if grp.locals.iter().any(|&l| pointer::is_pointer(k, l)) {
        return pointer_group_error(k, grp);
    }
    if grp.locals.iter().any(|&l| elem(l).is_none()) {
        return Some("a packed local in a group (the members are scalars)");
    }
    let types: Vec<Option<ElementKind>> = grp.locals.iter().map(|&l| elem(l)).collect();
    kind_shape_error(&grp.kind, &types, 0)
}

/// A group with a pointer member: only a struct, of pointer locals (not arrays of them) and scalars, which exists to be passed to a
/// call (`CallArg::Group`); no other shape holds a pointer, and no statement reads or writes such a group.
fn pointer_group_error(k: &KernelFn, grp: &LocalGroup) -> Option<&'static str> {
    if !matches!(grp.kind, GroupKind::Struct { .. }) {
        return Some("a pointer local in a group that is not a struct");
    }
    let decl = |l: &u32| &k.locals[*l as usize];
    if grp.locals.iter().any(|l| decl(l).array.is_some()) {
        return Some("a pointer array in a group");
    }
    if grp
        .locals
        .iter()
        .any(|l| matches!(decl(l).ty(), Ty::Packed(..)))
    {
        return Some("a packed local in a group (the members are scalars)");
    }
    let types: Vec<Option<ElementKind>> = grp.locals.iter().map(|l| Some(decl(l).elem)).collect();
    kind_shape_error(&grp.kind, &types, 0)
}

/// How deep [`GroupKind::Nested`] may go.
const MAX_GROUP_DEPTH: u32 = 16;

/// Why the leaf types `types` do not form `kind`.
fn kind_shape_error(
    kind: &GroupKind,
    types: &[Option<ElementKind>],
    depth: u32,
) -> Option<&'static str> {
    let first = types.first().copied().flatten();
    match kind {
        GroupKind::Nested { fields } => nested_shape_error(fields, types, depth),
        GroupKind::Struct { .. } if types.is_empty() => Some("a struct group with no fields"),
        GroupKind::Struct { field_names } if field_names.len() != types.len() => {
            Some("a struct group with a different number of field names than locals")
        }
        GroupKind::Struct { field_names } if names_bad(field_names) => {
            Some("a struct group with an empty or repeated field name")
        }
        GroupKind::Optional if types.len() != 2 => {
            Some("an optional group must have exactly two locals: a flag then the value")
        }
        GroupKind::Optional if first != Some(ElementKind::U8) => {
            Some("an optional group's flag (its first local) must be U8")
        }
        GroupKind::Enum { variant_names }
            if variant_names.is_empty() || names_bad(variant_names) =>
        {
            Some("an enum group with no variant, or an empty or repeated variant name")
        }
        GroupKind::Enum { .. } if types.len() < 2 => {
            Some("an enum group needs a tag local and at least one payload slot")
        }
        GroupKind::Enum { .. } if first != Some(ElementKind::U32) => {
            Some("an enum group's tag (its first local) must be U32")
        }
        _ => None,
    }
}

/// The fields of a nested struct cover `types` exactly, in order, and each aggregate field has its own kind's shape.
fn nested_shape_error(
    fields: &[GroupField],
    types: &[Option<ElementKind>],
    depth: u32,
) -> Option<&'static str> {
    if depth >= MAX_GROUP_DEPTH {
        return Some("a nested group deeper than 16");
    }
    let names: Vec<String> = fields.iter().map(|f| f.name.clone()).collect();
    if fields.is_empty() || names_bad(&names) {
        return Some("a nested group with no field, or an empty or repeated field name");
    }
    let mut rest = types;
    for f in fields {
        let n = f.inner.as_ref().map_or(1, |i| i.locals as usize);
        let Some((mine, after)) = rest.split_at_checked(n) else {
            return Some("a nested group whose fields cover more locals than it has");
        };
        let inner = f.inner.as_ref();
        if let Some(why) = inner.and_then(|i| kind_shape_error(&i.kind, mine, depth + 1)) {
            return Some(why);
        }
        rest = after;
    }
    (!rest.is_empty()).then_some("a nested group with locals no field covers")
}

fn check_spec_consts(k: &KernelFn) -> Result<(), KernelError> {
    for (i, c) in k.spec_consts.iter().enumerate() {
        let index = i as u32;
        let ty = match k.params.get(c.param as usize).map(|p| &p.kind) {
            Some(ParamKind::Scalar { ty, .. }) => *ty,
            _ => return Err(KernelError::BadSpecConst { index }),
        };
        if k.spec_consts[..i].iter().any(|d| d.param == c.param) {
            return Err(KernelError::BadSpecConst { index });
        }
        let ok = match (c.default, types::int_range(ty)) {
            (SpecValue::Int(v), Some((lo, hi))) => (lo..=hi).contains(&v),
            (SpecValue::Float(_), None) => true,
            _ => false,
        };
        if !ok {
            return Err(KernelError::BadSpecConst { index });
        }
    }
    Ok(())
}

fn check_restrict(k: &KernelFn) -> Result<(), KernelError> {
    for (i, p) in k.restrict_params.iter().enumerate() {
        let is_buffer = matches!(
            k.params.get(*p as usize).map(|p| &p.kind),
            Some(ParamKind::Buffer { .. })
        );
        if !is_buffer || k.restrict_params[..i].contains(p) {
            return Err(KernelError::BadRestrict { index: i as u32 });
        }
    }
    Ok(())
}

fn check_block(k: &KernelFn, b: &Block, sc: &mut Scope) -> Result<(), KernelError> {
    let mut declared_here: Vec<usize> = Vec::new();
    let mut terminated = false;
    for st in &b.0 {
        if terminated {
            return Err(KernelError::Unreachable);
        }
        terminated = check_stmt(k, st, sc, &mut declared_here)?;
    }
    for i in declared_here {
        sc.in_scope[i] = false;
    }
    Ok(())
}

/// An `AtomicRmwL2`: a buffer element only, with a memory order its form takes.
fn check_rmw_l2(
    k: &KernelFn,
    st: &Stmt,
    sc: &mut Scope,
    declared_here: &mut Vec<usize>,
) -> Result<(), KernelError> {
    let Stmt::AtomicRmwL2 {
        op,
        place,
        value,
        old,
        order,
        scope,
        ..
    } = st
    else {
        unreachable!("check_rmw_l2 is called for an AtomicRmwL2 only")
    };
    if !matches!(place, Place::Logical { .. } | Place::Raw { .. }) {
        return Err(KernelError::AtomicUnsupported {
            what: "an AtomicRmwL2 on other than a buffer element",
        });
    }
    let allowed = if old.is_some() {
        matches!(
            order,
            MemoryOrder::Relaxed
                | MemoryOrder::Acquire
                | MemoryOrder::Release
                | MemoryOrder::AcqRel
        )
    } else {
        matches!(order, MemoryOrder::Relaxed | MemoryOrder::Release)
    };
    if !allowed {
        return Err(KernelError::AtomicUnsupported {
            what: "an AtomicRmwL2 with a memory order its form does not take",
        });
    }
    let form = AtomicForm {
        op: *op,
        site: AtomicSite {
            old: *old,
            scope: *scope,
        },
    };
    check_atomic(k, place, value, form, sc, declared_here)?;
    Ok(())
}

/// An `AtomicCasWeak`: a failure order of Relaxed, Acquire or SeqCst, then the compare-and-swap and the success flag.
fn check_cas_weak(
    k: &KernelFn,
    st: &Stmt,
    sc: &mut Scope,
    declared_here: &mut Vec<usize>,
) -> Result<(), KernelError> {
    let Stmt::AtomicCasWeak {
        place,
        expected,
        desired,
        old,
        stored,
        failure,
        scope,
        ..
    } = st
    else {
        unreachable!("check_cas_weak is called for an AtomicCasWeak only")
    };
    if !matches!(
        failure,
        MemoryOrder::Relaxed | MemoryOrder::Acquire | MemoryOrder::SeqCst
    ) {
        return Err(KernelError::AtomicUnsupported {
            what: "an AtomicCasWeak with a failure order other than Relaxed, Acquire or SeqCst",
        });
    }
    let site = AtomicSite {
        old: *old,
        scope: *scope,
    };
    check_cas(k, place, [expected, desired], site, sc, declared_here)?;
    declare(k, *stored, Ty::Scalar(ElementKind::Bool), sc, declared_here)?;
    Ok(())
}

/// An `AtomicRmw`: a multicast reduction, or a read-modify-write of a place.
fn check_rmw(
    k: &KernelFn,
    st: &Stmt,
    sc: &mut Scope,
    declared_here: &mut Vec<usize>,
) -> Result<(), KernelError> {
    let Stmt::AtomicRmw {
        op,
        place,
        value,
        old,
        order,
        scope,
    } = st
    else {
        unreachable!("check_rmw is called for an AtomicRmw only")
    };
    if matches!(place, Place::Multicast { .. }) {
        let red = MulticastRed {
            op: *op,
            old: *old,
            order: *order,
            scope: *scope,
        };
        return check_multicast_red(k, place, value, red, sc);
    }
    let form = AtomicForm {
        op: *op,
        site: AtomicSite {
            old: *old,
            scope: *scope,
        },
    };
    check_atomic(k, place, value, form, sc, declared_here)?;
    Ok(())
}

/// An `AtomicRmw` or an `AtomicCas`.
fn check_atomic_stmt(
    k: &KernelFn,
    st: &Stmt,
    sc: &mut Scope,
    declared_here: &mut Vec<usize>,
) -> Result<(), KernelError> {
    match st {
        Stmt::AtomicRmw { .. } => check_rmw(k, st, sc, declared_here)?,
        Stmt::AtomicRmwL2 { .. } => check_rmw_l2(k, st, sc, declared_here)?,
        Stmt::AtomicCas {
            place,
            expected,
            desired,
            old,
            scope,
            ..
        } => {
            let site = AtomicSite {
                old: *old,
                scope: *scope,
            };
            check_cas(k, place, [expected, desired], site, sc, declared_here)?;
        }
        Stmt::AtomicCasWeak { .. } => check_cas_weak(k, st, sc, declared_here)?,
        _ => unreachable!("check_atomic_stmt is called for atomic statements only"),
    }
    Ok(())
}

/// The statements that synchronize or call: atomics, fences, calls and barriers.
fn check_sync_stmt(
    k: &KernelFn,
    st: &Stmt,
    sc: &mut Scope,
    declared_here: &mut Vec<usize>,
) -> Result<(), KernelError> {
    match st {
        Stmt::AtomicRmw { .. }
        | Stmt::AtomicRmwL2 { .. }
        | Stmt::AtomicCas { .. }
        | Stmt::AtomicCasWeak { .. } => {
            check_atomic_stmt(k, st, sc, declared_here)?;
        }
        Stmt::Fence { scope, order } => {
            if matches!(order, MemoryOrder::Relaxed) {
                return Err(KernelError::SyncUnsupported {
                    what: "a Relaxed Fence (it would order nothing; use Acquire, Release, AcqRel or SeqCst)",
                });
            }
            if !scope_ok(k, *scope) {
                return Err(KernelError::SyncUnsupported {
                    what: "a Fence scope other than Subgroup, Block, Device or (with launch cluster dims) Cluster",
                });
            }
        }
        Stmt::ProxyFence { space } => {
            if !matches!(space, MemorySpace::Shared | MemorySpace::Global) {
                return Err(KernelError::SyncUnsupported {
                    what: "a ProxyFence over a space other than Shared or Global (the .shared::cluster form is not modelled)",
                });
            }
        }
        Stmt::ClusterProxyFence { .. } => {
            if !scope_ok(k, crate::exec::Scope::Cluster) {
                return Err(KernelError::SyncUnsupported {
                    what: "a ClusterProxyFence in a launch with no cluster dimensions",
                });
            }
        }
        Stmt::Collective { .. } => collective::check_collective(k, st, sc, declared_here)?,
        // no control rule: reading the active lanes under a divergent branch is its purpose
        Stmt::ActiveMask { result } => {
            if k.launch.is_none() {
                return Err(KernelError::ExecWithoutLaunch);
            }
            declare(k, *result, Ty::Scalar(ElementKind::U32), sc, declared_here)?;
        }
        Stmt::MaskedSync { members } => participants::check_masked_sync(k, members, sc)?,
        Stmt::MaskedCollective { .. } => {
            participants::check_masked_collective(k, st, sc, declared_here)?;
        }
        Stmt::CollectiveTuple { .. } => {
            collective::check_collective_tuple(k, st, sc, declared_here)?;
        }
        Stmt::Mma { .. } => mma::check_mma(k, st)?,
        Stmt::TileLoad { .. }
        | Stmt::TileMma { .. }
        | Stmt::TileFill { .. }
        | Stmt::TileConvert { .. }
        | Stmt::TileAxpby { .. }
        | Stmt::TileShape { .. }
        | Stmt::TileStore { .. } => tile::check_tile(k, st, sc)?,
        Stmt::Wgmma { .. } => wgmma::check_wgmma(k, st, sc)?,
        Stmt::WgmmaSparse { .. } => wgmma::check_wgmma_sparse(k, st, sc)?,
        Stmt::WgmmaFence | Stmt::WgmmaCommit | Stmt::WgmmaWait { .. } => {}
        Stmt::GridDepWait | Stmt::GridDepLaunchDependents => {}
        Stmt::Tcgen05Mma { .. }
        | Stmt::Tcgen05MmaPair { .. }
        | Stmt::Tcgen05Cp { .. }
        | Stmt::Tcgen05Shift { .. }
        | Stmt::MmaRawDescriptor { .. }
        | Stmt::Tcgen05CommitMulticast { .. }
        | Stmt::Tcgen05Ld { .. }
        | Stmt::Tcgen05St { .. }
        | Stmt::Tcgen05Alloc { .. }
        | Stmt::Tcgen05Dealloc { .. }
        | Stmt::Tcgen05RelinquishPermit
        | Stmt::Tcgen05WaitLd
        | Stmt::Tcgen05WaitSt
        | Stmt::Tcgen05Fence { .. } => tcgen05::check_tcgen05(k, st, sc)?,
        Stmt::MatrixLoad { .. } => matrix::check_matrix_load(k, st, sc)?,
        Stmt::MbarInit { .. }
        | Stmt::MbarArrive { .. }
        | Stmt::MbarArriveDrop { .. }
        | Stmt::MbarCompleteTx { .. }
        | Stmt::MbarExpectTx { .. }
        | Stmt::Tcgen05Commit { .. }
        | Stmt::MbarInval { .. }
        | Stmt::MbarWait { .. } => mbar::check_mbar(k, st, sc)?,
        Stmt::MbarTestWait { result, .. } => {
            mbar::check_mbar(k, st, sc)?;
            declare(k, *result, Ty::Scalar(ElementKind::Bool), sc, declared_here)?;
        }
        Stmt::MbarInitFence => {}
        Stmt::MatrixStore { .. } => matrix::check_matrix_store(k, st, sc)?,
        Stmt::CopyAsync { .. } | Stmt::AsyncCommit | Stmt::AsyncWait { .. } => {
            async_copy::check_async(k, st, sc)?;
        }
        Stmt::CopyBulk { .. } => mbar::check_copy_bulk(k, st, sc)?,
        Stmt::PrefetchBulk { .. } => mbar::check_prefetch_bulk(k, st, sc)?,
        Stmt::Prefetch { .. } => mbar::check_prefetch(k, st, sc)?,
        Stmt::CopyBulkMulticast { .. } => mbar::check_copy_bulk_multicast(k, st, sc)?,
        Stmt::MbarCluster { .. } => mbar::check_mbar_cluster(k, st, sc)?,
        Stmt::CopyUnpack { .. } => mbar::check_copy_unpack(k, st, sc)?,
        Stmt::CopyBulkStore { .. } => mbar::check_copy_bulk_store(k, st, sc)?,
        Stmt::CopyBulkReduce { .. } => bulk_peer::check_copy_bulk_reduce(k, st, sc)?,
        Stmt::CopyBulkCluster { .. } => bulk_peer::check_copy_bulk_cluster(k, st, sc)?,
        Stmt::StoreAsyncCluster { .. } => store_async::check_store_async_cluster(k, st, sc)?,
        Stmt::AsyncCopyArrive { .. } => mbar::check_mbar(k, st, sc)?,
        Stmt::BulkCommit | Stmt::BulkWait { .. } => {}
        Stmt::CopyTensor { .. }
        | Stmt::CopyTensorMulticast { .. }
        | Stmt::PrefetchTensor { .. }
        | Stmt::CopyTensorStore { .. }
        | Stmt::GatherTensor { .. }
        | Stmt::ScatterTensor { .. }
        | Stmt::TensorMapReplace { .. }
        | Stmt::TensorMapFence { .. }
        | Stmt::TensorMapCopyFence { .. } => {
            tensor_map::check_tensor_map(k, st, sc)?;
        }
        Stmt::ExternCall {
            decl,
            args,
            results,
            places,
        } => extern_call::check_extern_call(k, (*decl, args, results, places), sc, declared_here)?,
        Stmt::Call {
            callee,
            args,
            result,
        } => check_call(k, (*callee, args, *result), sc, declared_here)?,
        Stmt::LaunchGrid {
            callee,
            grid,
            block,
            args,
            ..
        } => launch_grid::check_launch_grid(k, (*callee, grid, *block, args), sc)?,
        Stmt::CallTuple {
            callee,
            args,
            results,
        } => check_call_tuple(k, (*callee, args, results), sc, declared_here)?,
        Stmt::Barrier { scope, kind } => {
            let warpgroup = *kind == BarrierKind::Full && whole_warpgroups(k, *scope);
            if !(scope_ok(k, *scope) || warpgroup) {
                return Err(KernelError::BadBarrierScope);
            }
            let Some(launch) = k.launch.as_ref() else {
                return Err(KernelError::ExecWithoutLaunch);
            };
            if let BarrierKind::Named { id, count } | BarrierKind::NamedArrive { id, count } = kind
            {
                check_named(*scope, (*id, *count), launch.block)?;
            }
            if matches!(
                kind,
                BarrierKind::ClusterArrive { .. } | BarrierKind::ClusterWait
            ) && *scope != ExecScope::Cluster
            {
                return Err(KernelError::ParticipantsUnsupported {
                    what: "a split cluster barrier of a scope other than Cluster",
                });
            }
        }
        _ => unreachable!("check_sync_stmt is called for sync statements only"),
    }
    Ok(())
}

/// A `LaneShuffle`: values of one scalar type, each index in range, one result local per index.
fn check_lane_shuffle(
    k: &KernelFn,
    (values, lanes, results): (&[ScalarExpr], &[u8], &[u32]),
    sc: &mut Scope,
    declared_here: &mut Vec<usize>,
) -> Result<(), KernelError> {
    let refuse = |what| Err(KernelError::TypeMismatch { what });
    if lanes.is_empty() || lanes.len() != results.len() {
        return refuse("a LaneShuffle takes one result local per lane index, at least one");
    }
    if lanes.iter().any(|&i| usize::from(i) >= values.len()) {
        return refuse("a LaneShuffle lane index past the last value");
    }
    let mut ty = None;
    for value in values {
        let t = check_expr(k, value, sc)?;
        if !matches!(t, Ty::Scalar(_)) || ty.replace(t).is_some_and(|first| first != t) {
            return refuse("the values of a LaneShuffle are scalars of one type");
        }
    }
    // values is not empty: an index is in range of it
    let Some(ty) = ty else {
        return refuse("a LaneShuffle lane index past the last value");
    };
    for &result in results {
        declare(k, result, ty, sc, declared_here)?;
    }
    Ok(())
}

/// Whether `scope` is `Warpgroup` in a launch made of whole warpgroups: 32-lane subgroups and a block `[x, 1, 1]` with `x` a
/// multiple of 128. A `Full` `Barrier` and a `Shuffle` or `Broadcast` collective ask this: a fence, an atomic and an extern
/// call admit no `Warpgroup` scope.
fn whole_warpgroups(k: &KernelFn, scope: ExecScope) -> bool {
    scope == ExecScope::Warpgroup
        && k.launch.is_some_and(|l| {
            let [x, y, z] = l.block;
            matches!(l.subgroup, Some(s) if s.min == 32 && s.max == 32)
                && y == 1
                && z == 1
                && x % 128 == 0
        })
}

/// Whether a barrier, fence or atomic may name `scope`: `Subgroup`, `Block` and `Device` always, `Cluster` only in a
/// launch that has cluster dimensions; `Thread` has no semantics.
fn scope_ok(k: &KernelFn, scope: ExecScope) -> bool {
    match scope {
        ExecScope::Subgroup | ExecScope::Block | ExecScope::Device => true,
        ExecScope::Cluster => k.launch.is_some_and(|l| l.cluster.is_some()),
        ExecScope::System => k.launch.is_some_and(|l| l.devices > 1),
        _ => false,
    }
}

/// A `Call` against the signature of its callee: arity, each argument's kind and type, the buffer roles
/// the caller really has, and the result local's type (`docs/options-u3-calls.md`, Q2 and Q5).
fn check_call(
    k: &KernelFn,
    (callee, args, result): (u32, &[CallArg], Option<u32>),
    sc: &mut Scope,
    declared_here: &mut Vec<usize>,
) -> Result<(), KernelError> {
    let sig = check_callee_args(k, (callee, args), sc)?;
    match (result, sig.result) {
        (Some(local), Some(ty)) => declare(k, local, ty, sc, declared_here)?,
        (Some(_), None) => {
            return Err(KernelError::CallResult {
                what: "a result is asked of a callee that has none",
            });
        }
        (None, _) => {}
    }
    Ok(())
}

/// A `CallTuple`: the same argument checks as a `Call`, and one result local per value the callee returns, each of
/// the value's type.
fn check_call_tuple(
    k: &KernelFn,
    (callee, args, results): (u32, &[CallArg], &[u32]),
    sc: &mut Scope,
    declared_here: &mut Vec<usize>,
) -> Result<(), KernelError> {
    let sig = check_callee_args(k, (callee, args), sc)?;
    let tys: Vec<Ty> = sig.result.into_iter().chain(sig.extra).collect();
    if results.len() != tys.len() {
        return Err(KernelError::CallResult {
            what: "a CallTuple that does not name one local per value its callee returns",
        });
    }
    for (local, ty) in results.iter().zip(tys) {
        declare(k, *local, ty, sc, declared_here)?;
    }
    Ok(())
}

/// Resolve the callee and check the arguments against its parameters (arity, kind, type, buffer role).
fn check_callee_args(
    k: &KernelFn,
    (callee, args): (u32, &[CallArg]),
    sc: &Scope,
) -> Result<CalleeSig, KernelError> {
    if sc.callees.is_empty() {
        return Err(KernelError::CallUnsupported {
            what: "a Call outside a module: check it with check_module",
        });
    }
    let Some(sig) = sc.callees.get(callee as usize).cloned() else {
        return Err(KernelError::BadCallee { callee });
    };
    if args.len() != sig.params.len() {
        return Err(KernelError::CallArity {
            expected: sig.params.len(),
            found: args.len(),
        });
    }
    for (i, (a, p)) in args.iter().zip(&sig.params).enumerate() {
        check_call_arg(k, i, (a, p), sc)?;
    }
    Ok(sig)
}

/// A [`CallArg::Group`] (argument `i`, group `g`) against the callee's parameter: only a struct parameter takes one (never a buffer: an
/// aggregate is never stored to memory or aliased); the group exists, every member is in scope, and the members match the parameter's
/// fields in count and element type.
fn check_group_arg(
    k: &KernelFn,
    (i, g): (usize, u32),
    param: &ParamKind,
    sc: &Scope,
) -> Result<(), KernelError> {
    let bad = |what| Err(KernelError::CallArgMismatch { arg: i, what });
    let ParamKind::Struct { fields } = param else {
        return bad(
            "a group passed to a parameter that is not a struct (an aggregate is never stored to memory or aliased)",
        );
    };
    let Some(grp) = k.groups.get(g as usize) else {
        return bad("a group the caller does not declare");
    };
    if grp.locals.len() != fields.len() {
        return bad("a group with a different number of locals than its parameter's fields");
    }
    for (&l, f) in grp.locals.iter().zip(fields) {
        if let Some((space, role)) = f.pointer {
            if let Some(what) = pointer::check_ptr_arg(k, l, (f.ty, space, role), sc) {
                return bad(what);
            }
            continue;
        }
        if pointer::is_pointer(k, l) {
            return bad("a pointer member for a field that is not a pointer");
        }
        use_local(k, l, sc)?;
        if k.locals[l as usize].ty() != Ty::Scalar(f.ty) {
            return bad("a group member of a different type than its parameter's field");
        }
    }
    Ok(())
}

/// Scalar values passed for the struct parameter `i` with these `fields`.
fn check_struct_arg(
    k: &KernelFn,
    i: usize,
    (vals, fields): (&[ScalarExpr], &[StructField]),
    sc: &Scope,
) -> Result<(), KernelError> {
    let bad = |what| Err(KernelError::CallArgMismatch { arg: i, what });
    if fields.iter().any(|f| f.pointer.is_some()) {
        return bad("a struct with a pointer field takes a group, not scalar values");
    }
    if vals.len() != fields.len() {
        return bad("a struct argument with a different number of fields than its parameter");
    }
    for (e, f) in vals.iter().zip(fields) {
        if check_expr(k, e, sc)? != Ty::Scalar(f.ty) {
            return bad("a struct field of a different type than its parameter's field");
        }
    }
    Ok(())
}

/// One argument against the parameter in its position.
fn check_call_arg(
    k: &KernelFn,
    i: usize,
    (arg, param): (&CallArg, &ParamKind),
    sc: &Scope,
) -> Result<(), KernelError> {
    let bad = |what| Err(KernelError::CallArgMismatch { arg: i, what });
    match (arg, param) {
        (CallArg::Scalar(e), ParamKind::Scalar { ty, .. }) => {
            if check_expr(k, e, sc)? == Ty::Scalar(*ty) {
                Ok(())
            } else {
                bad("a scalar argument of a different type than its parameter")
            }
        }
        (CallArg::Buffer(b), ParamKind::Buffer { elem, role, rank }) => {
            match k.params.get(*b as usize).map(|p| &p.kind) {
                Some(ParamKind::Buffer {
                    elem: e,
                    role: r,
                    rank: n,
                }) => buffer_fits((*elem, *role, *rank), (*e, *r, *n)).map_or(Ok(()), bad),
                _ => bad("a buffer argument that is not a buffer parameter of the caller"),
            }
        }
        (CallArg::Alloc(a), ParamKind::Buffer { elem, role, rank }) => {
            let Some(d) = k.allocs.get(*a as usize) else {
                return bad("an allocation the caller does not declare");
            };
            alloc_fits((*elem, *role, *rank), (d.elem, d.space)).map_or(Ok(()), bad)
        }
        (CallArg::Struct(vals), ParamKind::Struct { fields }) => {
            check_struct_arg(k, i, (vals, fields), sc)
        }
        (
            CallArg::Ptr(l),
            ParamKind::Pointer {
                elem, space, role, ..
            },
        ) => pointer::check_ptr_arg(k, *l, (*elem, *space, *role), sc).map_or(Ok(()), bad),
        (CallArg::Group(g), p) => check_group_arg(k, (i, *g), p, sc),
        _ => bad("an argument of a different kind than its parameter"),
    }
}

/// Why the caller's buffer `(elem, role, rank)` cannot be passed to the callee's `(elem, role, rank)`.
fn buffer_fits(
    callee: (ElementKind, BufferRole, Option<u8>),
    caller: (ElementKind, BufferRole, Option<u8>),
) -> Option<&'static str> {
    let ((ce, cr, cn), (e, r, n)) = (callee, caller);
    if ce != e {
        Some("a buffer of a different element type than its parameter")
    } else if (cr.reads() && !r.reads()) || (cr.writes() && !r.writes()) {
        Some("a buffer without the role the callee uses it with")
    } else if matches!((cn, n), (Some(x), Some(y)) if x != y) {
        Some("a buffer of a different rank than its parameter")
    } else {
        None
    }
}

/// Why the caller's allocation `(elem, space)` cannot be passed to the callee's buffer parameter.
fn alloc_fits(
    callee: (ElementKind, BufferRole, Option<u8>),
    alloc: (ElementKind, MemorySpace),
) -> Option<&'static str> {
    let ((ce, cr, cn), (e, space)) = (callee, alloc);
    if ce != e {
        Some("an allocation of a different element type than its parameter")
    } else if space.is_tile() {
        Some("a tile passed to a callee, which would reach it with ordinary accesses")
    } else if space == MemorySpace::Tensor {
        Some("tensor memory passed to a callee, which would reach it with ordinary accesses")
    } else if space == MemorySpace::Constant && cr.writes() {
        Some("a Constant allocation passed to a callee that writes it")
    } else if cn != Some(1) {
        Some("an allocation is one-dimensional, its parameter must declare rank 1")
    } else {
        None
    }
}

/// Check one statement; `Ok(true)` when it unconditionally leaves the block (`Break`,
/// `Continue`, `Return`).
fn check_stmt(
    k: &KernelFn,
    st: &Stmt,
    sc: &mut Scope,
    declared_here: &mut Vec<usize>,
) -> Result<bool, KernelError> {
    match st {
        Stmt::Let { local, init } => {
            let ty = check_expr(k, init, sc)?;
            declare(k, *local, ty, sc, declared_here)?;
        }
        Stmt::Load { local, place } => check_load(k, *local, place, sc, declared_here)?,
        Stmt::LaneShuffle {
            values,
            lanes,
            results,
        } => check_lane_shuffle(k, (values, lanes, results), sc, declared_here)?,
        Stmt::MulticastLoadReduce { .. } => check_multicast_load_reduce(k, st, sc, declared_here)?,
        Stmt::Assign { local, value } => check_assign(k, *local, value, sc)?,
        // a well-formed one was rewritten away by `resolve_aggregates` before this walk
        // lowered before this walk, or refused by `kernel_tile_value::lower`
        Stmt::TileBind { tile, .. } => {
            return Err(KernelError::TileValue(
                crate::kernel_tile_value::TileValueError::NotBound { tile: *tile },
            ));
        }
        Stmt::TileMap { dst, .. } => {
            return Err(KernelError::TileValue(
                crate::kernel_tile_value::TileValueError::NotBound { tile: *dst },
            ));
        }
        Stmt::LetGroup { .. } | Stmt::AssignGroup { .. } => {
            return Err(KernelError::AggregateStatement {
                why: "no such group, or not an aggregate with one leaf per local of it",
            });
        }
        Stmt::StoreAggregate { .. } => {
            return Err(KernelError::AggregateStatement {
                why: "not an aggregate with one leaf per member, and at least one member",
            });
        }
        Stmt::LoadGroup { .. } => {
            return Err(KernelError::AggregateStatement {
                why: "no such group, or not one member per local of it, and at least one",
            });
        }
        Stmt::LoadLanes { .. } | Stmt::StoreLanes { .. } => {
            return Err(KernelError::LaneAccess {
                why: "packed locals with the same lanes (a fill of the loaded type, given with a mask), and a buffer, allocation or view element",
            });
        }
        Stmt::Store { place, value } => check_store(k, place, value, sc)?,
        Stmt::MarkedLoad { local, place, mark } => {
            marked_place(k, place, *mark)?;
            if matches!(mark, AccessMark::Cache(op) if !op.on_load()) {
                return Err(KernelError::TypeMismatch {
                    what: "a cache operator that a load does not take",
                });
            }
            let elem = check_load_elem(k, place, sc)?;
            declare(k, *local, Ty::Scalar(elem), sc, declared_here)?;
        }
        Stmt::MarkedStore { place, value, mark } => check_marked_store(k, place, value, *mark, sc)?,
        Stmt::AtomicLoad {
            local,
            place,
            order,
            scope,
        } => {
            if !matches!(
                order,
                MemoryOrder::Relaxed | MemoryOrder::Acquire | MemoryOrder::SeqCst
            ) {
                return Err(KernelError::AtomicUnsupported {
                    what: "an AtomicLoad with an order other than Relaxed, Acquire or SeqCst",
                });
            }
            ordered_site(k, place, *scope)?;
            let elem = ordered_elem(check_load_elem(k, place, sc)?)?;
            declare(k, *local, Ty::Scalar(elem), sc, declared_here)?;
        }
        Stmt::AtomicStore {
            place,
            value,
            order,
            scope,
        } => {
            if !matches!(
                order,
                MemoryOrder::Relaxed | MemoryOrder::Release | MemoryOrder::SeqCst
            ) {
                return Err(KernelError::AtomicUnsupported {
                    what: "an AtomicStore with an order other than Relaxed, Release or SeqCst",
                });
            }
            ordered_site(k, place, *scope)?;
            check_atomic_store_value(k, place, value, sc)?;
        }
        Stmt::MaskedLoad {
            local,
            place,
            mask,
            fill,
        } => {
            if let Place::PtrBytes { local, .. } = place {
                return Err(KernelError::Pointer {
                    local: *local,
                    why: "a PtrBytes place in a MaskedLoad (only a plain Load takes one)",
                });
            }
            check_mask(k, mask, sc)?;
            let elem = check_load_elem(k, place, sc)?;
            if check_expr(k, fill, sc)? != Ty::Scalar(elem) {
                return Err(KernelError::TypeMismatch {
                    what: "MaskedLoad fill",
                });
            }
            declare(k, *local, Ty::Scalar(elem), sc, declared_here)?;
        }
        Stmt::MarkedMaskedLoad {
            local,
            place,
            mask,
            fill,
            mark,
        } => {
            if !matches!(mark, AccessMark::Cache(_) | AccessMark::Evict(_)) {
                return Err(KernelError::TypeMismatch {
                    what: "a MarkedMaskedLoad mark other than a cache operator or an eviction priority",
                });
            }
            if !matches!(place, Place::Logical { .. } | Place::Raw { .. }) {
                return Err(KernelError::TypeMismatch {
                    what: "a MarkedMaskedLoad through a place other than a buffer element",
                });
            }
            if matches!(mark, AccessMark::Cache(op) if !op.on_load()) {
                return Err(KernelError::TypeMismatch {
                    what: "a cache operator that a load does not take",
                });
            }
            check_mask(k, mask, sc)?;
            let elem = check_load_elem(k, place, sc)?;
            if check_expr(k, fill, sc)? != Ty::Scalar(elem) {
                return Err(KernelError::TypeMismatch {
                    what: "MarkedMaskedLoad fill",
                });
            }
            declare(k, *local, Ty::Scalar(elem), sc, declared_here)?;
        }
        Stmt::MaskedStore { place, value, mask } => {
            if matches!(place, Place::Multicast { .. }) {
                return Err(KernelError::MulticastUnsupported {
                    what: "a MaskedStore on a multicast place (guard a Store with an If)",
                });
            }
            check_mask(k, mask, sc)?;
            check_store(k, place, value, sc)?;
        }
        Stmt::AtomicRmw { .. }
        | Stmt::AtomicRmwL2 { .. }
        | Stmt::AtomicCas { .. }
        | Stmt::AtomicCasWeak { .. }
        | Stmt::Fence { .. }
        | Stmt::ProxyFence { .. }
        | Stmt::Collective { .. }
        | Stmt::ActiveMask { .. }
        | Stmt::MaskedSync { .. }
        | Stmt::MaskedCollective { .. }
        | Stmt::CollectiveTuple { .. }
        | Stmt::Mma { .. }
        | Stmt::Wgmma { .. }
        | Stmt::WgmmaSparse { .. }
        | Stmt::WgmmaFence
        | Stmt::WgmmaCommit
        | Stmt::WgmmaWait { .. }
        | Stmt::GridDepWait
        | Stmt::GridDepLaunchDependents
        | Stmt::Tcgen05Mma { .. }
        | Stmt::Tcgen05MmaPair { .. }
        | Stmt::Tcgen05Cp { .. }
        | Stmt::Tcgen05Shift { .. }
        | Stmt::MmaRawDescriptor { .. }
        | Stmt::Tcgen05Commit { .. }
        | Stmt::Tcgen05CommitMulticast { .. }
        | Stmt::Tcgen05Ld { .. }
        | Stmt::Tcgen05St { .. }
        | Stmt::Tcgen05Alloc { .. }
        | Stmt::Tcgen05Dealloc { .. }
        | Stmt::Tcgen05RelinquishPermit
        | Stmt::Tcgen05WaitLd
        | Stmt::Tcgen05WaitSt
        | Stmt::Tcgen05Fence { .. }
        | Stmt::MatrixLoad { .. }
        | Stmt::MbarInit { .. }
        | Stmt::MbarArrive { .. }
        | Stmt::MbarArriveDrop { .. }
        | Stmt::MbarCompleteTx { .. }
        | Stmt::MbarExpectTx { .. }
        | Stmt::MbarTestWait { .. }
        | Stmt::MbarInitFence
        | Stmt::MbarInval { .. }
        | Stmt::MbarWait { .. }
        | Stmt::MatrixStore { .. }
        | Stmt::TileLoad { .. }
        | Stmt::TileMma { .. }
        | Stmt::TileFill { .. }
        | Stmt::TileConvert { .. }
        | Stmt::TileAxpby { .. }
        | Stmt::TileShape { .. }
        | Stmt::TileStore { .. }
        | Stmt::CopyBulk { .. }
        | Stmt::PrefetchBulk { .. }
        | Stmt::Prefetch { .. }
        | Stmt::CopyBulkMulticast { .. }
        | Stmt::MbarCluster { .. }
        | Stmt::CopyUnpack { .. }
        | Stmt::CopyTensor { .. }
        | Stmt::CopyTensorMulticast { .. }
        | Stmt::PrefetchTensor { .. }
        | Stmt::CopyTensorStore { .. }
        | Stmt::GatherTensor { .. }
        | Stmt::ScatterTensor { .. }
        | Stmt::TensorMapReplace { .. }
        | Stmt::TensorMapFence { .. }
        | Stmt::ClusterProxyFence { .. }
        | Stmt::TensorMapCopyFence { .. }
        | Stmt::CopyAsync { .. }
        | Stmt::AsyncCommit
        | Stmt::AsyncWait { .. }
        | Stmt::CopyBulkStore { .. }
        | Stmt::CopyBulkReduce { .. }
        | Stmt::CopyBulkCluster { .. }
        | Stmt::StoreAsyncCluster { .. }
        | Stmt::AsyncCopyArrive { .. }
        | Stmt::BulkCommit
        | Stmt::BulkWait { .. }
        | Stmt::Call { .. }
        | Stmt::CallTuple { .. }
        | Stmt::ExternCall { .. }
        | Stmt::LaunchGrid { .. }
        | Stmt::Barrier { .. } => check_sync_stmt(k, st, sc, declared_here)?,
        Stmt::SetPtr { local, value } => {
            pointer::check_set_ptr(k, *local, value, sc, declared_here)?;
        }
        Stmt::StorePtr { array, index, from } => {
            pointer::check_store_ptr(k, *array, index, *from, sc)?;
        }
        Stmt::PtrToInt { local, from } => {
            pointer::check_ptr_to_int(k, *from, sc)?;
            declare(k, *local, Ty::Scalar(ElementKind::U64), sc, declared_here)?;
        }
        Stmt::PtrCompare {
            local, lhs, rhs, ..
        } => {
            pointer::check_ptr_compare(k, *lhs, *rhs, sc)?;
            declare(k, *local, Ty::Scalar(ElementKind::Bool), sc, declared_here)?;
        }
        Stmt::Assume { cond } => scalar_cond(k, cond, sc)?,
        Stmt::LaneFact { value, group, .. } => {
            let Some(l) = k.launch.as_ref() else {
                return Err(KernelError::ExecWithoutLaunch);
            };
            let fits = *group >= 2 && l.subgroup.is_none_or(|s| s.min % *group == 0);
            if *group < 2 || !group.is_power_of_two() || !fits {
                return Err(KernelError::TypeMismatch {
                    what: "a LaneFact group that is not a power of two of at least 2 dividing the subgroup size",
                });
            }
            match check_expr(k, value, sc)? {
                Ty::Scalar(
                    ElementKind::U8
                    | ElementKind::U16
                    | ElementKind::U32
                    | ElementKind::U64
                    | ElementKind::I8
                    | ElementKind::I16
                    | ElementKind::I32
                    | ElementKind::I64,
                ) => {}
                _ => {
                    return Err(KernelError::TypeMismatch {
                        what: "a LaneFact value that is not an integer",
                    });
                }
            }
        }
        Stmt::Trap => {}
        Stmt::Sleep { nanos } => check_sleep(k, nanos, sc)?,
        Stmt::ReadCounter { counter, result } => {
            if k.launch.is_none() {
                return Err(KernelError::ExecWithoutLaunch);
            }
            declare(
                k,
                *result,
                Ty::Scalar(counter.result_type()),
                sc,
                declared_here,
            )?;
        }
        Stmt::RegisterBudget { regs_per_thread } => register_budget::check(k, regs_per_thread)?,
        Stmt::StreamKShare { .. } | Stmt::WorkRequest { .. } | Stmt::GridRegisters { .. } => {
            grid_work::check(k, st, sc, declared_here)?;
        }
        Stmt::Sample { .. } => sample::check_sample(k, st, sc, declared_here)?,
        Stmt::ImageQuery { .. } => sample::check_image_query(k, st, sc, declared_here)?,
        Stmt::SurfaceStore { .. } => sample::check_surface_store(k, st, sc)?,
        Stmt::ReleaseAsyncGlobal { .. } => store_async::check_release_async_global(k, st, sc)?,
        Stmt::BindlessLoad { .. } | Stmt::BindlessStore { .. } => {
            bindless::check_bindless(k, st, sc, declared_here)?;
        }
        Stmt::MatVec { .. } | Stmt::OuterAccumulate { .. } => matvec::check_matvec(k, st, sc)?,
        Stmt::Print { parts } => check_print(k, parts, sc)?,
        Stmt::ScheduleHint { hint } => check_schedule_hint(*hint, sc)?,
        Stmt::If { cond, then, els } => {
            scalar_cond(k, cond, sc)?;
            check_block(k, then, sc)?;
            check_block(k, els, sc)?;
        }
        Stmt::For {
            local,
            start,
            end,
            step,
            body,
            unroll,
        } => {
            if matches!(unroll, crate::kernel::Unroll::Count(0)) {
                return Err(KernelError::UnrollUnsupported {
                    what: "an unroll factor of 0",
                });
            }
            check_for(k, *local, [start, end, step], body, sc)?;
        }
        Stmt::While { cond, body } => {
            scalar_cond(k, cond, sc)?;
            in_loop(k, body, sc)?;
        }
        Stmt::Break | Stmt::Continue => {
            if sc.loop_depth == 0 {
                return Err(KernelError::BreakOutsideLoop);
            }
            return Ok(true);
        }
        Stmt::Return => return Ok(true),
    }
    Ok(false)
}

/// A hint has no operands and no meaning; only its shape and, for a loop hint, its place can be wrong.
fn check_schedule_hint(hint: crate::kernel::ScheduleHint, sc: &Scope) -> Result<(), KernelError> {
    use crate::kernel::ScheduleHint as H;
    let why = match hint {
        H::GroupBarrier { size: 0, .. } => {
            "a scheduling group has at least one instruction (size >= 1)"
        }
        H::Loop { .. } | H::LoopWarpSpecialize if sc.loop_depth == 0 => {
            "a loop hint stands in the body of a loop"
        }
        H::Loop {
            stages: Some(0), ..
        } => "a loop has at least one pipeline stage",
        H::Interleave { phases: 0 | 1 } => "an interleave has at least two phases",
        _ => return Ok(()),
    };
    Err(KernelError::ScheduleHint { why })
}

fn check_load(
    k: &KernelFn,
    local: u32,
    place: &Place,
    sc: &mut Scope,
    declared_here: &mut Vec<usize>,
) -> Result<(), KernelError> {
    let elem = check_load_elem(k, place, sc)?;
    // a packed destination is a vector load of `lanes` consecutive elements (ROADMAP U15, slice 1): one access, from a buffer or an
    // allocation element, of the packed local's own element type
    let ty = match k.locals.get(local as usize).map(|d| d.ty()) {
        Some(Ty::Packed(e, lanes)) if e == elem => {
            vector_memory_place(place)?;
            Ty::Packed(e, lanes)
        }
        _ => Ty::Scalar(elem),
    };
    declare(k, local, ty, sc, declared_here)
}

/// A vector `Load` or `Store` reads or writes `lanes` consecutive elements of a buffer or of an allocation, one access: named by
/// element (`Logical`, `Alloc`), by byte offset (`Raw`, `AllocRaw`) or through a pointer (`Ptr`). A peer, a multicast element
/// and a tile have no such form here and are refused by name.
fn vector_memory_place(place: &Place) -> Result<(), KernelError> {
    if matches!(
        place,
        Place::Raw { .. } | Place::AllocRaw { .. } | Place::Ptr { .. }
    ) {
        return Ok(());
    }
    vector_access_place(place)
}

/// The places a two-lane atomic names (and the element-named half of [`vector_memory_place`]).
fn vector_access_place(place: &Place) -> Result<(), KernelError> {
    if matches!(place, Place::Logical { .. } | Place::Alloc { .. }) {
        return Ok(());
    }
    Err(KernelError::TypeMismatch {
        what: "a vector access (a packed local) through a place other than a buffer element or an allocation element",
    })
}

/// The element type of a readable `place`.
fn check_load_elem(k: &KernelFn, place: &Place, sc: &Scope) -> Result<ElementKind, KernelError> {
    if matches!(place, Place::Multicast { .. }) {
        return Err(KernelError::MulticastUnsupported {
            what: "a Load of a multicast place (a reducing read is a MulticastLoadReduce)",
        });
    }
    let (elem, role) = match place {
        Place::PtrBytes {
            local,
            byte_offset,
            elem,
        } => pointer::check_ptr_bytes_place(k, *local, byte_offset, *elem, sc)?,
        _ => check_place_raw_ok(k, place, sc)?,
    };
    if !role.reads() {
        return Err(match place {
            Place::Logical { buffer, .. }
            | Place::Peer { buffer, .. }
            | Place::Raw { buffer, .. }
            | Place::Multicast { buffer, .. } => KernelError::ReadFromWriteOnly { buffer: *buffer },
            Place::Alloc { alloc, .. }
            | Place::AllocRaw { alloc, .. }
            | Place::ClusterPeer { alloc, .. } => KernelError::BadPlace { buffer: *alloc },
            Place::View { view, .. } | Place::Tile { tile: view, .. } => {
                KernelError::BadPlace { buffer: *view }
            }
            Place::Ptr { local, .. } | Place::PtrBytes { local, .. } => KernelError::Pointer {
                local: *local,
                why: "a Load through a pointer that may name a write-only base",
            },
        });
    }
    Ok(elem)
}

/// A marked access names a buffer element, or (volatile only) an element of a `Shared` allocation.
fn marked_place(k: &KernelFn, place: &Place, mark: AccessMark) -> Result<(), KernelError> {
    match place {
        Place::Logical { .. } | Place::Raw { .. } => Ok(()),
        Place::Alloc { .. } | Place::AllocRaw { .. }
            if mark == AccessMark::Volatile && shared_element(k, place) =>
        {
            Ok(())
        }
        _ => Err(KernelError::TypeMismatch {
            what: "a marked access through a place other than a buffer element, or a Shared element when volatile",
        }),
    }
}

/// Whether `place` is an element of a `Shared` allocation.
fn shared_element(k: &KernelFn, place: &Place) -> bool {
    let (Place::Alloc { alloc, .. } | Place::AllocRaw { alloc, .. }) = place else {
        return false;
    };
    k.allocs
        .get(*alloc as usize)
        .is_some_and(|a| a.space == MemorySpace::Shared)
}

/// Where an `AtomicLoad` or `AtomicStore` runs: an atomic scope, and a buffer element or a `Shared` element.
fn ordered_site(k: &KernelFn, place: &Place, scope: ExecScope) -> Result<(), KernelError> {
    if !scope_ok(k, scope) {
        return Err(KernelError::AtomicUnsupported {
            what: "an atomic scope other than Subgroup, Block, Device or (with launch cluster dims) Cluster",
        });
    }
    let buffer = matches!(place, Place::Logical { .. } | Place::Raw { .. });
    if !buffer && !(matches!(place, Place::Alloc { .. }) && shared_element(k, place)) {
        return Err(KernelError::AtomicUnsupported {
            what: "an AtomicLoad or AtomicStore outside a buffer element or a Shared element",
        });
    }
    Ok(())
}

fn ordered_elem(elem: ElementKind) -> Result<ElementKind, KernelError> {
    if crate::types::int_range(elem).is_some()
        || matches!(elem, ElementKind::F32 | ElementKind::F64)
    {
        return Ok(elem);
    }
    Err(KernelError::AtomicUnsupported {
        what: "an AtomicLoad or AtomicStore of an element other than an integer, F32 or F64",
    })
}

fn check_atomic_store_value(
    k: &KernelFn,
    place: &Place,
    value: &ScalarExpr,
    sc: &Scope,
) -> Result<(), KernelError> {
    let Ty::Scalar(elem) = check_expr(k, value, sc)? else {
        return Err(KernelError::TypeMismatch {
            what: "a packed value in an AtomicStore",
        });
    };
    ordered_elem(elem)?;
    check_store(k, place, value, sc)
}

fn check_marked_store(
    k: &KernelFn,
    place: &Place,
    value: &ScalarExpr,
    mark: AccessMark,
    sc: &Scope,
) -> Result<(), KernelError> {
    marked_place(k, place, mark)?;
    if matches!(mark, AccessMark::Cache(op) if !op.on_store()) {
        return Err(KernelError::TypeMismatch {
            what: "a cache operator that a store does not take",
        });
    }
    if !matches!(check_expr(k, value, sc)?, Ty::Scalar(_)) {
        return Err(KernelError::TypeMismatch {
            what: "a packed value in a MarkedStore",
        });
    }
    check_store(k, place, value, sc)
}

/// A mask is a scalar of any type (tested `!= 0`, as a `Select` condition is).
fn check_mask(k: &KernelFn, mask: &ScalarExpr, sc: &Scope) -> Result<(), KernelError> {
    match check_expr(k, mask, sc)? {
        Ty::Scalar(_) => Ok(()),
        Ty::Packed(..) => Err(KernelError::TypeMismatch {
            what: "a packed mask",
        }),
    }
}

fn check_store(
    k: &KernelFn,
    place: &Place,
    value: &ScalarExpr,
    sc: &Scope,
) -> Result<(), KernelError> {
    let (elem, role) = check_place_raw_ok(k, place, sc)?;
    if !role.writes() {
        return Err(match place {
            Place::Logical { buffer, .. }
            | Place::Peer { buffer, .. }
            | Place::Raw { buffer, .. }
            | Place::Multicast { buffer, .. } => KernelError::WriteToReadOnly { buffer: *buffer },
            Place::Alloc { alloc, .. }
            | Place::AllocRaw { alloc, .. }
            | Place::ClusterPeer { alloc, .. } => KernelError::WriteToConstant { alloc: *alloc },
            Place::View { view, .. } | Place::Tile { tile: view, .. } => {
                KernelError::BadPlace { buffer: *view }
            }
            Place::Ptr { local, .. } | Place::PtrBytes { local, .. } => KernelError::Pointer {
                local: *local,
                why: "a Store through a pointer that may name a read-only base",
            },
        });
    }
    if matches!(place, Place::Multicast { .. }) && !multicast_store_elem(elem) {
        return Err(KernelError::MulticastUnsupported {
            what: "a multicast Store of an element other than I32, U32, F32, F16 or Bf16",
        });
    }
    let subbyte =
        types::is_subbyte_int(elem) || matches!(elem, ElementKind::F4E2M1 | ElementKind::B1);
    if subbyte && !is_private_alloc_place(k, place) {
        // a sub-byte Store is a read-modify-write of a byte two threads share (ROADMAP U9b, ruled 2026-11-05); a `Private`
        // allocation is one thread's, so no byte is shared and the store is allowed (an MMA fragment of 4-bit elements)
        return Err(KernelError::TypeMismatch {
            what: "a Store of a sub-byte element outside a Private allocation (shared and global sub-byte buffers are read-only in kernels)",
        });
    }
    match check_expr(k, value, sc)? {
        Ty::Scalar(t) if t == elem => Ok(()),
        // a packed value stored whole is a vector store of its lanes into consecutive elements (ROADMAP U15, slice 1)
        Ty::Packed(e, _) if e == elem => vector_memory_place(place),
        _ => Err(KernelError::TypeMismatch { what: "Store" }),
    }
}

/// Whether `place` is an element of a `Private` allocation (one thread's own storage).
fn is_private_alloc_place(k: &KernelFn, place: &Place) -> bool {
    matches!(place, Place::Alloc { alloc, .. }
        if k.allocs.get(*alloc as usize).is_some_and(|a| a.space == MemorySpace::Private))
}

/// The parts of an `AtomicRmw` on a multicast place other than its place and operand.
#[derive(Clone, Copy)]
struct MulticastRed {
    op: AtomicOp,
    old: Option<u32>,
    order: MemoryOrder,
    scope: ExecScope,
}

/// An `AtomicRmw` on a `Place::Multicast` (`multimem.red`, ROADMAP U12 slice 3 and U24): a `ReadWrite` buffer in a launch of
/// several devices, a `Block`, `Cluster`, `Device` or `System` scope (`.cta`, `.cluster`, `.gpu`, `.sys`), a `Relaxed` or `Release`
/// order (`.relaxed`, `.release`), no old value (the instruction has no destination), and an op and element `multicast_red_ok` admits.
fn check_multicast_red(
    k: &KernelFn,
    place: &Place,
    value: &ScalarExpr,
    red: MulticastRed,
    sc: &Scope,
) -> Result<(), KernelError> {
    let refuse = |what| Err(KernelError::MulticastUnsupported { what });
    let (elem, role) = check_place(k, place, sc)?;
    if !(role.reads() && role.writes()) {
        return Err(KernelError::AtomicUnsupported {
            what: "an atomic on a buffer that is not ReadWrite",
        });
    }
    if !matches!(
        red.scope,
        ExecScope::Block | ExecScope::Cluster | ExecScope::Device | ExecScope::System
    ) {
        return refuse(
            "a multicast AtomicRmw at a scope other than Block, Cluster, Device or System (multimem.red takes .cta, .cluster, .gpu, .sys)",
        );
    }
    if !matches!(red.order, MemoryOrder::Relaxed | MemoryOrder::Release) {
        return refuse(
            "a multicast AtomicRmw with an order other than Relaxed or Release (multimem.red takes .relaxed or .release)",
        );
    }
    if red.old.is_some() {
        return refuse(
            "a multicast AtomicRmw with an old value (multimem.red has no destination operand, so no old value)",
        );
    }
    if !multicast_red_ok(red.op, elem) {
        return refuse(
            "a multicast AtomicRmw other than Add, Min, Max, And, Or or Xor on I32/U32/I64/U64, or Add on F32/F64/F16/Bf16 (multimem.red has no exchange, increment or decrement, and .and/.or/.xor take .b32/.b64 only)",
        );
    }
    // `multimem.red.f16x2`/`.bf16x2`: a pair of `F16` or `Bf16` lanes added into two consecutive elements (U12b)
    let pair = matches!(elem, ElementKind::F16 | ElementKind::Bf16);
    let ty = check_expr(k, value, sc)?;
    if ty != Ty::Scalar(elem) && !(pair && ty == Ty::Packed(elem, 2)) {
        return Err(KernelError::TypeMismatch { what: "AtomicRmw" });
    }
    Ok(())
}

/// A `MulticastLoadReduce` (`multimem.ld_reduce`, ROADMAP U12 slice 4): a readable [`Place::Multicast`] in a launch of
/// several devices, a `Relaxed` or `Acquire` order, and an op and element `multicast_ld_reduce_ok` admits; it declares
/// `local` with the element's type.
fn check_multicast_load_reduce(
    k: &KernelFn,
    stmt: &Stmt,
    sc: &mut Scope,
    declared_here: &mut Vec<usize>,
) -> Result<(), KernelError> {
    let Stmt::MulticastLoadReduce {
        local,
        place,
        op,
        order,
    } = stmt
    else {
        unreachable!("called for a MulticastLoadReduce");
    };
    let (local, op, order) = (*local, *op, *order);
    let refuse = |what| Err(KernelError::MulticastUnsupported { what });
    if !matches!(place, Place::Multicast { .. }) {
        return refuse("a MulticastLoadReduce on a place other than a multicast one");
    }
    let (elem, role) = check_place(k, place, sc)?;
    if !role.reads() {
        return Err(KernelError::ReadFromWriteOnly {
            buffer: match place {
                Place::Multicast { buffer, .. } => *buffer,
                _ => unreachable!("checked to be a multicast place"),
            },
        });
    }
    if !matches!(order, MemoryOrder::Relaxed | MemoryOrder::Acquire) {
        return refuse("a MulticastLoadReduce with an order other than Relaxed or Acquire");
    }
    if !multicast_ld_reduce_ok(op, elem) {
        return refuse(
            "a MulticastLoadReduce other than Add, Min, Max, And, Or or Xor on I32/U32/I64/U64, Add, Min or Max on F16/Bf16, or Add on F32/F64 (multimem.ld_reduce has no .min/.max on .f32 or .f64, .and/.or/.xor take .b32/.b64 only, and no integer type is narrower than 32 bits)",
        );
    }
    declare(k, local, Ty::Scalar(elem), sc, declared_here)
}

/// The ops and elements `multimem.ld_reduce` combines (PTX ISA 9.5, section 9.7.10.15; ROADMAP U12 slice 4 and U24): `Add`, `Min`,
/// `Max`, `And`, `Or`, `Xor` on `I32`, `U32`, `I64`, `U64`; `Add`, `Min`, `Max` on `F16`, `Bf16`; `Add` on `F32` and `F64`. `I64` `Add` is `.add.u64` (the ISA lists `.u64` and
/// `.s32` for `.add`; the sum is the same bits). No `.min`/`.max` on `.f32` or `.f64`, and no integer narrower than 32 bits.
fn multicast_ld_reduce_ok(op: AtomicOp, e: ElementKind) -> bool {
    match e {
        ElementKind::I32 | ElementKind::U32 | ElementKind::I64 | ElementKind::U64 => {
            multicast_int_op(op)
        }
        ElementKind::F16 | ElementKind::Bf16 => {
            matches!(op, AtomicOp::Add | AtomicOp::Min | AtomicOp::Max)
        }
        ElementKind::F32 | ElementKind::F64 => matches!(op, AtomicOp::Add),
        _ => false,
    }
}

/// The elements `multimem.st` writes (ROADMAP U12 slice 3).
fn multicast_store_elem(e: ElementKind) -> bool {
    matches!(
        e,
        ElementKind::I32
            | ElementKind::U32
            | ElementKind::F32
            | ElementKind::F16
            | ElementKind::Bf16
    )
}

/// The ops and elements `multimem.red` combines (PTX ISA 9.5, section 9.7.10.15; ROADMAP U12 slice 3, U12b, U24): `Add`, `Min`, `Max`,
/// `And`, `Or`, `Xor` on `I32`, `U32`, `I64`, `U64` (`.b32`/`.b64` for the bitwise ops; `I64` `Add` is `.add.u64`), `Add` on `F32`, `F16`,
/// `Bf16` (the oracle sums exactly and rounds once) and `F64`. A float `.redop` is `.add` only; there is no exchange, increment or decrement.
fn multicast_red_ok(op: AtomicOp, e: ElementKind) -> bool {
    match e {
        ElementKind::I32 | ElementKind::U32 | ElementKind::I64 | ElementKind::U64 => {
            multicast_int_op(op)
        }
        ElementKind::F32 | ElementKind::F16 | ElementKind::Bf16 | ElementKind::F64 => {
            matches!(op, AtomicOp::Add)
        }
        _ => false,
    }
}

/// The integer combines `multimem.red` and `multimem.ld_reduce` have: `.add`, `.min`, `.max`, `.and`, `.or`, `.xor`.
fn multicast_int_op(op: AtomicOp) -> bool {
    matches!(
        op,
        AtomicOp::Add
            | AtomicOp::Min
            | AtomicOp::Max
            | AtomicOp::And
            | AtomicOp::Or
            | AtomicOp::Xor
    )
}

/// The parts of an `AtomicRmw` other than its place and operand.
#[derive(Clone, Copy)]
struct AtomicForm {
    op: AtomicOp,
    site: AtomicSite,
}

/// An `AtomicRmw` (v1): a `ReadWrite` global buffer or `Shared` element, a value of the element's type,
/// a `Subgroup`, `Block` or `Device` scope, any memory order, and an `old` local (if any) of the element's type that this
/// statement declares.
fn check_atomic(
    k: &KernelFn,
    place: &Place,
    value: &ScalarExpr,
    form: AtomicForm,
    sc: &mut Scope,
    declared_here: &mut Vec<usize>,
) -> Result<(), KernelError> {
    let AtomicForm { op, site } = form;
    let elem = check_atomic_site(k, place, site, sc)?;
    let float_ok = matches!(
        op,
        AtomicOp::Add | AtomicOp::AddFtz | AtomicOp::Exchange | AtomicOp::Max | AtomicOp::Min
    ) && matches!(
        elem,
        ElementKind::F32 | ElementKind::F64 | ElementKind::F16 | ElementKind::Bf16
    );
    let wide_ok = !matches!(op, AtomicOp::Inc | AtomicOp::Dec) && wide_atomic(place, elem);
    if crate::types::int_range(elem).is_none() && !float_ok && !wide_ok {
        return Err(KernelError::AtomicUnsupported {
            what: "an atomic on a non-integer element (only an F16/Bf16/F32/F64 Add, Max, Min or Exchange is admitted)",
        });
    }
    if op == AtomicOp::AddFtz
        && !(elem == ElementKind::F32 && matches!(place, Place::Logical { .. }))
    {
        return Err(KernelError::AtomicUnsupported {
            what: "an AddFtz atomic outside an F32 buffer element",
        });
    }
    if matches!(op, AtomicOp::Inc | AtomicOp::Dec) && elem != ElementKind::U32 {
        return Err(KernelError::AtomicUnsupported {
            what: "an Inc or Dec atomic outside a U32 element (CUDA atomicInc/atomicDec, PTX atom.inc.u32/atom.dec.u32)",
        });
    }
    let ty = check_expr(k, value, sc)?;
    if ty == Ty::Packed(elem, 2) {
        check_packed_add(place, op, elem)?;
    } else if ty != Ty::Scalar(elem) {
        return Err(KernelError::TypeMismatch { what: "AtomicRmw" });
    }
    if let Some(local) = site.old {
        declare(k, local, ty, sc, declared_here)?;
    }
    Ok(())
}

/// The two-lane form of an `AtomicRmw` (ROADMAP U12b; PTX `atom.add.f16x2`, `.bf16x2`): an `Add` on a pair of `F16` or
/// `Bf16` elements, through a buffer or allocation element that names the first of them.
fn check_packed_add(place: &Place, op: AtomicOp, elem: ElementKind) -> Result<(), KernelError> {
    if op != AtomicOp::Add || !matches!(elem, ElementKind::F16 | ElementKind::Bf16) {
        return Err(KernelError::AtomicUnsupported {
            what: "a two-lane atomic other than an F16 or Bf16 Add",
        });
    }
    vector_access_place(place)
}

/// A 128-bit integer element an atomic takes (ROADMAP U64): `Add`, `Max`, `Min`, `And`, `Or`, `Xor`, `Exchange` and
/// `AtomicCas`, at any atomic place but the multicast one. CUDA documents 128-bit `atomicExch` and `atomicCAS` only, so an
/// emitter lowers the others as a compare-and-swap loop or declines them by name.
fn wide_atomic(place: &Place, elem: ElementKind) -> bool {
    matches!(elem, ElementKind::I128 | ElementKind::U128)
        && !matches!(place, Place::Multicast { .. })
}

/// An `AtomicCas`: an integer element at an atomic site, `expected` and `desired` of that type, and an
/// `old` local (if any) of that type.
fn check_cas(
    k: &KernelFn,
    place: &Place,
    [expected, desired]: [&ScalarExpr; 2],
    site: AtomicSite,
    sc: &mut Scope,
    declared_here: &mut Vec<usize>,
) -> Result<(), KernelError> {
    if matches!(place, Place::Multicast { .. }) {
        return Err(KernelError::MulticastUnsupported {
            what: "an AtomicCas on a multicast place (multimem has no compare-and-swap)",
        });
    }
    let elem = check_atomic_site(k, place, site, sc)?;
    if crate::types::int_range(elem).is_none() && !wide_atomic(place, elem) {
        return Err(KernelError::AtomicUnsupported {
            what: "an AtomicCas on a non-integer element (compare-and-exchange is integer only)",
        });
    }
    for e in [expected, desired] {
        if check_expr(k, e, sc)? != Ty::Scalar(elem) {
            return Err(KernelError::TypeMismatch { what: "AtomicCas" });
        }
    }
    if let Some(local) = site.old {
        declare(k, local, Ty::Scalar(elem), sc, declared_here)?;
    }
    Ok(())
}

/// What every atomic statement states about where it runs: the old-value local and the scope (the memory
/// order needs no check: every order is meaningful on a read-modify-write).
#[derive(Clone, Copy)]
struct AtomicSite {
    old: Option<u32>,
    scope: ExecScope,
}

/// The checks every atomic shares: a `Subgroup`, `Block` or `Device` scope, a `ReadWrite` global buffer or a
/// `Shared` allocation element. Returns the element type.
fn check_atomic_site(
    k: &KernelFn,
    place: &Place,
    site: AtomicSite,
    sc: &Scope,
) -> Result<ElementKind, KernelError> {
    // every memory order is meaningful on a read-modify-write (`SeqCst` is treated as `AcqRel`)
    if !scope_ok(k, site.scope) {
        return Err(KernelError::AtomicUnsupported {
            what: "an atomic scope other than Subgroup, Block, Device or (with launch cluster dims) Cluster",
        });
    }
    let outside_shared = match place {
        Place::Alloc { alloc, .. } => k
            .allocs
            .get(*alloc as usize)
            .is_some_and(|a| a.space != MemorySpace::Shared),
        _ => false,
    };
    if outside_shared {
        return Err(KernelError::AtomicUnsupported {
            what: "an atomic on an allocation outside Shared memory",
        });
    }
    // a buffer `Raw` place takes an atomic (an atomic through a pointer, ROADMAP U19); `AllocRaw` still does not
    let (elem, role) = if matches!(place, Place::Raw { .. }) {
        check_place_raw_ok(k, place, sc)?
    } else {
        check_place(k, place, sc)?
    };
    if !(role.reads() && role.writes()) {
        return Err(KernelError::AtomicUnsupported {
            what: "an atomic on a buffer that is not ReadWrite",
        });
    }
    Ok(elem)
}

fn check_assign(
    k: &KernelFn,
    local: u32,
    value: &ScalarExpr,
    sc: &Scope,
) -> Result<(), KernelError> {
    let ty = check_expr(k, value, sc)?;
    use_local(k, local, sc)?;
    let i = local as usize;
    if sc.param_local[i] {
        return Err(KernelError::ParamAssigned { local });
    }
    if sc.counter_local[i] {
        return Err(KernelError::CounterAssigned { local });
    }
    if sc.tys[i] != ty {
        return Err(KernelError::TypeMismatch { what: "Assign" });
    }
    Ok(())
}

/// A `For`: three integer bounds of one type, a counter declared by the loop itself, and a body
/// that may `Break` and `Continue`.
fn check_for(
    k: &KernelFn,
    local: u32,
    bounds: [&ScalarExpr; 3],
    body: &Block,
    sc: &mut Scope,
) -> Result<(), KernelError> {
    let t0 = check_expr(k, bounds[0], sc)?;
    let t1 = check_expr(k, bounds[1], sc)?;
    let t2 = check_expr(k, bounds[2], sc)?;
    let int = matches!(t0, Ty::Scalar(e) if types::int_range(e).is_some());
    if t0 != t1 || t1 != t2 || !int {
        return Err(KernelError::TypeMismatch { what: "For bounds" });
    }
    let mut counter = Vec::new();
    declare(k, local, t0, sc, &mut counter)?;
    sc.counter_local[local as usize] = true;
    let r = in_loop(k, body, sc);
    sc.counter_local[local as usize] = false;
    sc.in_scope[local as usize] = false;
    r
}

/// Check `body` one loop deeper.
fn in_loop(k: &KernelFn, body: &Block, sc: &mut Scope) -> Result<(), KernelError> {
    sc.loop_depth += 1;
    let r = check_block(k, body, sc);
    sc.loop_depth -= 1;
    r
}

fn declare(
    k: &KernelFn,
    local: u32,
    ty: Ty,
    sc: &mut Scope,
    declared_here: &mut Vec<usize>,
) -> Result<(), KernelError> {
    let i = local as usize;
    if i >= k.locals.len() {
        return Err(KernelError::UnknownLocal { local });
    }
    if sc.in_scope[i] {
        return Err(KernelError::Redeclared { local });
    }
    if pointer::is_pointer(k, local) {
        return Err(KernelError::Pointer {
            local,
            why: "a pointer local declared by something other than a SetPtr",
        });
    }
    if sc.tys[i] != ty {
        return Err(KernelError::TypeMismatch {
            what: "declaration and its local",
        });
    }
    sc.in_scope[i] = true;
    sc.ever_declared[i] = true;
    declared_here.push(i);
    Ok(())
}

fn use_local(k: &KernelFn, local: u32, sc: &Scope) -> Result<(), KernelError> {
    let i = local as usize;
    if i >= k.locals.len() {
        return Err(KernelError::UnknownLocal { local });
    }
    if pointer::is_pointer(k, local) {
        return Err(KernelError::Pointer {
            local,
            why: "a pointer local used as a value",
        });
    }
    if sc.in_scope[i] {
        Ok(())
    } else if sc.ever_declared[i] {
        Err(KernelError::OutOfScope { local })
    } else {
        Err(KernelError::UseBeforeLet { local })
    }
}

fn scalar_cond(k: &KernelFn, cond: &ScalarExpr, sc: &Scope) -> Result<(), KernelError> {
    match check_expr(k, cond, sc)? {
        Ty::Scalar(_) => Ok(()),
        Ty::Packed(..) => Err(KernelError::TypeMismatch {
            what: "condition (a packed value has no truth value)",
        }),
    }
}

fn check_sleep(k: &KernelFn, nanos: &ScalarExpr, sc: &Scope) -> Result<(), KernelError> {
    match check_expr(k, nanos, sc)? {
        Ty::Scalar(ElementKind::U8 | ElementKind::U16 | ElementKind::U32 | ElementKind::U64) => {
            Ok(())
        }
        _ => Err(KernelError::TypeMismatch {
            what: "a Sleep duration (an unsigned integer up to 64 bits)",
        }),
    }
}

fn check_print(k: &KernelFn, parts: &[PrintPart], sc: &Scope) -> Result<(), KernelError> {
    for part in parts {
        let PrintPart::Value(v) = part else { continue };
        // a record holds an `i128` or an `f64`: a type neither holds exactly is refused, not rounded
        let printable = match check_expr(k, v, sc)? {
            Ty::Scalar(t) => {
                t != ElementKind::F128
                    && crate::wide_int::wide_int_bits(t).is_none()
                    && (t == ElementKind::Bool
                        || types::int_range(t).is_some()
                        || types::is_cast_float_endpoint(t))
            }
            Ty::Packed(..) => false,
        };
        if !printable {
            return Err(KernelError::TypeMismatch {
                what: "a Print value (a bool, an integer up to 64 bits or a float up to f64; a packed value lane by lane)",
            });
        }
    }
    Ok(())
}

/// The place of a statement other than a plain `Load`/`Store` (and their masked forms): a [`Place::Raw`] is refused here by
/// name, since the async copies, the matrix and barrier statements have no raw-byte rules yet (ROADMAP U9c). The atomics take a
/// buffer `Raw` place through [`check_atomic_site`], which calls `check_place_raw_ok` itself.
fn check_place(
    k: &KernelFn,
    p: &Place,
    sc: &Scope,
) -> Result<(ElementKind, BufferRole), KernelError> {
    if let Place::Ptr { local, .. } | Place::PtrBytes { local, .. } = p {
        return Err(KernelError::Pointer {
            local: *local,
            why: "a Ptr place here (only Load, Store, MaskedLoad and MaskedStore take one)",
        });
    }
    if matches!(p, Place::Raw { .. } | Place::AllocRaw { .. }) {
        return Err(KernelError::TypeMismatch {
            what: "a Raw place here (only Load, Store, MaskedLoad and MaskedStore take one)",
        });
    }
    check_place_raw_ok(k, p, sc)
}

fn check_place_raw_ok(
    k: &KernelFn,
    p: &Place,
    sc: &Scope,
) -> Result<(ElementKind, BufferRole), KernelError> {
    let (buffer, coords, device) = match p {
        Place::Logical { buffer, coords } => (buffer, coords, None),
        Place::Peer {
            buffer,
            device,
            coords,
        } => (buffer, coords, Some(device)),
        Place::Multicast { buffer, coords } => {
            if !k.launch.is_some_and(|l| l.devices > 1) {
                return Err(KernelError::PeerUnsupported {
                    what: "a multicast place in a launch that spans one device",
                });
            }
            (buffer, coords, None)
        }
        Place::Tile { .. } => {
            return Err(KernelError::TypeMismatch {
                what: "a Tile place is an element of a tile value, in a Load or a Store only",
            });
        }
        Place::View { .. } => {
            return Err(KernelError::TypeMismatch {
                what: "a View place is an element of a declared view, in a Load or a Store only",
            });
        }
        Place::Alloc { alloc, index } => return check_alloc_place(k, *alloc, index, sc),
        Place::Ptr { local, offset } => return pointer::check_ptr_place(k, *local, offset, sc),
        // a typed read through a byte pointer is a `Load` only: `check_load_elem` takes it before this function does
        Place::PtrBytes { local, .. } => {
            return Err(KernelError::Pointer {
                local: *local,
                why: "a PtrBytes place here (only a Load takes one)",
            });
        }
        Place::Raw {
            buffer,
            byte_offset,
            elem,
        } => return check_raw_place(k, *buffer, byte_offset, *elem, sc),
        Place::AllocRaw {
            alloc,
            byte_offset,
            elem,
        } => return check_alloc_raw_place(k, *alloc, byte_offset, *elem, sc),
        Place::ClusterPeer {
            alloc,
            block,
            index,
        } => return check_peer_place(k, *alloc, (block, index), sc),
    };
    check_logical_place(k, *buffer, coords, device, sc)
}

/// A `Logical`, `Peer` or `Multicast` place: a buffer parameter indexed by integer coordinates (and a peer device).
fn check_logical_place(
    k: &KernelFn,
    buffer: u32,
    coords: &[ScalarExpr],
    device: Option<&ScalarExpr>,
    sc: &Scope,
) -> Result<(ElementKind, BufferRole), KernelError> {
    let bad = KernelError::BadPlace { buffer };
    let Some(Param {
        kind: ParamKind::Buffer { elem, role, rank },
        ..
    }) = k.params.get(buffer as usize)
    else {
        return Err(bad);
    };
    if rank.is_some_and(|r| usize::from(r) != coords.len()) {
        return Err(bad);
    }
    if let Some(d) = device {
        if !k.launch.is_some_and(|l| l.devices > 1) {
            return Err(KernelError::PeerUnsupported {
                what: "a peer place in a launch that spans one device",
            });
        }
        let int = matches!(check_expr(k, d, sc)?, Ty::Scalar(e) if types::int_range(e).is_some());
        if !int {
            return Err(bad);
        }
    }
    for c in coords {
        let int = matches!(check_expr(k, c, sc)?, Ty::Scalar(e) if types::int_range(e).is_some());
        if !int {
            return Err(bad);
        }
    }
    Ok((*elem, *role))
}

/// A `Raw` place (ROADMAP U9c): a buffer parameter, an integer byte offset, and an access type of a whole number of bytes. It
/// reads and writes as the buffer's role says; the access type need not be the buffer's element type.
fn check_raw_place(
    k: &KernelFn,
    buffer: u32,
    byte_offset: &ScalarExpr,
    elem: ElementKind,
    sc: &Scope,
) -> Result<(ElementKind, BufferRole), KernelError> {
    let bad = KernelError::BadPlace { buffer };
    let Some(Param {
        kind: ParamKind::Buffer { role, .. },
        ..
    }) = k.params.get(buffer as usize)
    else {
        return Err(bad);
    };
    if types::raw_access_bytes(elem).is_none() {
        return Err(KernelError::TypeMismatch {
            what: "a Raw place of an element that is not a whole number of bytes",
        });
    }
    let int =
        matches!(check_expr(k, byte_offset, sc)?, Ty::Scalar(e) if types::int_range(e).is_some());
    if !int {
        return Err(bad);
    }
    Ok((elem, *role))
}

/// An `AllocRaw` place (ROADMAP U9c): an existing `Shared` or `Private` allocation (`Shared` needs a launch), an integer byte
/// offset and an access type of a whole number of bytes. `Constant` (the oracle holds no initializer) and `Tensor` are refused.
fn check_alloc_raw_place(
    k: &KernelFn,
    alloc: u32,
    byte_offset: &ScalarExpr,
    elem: ElementKind,
    sc: &Scope,
) -> Result<(ElementKind, BufferRole), KernelError> {
    let Some(a) = k.allocs.get(alloc as usize) else {
        return Err(KernelError::BadPlace { buffer: alloc });
    };
    match a.space {
        MemorySpace::Tensor => {
            return Err(KernelError::Tcgen05Unsupported {
                what: "an ordinary access to tensor memory",
            });
        }
        MemorySpace::Tile | MemorySpace::WorkgroupTile => {
            return Err(KernelError::Tile {
                alloc,
                why: "an ordinary access to a Tile (only the tile statements reach one)",
            });
        }
        MemorySpace::Constant => {
            return Err(KernelError::TypeMismatch {
                what: "an AllocRaw place on a Constant allocation",
            });
        }
        MemorySpace::Global => {
            return Err(KernelError::TypeMismatch {
                what: "an AllocRaw place on a Global (scratch) allocation",
            });
        }
        MemorySpace::Shared if k.launch.is_none() => {
            return Err(KernelError::SharedWithoutLaunch { alloc });
        }
        _ => {}
    }
    if types::raw_access_bytes(elem).is_none() || types::elem_bits(a.elem) % 8 != 0 {
        return Err(KernelError::TypeMismatch {
            what: "an AllocRaw place of an element, or on an allocation, that is not a whole number of bytes",
        });
    }
    let int =
        matches!(check_expr(k, byte_offset, sc)?, Ty::Scalar(e) if types::int_range(e).is_some());
    if !int {
        return Err(KernelError::BadPlace { buffer: alloc });
    }
    Ok((elem, BufferRole::ReadWrite))
}

/// A `ClusterPeer` place (ROADMAP U12 slice 1): a `Shared` allocation, a launch that names cluster dimensions, and an
/// integer rank and index. It reads and writes like the allocation's own element.
fn check_peer_place(
    k: &KernelFn,
    alloc: u32,
    (block, index): (&ScalarExpr, &ScalarExpr),
    sc: &Scope,
) -> Result<(ElementKind, BufferRole), KernelError> {
    let Some(a) = k.allocs.get(alloc as usize) else {
        return Err(KernelError::BadPlace { buffer: alloc });
    };
    if a.space != MemorySpace::Shared {
        return Err(KernelError::ClusterPeerUnsupported {
            what: "a cluster-peer place on an allocation outside Shared memory",
        });
    }
    if !k.launch.is_some_and(|l| l.cluster.is_some()) {
        return Err(KernelError::ClusterPeerUnsupported {
            what: "a cluster-peer place in a launch that names no cluster dimensions",
        });
    }
    for e in [block, index] {
        let int = matches!(check_expr(k, e, sc)?, Ty::Scalar(t) if types::int_range(t).is_some());
        if !int {
            return Err(KernelError::BadPlace { buffer: alloc });
        }
    }
    Ok((a.elem, BufferRole::ReadWrite))
}

/// An `Alloc` place: the allocation exists, `Shared` has a launch, the index is an integer. A
/// `Constant` allocation reads like a read-only buffer; the others like a read-write one.
fn check_alloc_place(
    k: &KernelFn,
    alloc: u32,
    index: &ScalarExpr,
    sc: &Scope,
) -> Result<(ElementKind, BufferRole), KernelError> {
    let Some(a) = k.allocs.get(alloc as usize) else {
        return Err(KernelError::BadPlace { buffer: alloc });
    };
    if a.space == MemorySpace::Tensor {
        return Err(KernelError::Tcgen05Unsupported {
            what: "an ordinary access to tensor memory",
        });
    }
    if a.space.is_tile() {
        return Err(KernelError::Tile {
            alloc,
            why: "an ordinary access to a Tile (only the tile statements reach one)",
        });
    }
    if a.space == MemorySpace::Shared && k.launch.is_none() {
        return Err(KernelError::SharedWithoutLaunch { alloc });
    }
    let int = matches!(check_expr(k, index, sc)?, Ty::Scalar(e) if types::int_range(e).is_some());
    if !int {
        return Err(KernelError::BadPlace { buffer: alloc });
    }
    let role = if a.space == MemorySpace::Constant {
        BufferRole::Read
    } else {
        BufferRole::ReadWrite
    };
    Ok((a.elem, role))
}

/// Type an expression inside a kernel: reject intent-layer leaves, check every `Local` is in
/// scope, then defer to [`types::infer_ty_in`] with the declared local types.
fn check_expr(k: &KernelFn, e: &ScalarExpr, sc: &Scope) -> Result<Ty, KernelError> {
    walk(k, e, sc)?;
    types::infer_ty_in(e, k.compute, &sc.tys).map_err(KernelError::Type)
}

/// An `Exec` leaf needs a launch, an axis in `0..=2`, and (for the subgroup ids) a launch that
/// names a subgroup size.
fn check_exec(k: &KernelFn, id: crate::exec::ExecId) -> Result<(), KernelError> {
    let Some(l) = &k.launch else {
        return Err(KernelError::ExecWithoutLaunch);
    };
    if let Some(axis) = id.axis().filter(|a| *a > 2) {
        return Err(KernelError::ExecAxisOutOfRange { axis });
    }
    if id.needs_subgroup() && l.subgroup.is_none() {
        return Err(KernelError::SubgroupIdWithoutSubgroup);
    }
    Ok(())
}

/// The exponent operand `x` of `Ldexp`/`Jn`/`Yn` is syntactically an integer (U44): a `Cast` from an integer type, or an
/// integer-valued constant within the exact-integer bound of its float type; anything else is refused by name at check time (the
/// oracle's NaN for a non-integer exponent is only the second line).
fn check_integer_exponent(
    k: &KernelFn,
    (name, x): (&'static str, &ScalarExpr),
    sc: &Scope,
) -> Result<(), KernelError> {
    let bad = KernelError::NonIntegerExponent { op: name };
    match x {
        ScalarExpr::Cast(inner, _) => match types::infer_ty_in(inner, k.compute, &sc.tys) {
            Ok(Ty::Scalar(t)) if types::int_range(t).is_some() => Ok(()),
            _ => Err(bad),
        },
        ScalarExpr::Const(v) => {
            let Ok(Ty::Scalar(t)) = types::infer_ty_in(x, k.compute, &sc.tys) else {
                return Err(bad);
            };
            // the largest integer a float of this type holds exactly
            let bound = match t {
                ElementKind::F16 => 2048.0,
                ElementKind::Bf16 => 256.0,
                ElementKind::F32 | ElementKind::F32Strict => 16_777_216.0,
                _ => 9_007_199_254_740_992.0,
            };
            if v.is_finite() && *v == v.trunc() && v.abs() <= bound {
                Ok(())
            } else {
                Err(bad)
            }
        }
        _ => Err(bad),
    }
}

fn walk(k: &KernelFn, e: &ScalarExpr, sc: &Scope) -> Result<(), KernelError> {
    match e {
        ScalarExpr::Local(i) => return use_local(k, *i, sc),
        ScalarExpr::Exec(id) => return check_exec(k, *id),
        ScalarExpr::Const(_) if types::int_range(k.compute).is_some() => {
            return Err(KernelError::FloatConstInIntegerKernel);
        }
        ScalarExpr::Input(_)
        | ScalarExpr::Param(_)
        | ScalarExpr::Reduced(_)
        | ScalarExpr::Coord(_)
        | ScalarExpr::CoordInt(..) => {
            return Err(KernelError::IntentLeaf {
                node: types::node_name(e),
            });
        }
        _ => {}
    }
    if let ScalarExpr::Binary(op, a, b) = e {
        // the integer operand of `Ldexp` (second), `Jn` and `Yn` (first), carried as a float (ROADMAP U44)
        let named = match op {
            BinaryOp::Ldexp => Some(("Ldexp", &**b)),
            BinaryOp::Jn => Some(("Jn", &**a)),
            BinaryOp::Yn => Some(("Yn", &**a)),
            _ => None,
        };
        if let Some((name, x)) = named {
            check_integer_exponent(k, (name, x), sc)?;
        }
    }
    for x in types::operands(e) {
        walk(k, x, sc)?;
        // a sub-byte value is read, widened and narrowed, never computed on (ROADMAP U9b, ruled 2026-11-05)
        if !matches!(e, ScalarExpr::Cast(..))
            && matches!(types::infer_ty_in(x, k.compute, &sc.tys), Ok(Ty::Scalar(t)) if types::is_subbyte_int(t))
        {
            return Err(KernelError::TypeMismatch {
                what: "arithmetic on a sub-byte value (widen it with a Cast first)",
            });
        }
    }
    Ok(())
}

/// A named barrier: `Block` scope, an id of 0 to 15, and a count of whole warps that fits in the block.
fn check_named(
    scope: crate::exec::Scope,
    (id, count): (u32, u32),
    block: [u32; 3],
) -> Result<(), KernelError> {
    let refuse = |what| Err(KernelError::NamedBarrierUnsupported { what });
    if scope != crate::exec::Scope::Block {
        return refuse("a named barrier of a scope other than Block");
    }
    if id > 15 {
        return refuse("a barrier id above 15");
    }
    if count == 0 || count % 32 != 0 || count > block.iter().product::<u32>() {
        return refuse("a thread count that is not whole warps within the block");
    }
    Ok(())
}
