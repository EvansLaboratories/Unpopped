// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checker for `Stmt::ExternCall` (ROADMAP U11, `docs/options-u11-extern-and-inline-asm.md`): the declaration
//! exists in the module, the arguments are the declared scalar types in order, the result locals are declared by the
//! statement with the declared result types, and a `sync` effect names a scope the launch has.

use super::{ExternSig, Scope, check_expr, check_place, declare, scope_ok, tcgen05};
use crate::exec::MemorySpace;
use crate::ir::ScalarExpr;
use crate::kernel::{BufferRole, KernelError, KernelFn, Place};
use crate::types::{self, Ty};
use unpopped_vocab::ElementKind;

fn refuse(what: &'static str) -> KernelError {
    KernelError::ExternUnsupported { what }
}

/// Check a `Stmt::ExternCall` and declare its result locals.
pub(super) fn check_extern_call(
    k: &KernelFn,
    (decl, args, results, places): (u32, &[ScalarExpr], &[u32], &[Place]),
    sc: &mut Scope,
    declared_here: &mut Vec<usize>,
) -> Result<(), KernelError> {
    if sc.callees.is_empty() {
        return Err(refuse(
            "an ExternCall outside a module: check it with check_module",
        ));
    }
    let Some(sig) = sc.externs.get(decl as usize).cloned() else {
        return Err(KernelError::BadExtern { decl });
    };
    check_signature(k, (args, results), &sig, sc)?;
    check_places(k, places, &sig, sc)?;
    if sig.sync.is_some_and(|scope| !scope_ok(k, scope)) {
        return Err(KernelError::SyncUnsupported {
            what: "an extern's sync scope the launch does not have",
        });
    }
    for (local, ty) in results.iter().zip(&sig.results) {
        declare(k, *local, Ty::Scalar(*ty), sc, declared_here)?;
    }
    Ok(())
}

/// The memory space a place operand is in, when it is one place of a fixed space.
fn place_space(k: &KernelFn, p: &Place) -> Option<MemorySpace> {
    match p {
        Place::Logical { .. } | Place::Peer { .. } | Place::Raw { .. } => Some(MemorySpace::Global),
        Place::Alloc { alloc, .. }
        | Place::AllocRaw { alloc, .. }
        | Place::ClusterPeer { alloc, .. } => k.allocs.get(*alloc as usize).map(|a| a.space),
        _ => None,
    }
}

/// The allocation and cell index of a place in tensor memory, which only a memory operand may name.
fn tensor_alloc_place<'a>(k: &KernelFn, p: &'a Place) -> Option<(u32, &'a ScalarExpr)> {
    match p {
        Place::Alloc { alloc, index }
            if k.allocs
                .get(*alloc as usize)
                .is_some_and(|a| a.space == MemorySpace::Tensor) =>
        {
            Some((*alloc, index))
        }
        _ => None,
    }
}

/// A tensor-memory operand (ROADMAP U11, Triton 65): a launched kernel, a `Tensor` allocation of the shape the `tcgen05`
/// statements take, and an integer cell index. Cell `(lane, column)` is index `lane * columns + column`.
fn check_tensor_operand(
    k: &KernelFn,
    alloc: u32,
    index: &ScalarExpr,
    sc: &Scope,
) -> Result<(ElementKind, BufferRole), KernelError> {
    if k.launch.is_none() {
        return Err(KernelError::ExecWithoutLaunch);
    }
    let elem = tcgen05::check_tmem(k, alloc)?;
    let int = matches!(check_expr(k, index, sc)?, Ty::Scalar(e) if types::int_range(e).is_some());
    if !int {
        return Err(KernelError::BadPlace { buffer: alloc });
    }
    Ok((elem, BufferRole::ReadWrite))
}

/// One place per declared memory operand, of its element type, with the role its access needs, in a space the
/// declaration lists.
fn check_places(
    k: &KernelFn,
    places: &[Place],
    sig: &ExternSig,
    sc: &Scope,
) -> Result<(), KernelError> {
    if places.len() != sig.mem.len() {
        return Err(refuse(
            "an ExternCall with a different number of places than the declaration has memory operands",
        ));
    }
    for (p, want) in places.iter().zip(&sig.mem) {
        let (elem, role) = match tensor_alloc_place(k, p) {
            Some((alloc, index)) => check_tensor_operand(k, alloc, index, sc)?,
            None => check_place(k, p, sc)?,
        };
        if elem != want.elem {
            return Err(KernelError::TypeMismatch {
                what: "an ExternCall memory operand and its declared element type",
            });
        }
        if (want.access.reads() && !role.reads()) || (want.access.writes() && !role.writes()) {
            return Err(refuse(
                "a memory operand without the role the declaration uses it with",
            ));
        }
        let Some(space) = place_space(k, p) else {
            return Err(refuse(
                "a memory operand that is not one place of a fixed space",
            ));
        };
        let listed = |spaces: &[MemorySpace]| spaces.contains(&space);
        if (want.access.reads() && !listed(&sig.reads))
            || (want.access.writes() && !listed(&sig.writes))
        {
            return Err(refuse(
                "a memory operand in a space the declaration does not list",
            ));
        }
    }
    Ok(())
}

fn check_signature(
    k: &KernelFn,
    (args, results): (&[ScalarExpr], &[u32]),
    sig: &ExternSig,
    sc: &Scope,
) -> Result<(), KernelError> {
    if args.len() != sig.params.len() {
        return Err(refuse(
            "an ExternCall with a different number of arguments than the declaration has parameters",
        ));
    }
    for (a, want) in args.iter().zip(&sig.params) {
        if check_expr(k, a, sc)? != Ty::Scalar(*want) {
            return Err(KernelError::TypeMismatch {
                what: "an ExternCall argument and its declared parameter",
            });
        }
    }
    if results.len() != sig.results.len() {
        return Err(refuse(
            "an ExternCall with a different number of result locals than the declaration has results",
        ));
    }
    Ok(())
}
