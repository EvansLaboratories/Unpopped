// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checker for warp roles (`ExecId::WarpRole`, `docs/design-warp-role.md`): a role is an `if` whose whole condition is the
//! leaf and which has no `else`; its range lies inside the block's subgroups; two roles of a kernel do not overlap; a role does
//! not nest in another; and its body holds no block-wide barrier.

use crate::exec::ExecId;
use crate::ir::ScalarExpr;
use crate::kernel::{BarrierKind, Block, KernelError, KernelFn, Stmt};

fn refuse(what: &'static str) -> KernelError {
    KernelError::WarpRoleUnsupported { what }
}

/// The role a condition names, when it is exactly the leaf.
fn role_of(cond: &ScalarExpr) -> Option<(u8, u8)> {
    match cond {
        ScalarExpr::Exec(ExecId::WarpRole { first, warps }) => Some((*first, *warps)),
        _ => None,
    }
}

/// Whether `e` holds the leaf anywhere.
fn mentions(e: &ScalarExpr) -> bool {
    match e {
        ScalarExpr::Exec(ExecId::WarpRole { .. }) => true,
        ScalarExpr::Binary(_, a, b) | ScalarExpr::Add(a, b) | ScalarExpr::Sub(a, b) => {
            mentions(a) || mentions(b)
        }
        ScalarExpr::Mul(a, b) | ScalarExpr::Div(a, b) => mentions(a) || mentions(b),
        ScalarExpr::Select(c, a, b) => mentions(c) || mentions(a) || mentions(b),
        ScalarExpr::Unary(_, a) | ScalarExpr::Cast(a, _) => mentions(a),
        _ => false,
    }
}

/// The subgroups of the block, when the launch fixes them.
fn block_warps(k: &KernelFn) -> Result<u32, KernelError> {
    let Some(l) = &k.launch else {
        return Err(KernelError::ExecWithoutLaunch);
    };
    let Some(s) = l.subgroup.filter(|s| s.min == s.max && s.min > 0) else {
        return Err(refuse(
            "a warp role in a launch with no single subgroup size",
        ));
    };
    let threads: u32 = l.block.iter().product();
    Ok(threads.div_ceil(s.min))
}

/// Check every warp role of `k`.
pub(super) fn check(k: &KernelFn) -> Result<(), KernelError> {
    let mut seen: Vec<(u8, u8)> = Vec::new();
    walk(k, &k.body, false, &mut seen)
}

/// Admit a role `(first, warps)` into the set already `seen`; `(nested, has_else)` describe where the `if` sits.
fn enter_role(
    k: &KernelFn,
    (first, warps): (u8, u8),
    (nested, has_else): (bool, bool),
    seen: &mut Vec<(u8, u8)>,
) -> Result<(), KernelError> {
    if nested {
        return Err(refuse("a warp role inside a warp role"));
    }
    if has_else {
        return Err(refuse("a warp role with an else"));
    }
    let n = block_warps(k)?;
    if warps == 0 || u32::from(first) + u32::from(warps) > n {
        return Err(refuse("a warp role outside the block's subgroups"));
    }
    let end = u32::from(first) + u32::from(warps);
    if seen
        .iter()
        .any(|&(f, w)| u32::from(first) < u32::from(f) + u32::from(w) && u32::from(f) < end)
    {
        return Err(refuse("two warp roles that overlap"));
    }
    seen.push((first, warps));
    Ok(())
}

fn walk(
    k: &KernelFn,
    b: &Block,
    in_role: bool,
    seen: &mut Vec<(u8, u8)>,
) -> Result<(), KernelError> {
    for st in &b.0 {
        match st {
            Stmt::If { cond, then, els } => {
                if let Some((first, warps)) = role_of(cond) {
                    enter_role(k, (first, warps), (in_role, !els.0.is_empty()), seen)?;
                    walk(k, then, true, seen)?;
                } else {
                    if mentions(cond) {
                        return Err(refuse(
                            "a warp role that is not the whole condition of an if",
                        ));
                    }
                    walk(k, then, in_role, seen)?;
                    walk(k, els, in_role, seen)?;
                }
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => walk(k, body, in_role, seen)?,
            Stmt::Barrier { kind, .. }
                if in_role
                    && !matches!(
                        kind,
                        BarrierKind::Named { .. } | BarrierKind::NamedArrive { .. }
                    ) =>
            {
                return Err(refuse("a block-wide barrier inside a warp role"));
            }
            _ => {}
        }
    }
    Ok(())
}
