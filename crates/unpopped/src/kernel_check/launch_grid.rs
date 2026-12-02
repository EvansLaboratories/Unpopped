// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checker for `Stmt::LaunchGrid` (ROADMAP U49, `docs/design-device-launch-and-recursion.md`).

use super::{Scope, check_callee_args, check_expr};
use crate::ir::ScalarExpr;
use crate::kernel::{CallArg, KernelError, KernelFn, ParamKind};
use crate::types::{self, Ty};
use unpopped_vocab::ElementKind;

/// The most threads a launched block may have (the CUDA block limit).
const MAX_BLOCK_THREADS: u64 = 1024;

fn refuse<T>(what: &'static str) -> Result<T, KernelError> {
    Err(KernelError::CallUnsupported { what })
}

/// A `LaunchGrid` against the signature of its callee. The callee's own body is checked by `check_module` under the
/// launched block shape.
pub(super) fn check_launch_grid(
    k: &KernelFn,
    (callee, grid, block, args): (u32, &[ScalarExpr; 3], [u32; 3], &[CallArg]),
    sc: &Scope,
) -> Result<(), KernelError> {
    let Some(launch) = k.launch else {
        return Err(KernelError::ExecWithoutLaunch);
    };
    if launch.devices > 1 {
        return refuse("a LaunchGrid in a launch of several devices");
    }
    let threads = block.iter().map(|b| u64::from(*b)).product::<u64>();
    if threads == 0 || threads > MAX_BLOCK_THREADS {
        return refuse("a LaunchGrid block of no threads or of more than 1024");
    }
    for extent in grid {
        if check_expr(k, extent, sc)? != Ty::Scalar(ElementKind::U32) {
            return refuse("a LaunchGrid grid extent that is not a U32 value");
        }
    }
    let sig = check_callee_args(k, (callee, args), sc)?;
    if sig.result.is_some() || !sig.extra.is_empty() {
        return refuse("a launched kernel with a result (the launching thread never reads one)");
    }
    check_launch_args(args, &sig.params)
}

/// Each argument is a plain scalar or a global buffer passed once.
fn check_launch_args(args: &[CallArg], params: &[ParamKind]) -> Result<(), KernelError> {
    let mut buffers = Vec::new();
    for (arg, param) in args.iter().zip(params) {
        match arg {
            CallArg::Scalar(_) => {
                let ParamKind::Scalar { ty, .. } = param else {
                    return refuse("a LaunchGrid scalar for a parameter that is not a scalar");
                };
                let plain = types::int_range(*ty).is_some()
                    || matches!(
                        ty,
                        ElementKind::F32
                            | ElementKind::F32Strict
                            | ElementKind::F64
                            | ElementKind::F16
                            | ElementKind::Bf16
                    );
                if !plain {
                    return refuse("a LaunchGrid scalar that is not an integer or a float");
                }
            }
            CallArg::Buffer(b) => {
                if buffers.contains(b) {
                    return refuse("a LaunchGrid that passes one buffer twice");
                }
                buffers.push(*b);
            }
            _ => {
                return refuse(
                    "a LaunchGrid argument that is not a scalar or a global buffer (a child grid cannot reach Shared or Private storage)",
                );
            }
        }
    }
    Ok(())
}
