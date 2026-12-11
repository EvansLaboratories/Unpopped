// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checker for `Stmt::RegisterBudget`: the launch is whole warpgroups, there is one count per warpgroup, and each count
//! is a multiple of 8 from 24 to 256 (PTX `setmaxnreg`). Uniform control is `kernel_uniform`'s rule.

use crate::kernel::{KernelError, KernelFn};

fn refuse(what: &'static str) -> KernelError {
    KernelError::RegisterBudgetUnsupported { what }
}

pub(super) fn check(k: &KernelFn, regs_per_thread: &[u32]) -> Result<(), KernelError> {
    let Some(launch) = k.launch.as_ref() else {
        return Err(KernelError::ExecWithoutLaunch);
    };
    let [x, y, z] = launch.block;
    if !matches!(launch.subgroup, Some(s) if s.min == 32 && s.max == 32)
        || y != 1
        || z != 1
        || x % 128 != 0
    {
        return Err(refuse("a launch that is not made of whole warpgroups"));
    }
    if regs_per_thread.len() != (x / 128) as usize {
        return Err(refuse(
            "a count of budgets that is not the number of warpgroups",
        ));
    }
    if regs_per_thread
        .iter()
        .any(|&r| !(24..=256).contains(&r) || r % 8 != 0)
    {
        return Err(refuse(
            "a budget that is not a multiple of 8 from 24 to 256",
        ));
    }
    Ok(())
}
