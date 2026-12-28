// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Two launches, the second depending on the first** (programmatic dependent launch, ROADMAP U17):
//! [`run_dependent_launch`] checks that the dependent grid orders itself after the prerequisite grid.
//!
//! The prerequisite grid runs to its end, then the dependent grid runs, so the values are those of the dependency
//! being honoured. The check is on ordering: for the race detector, every global access of the prerequisite grid is
//! unordered against a dependent thread until that thread has executed [`Stmt::GridDepWait`], or has passed a barrier
//! or acquired a release from a thread that had. A conflicting access before that is [`KernelTrap::DataRace`], because
//! a device may run the two grids at the same time. [`Stmt::GridDepLaunchDependents`] orders nothing.
//!
//! **Not checked:** the host side (whether the launch asked for the dependency at all), more than two grids, grids on
//! several devices, and the deadlock of a dependent grid that holds the resources its prerequisite needs.
//!
//! [`Stmt::GridDepWait`]: crate::kernel::Stmt::GridDepWait
//! [`Stmt::GridDepLaunchDependents`]: crate::kernel::Stmt::GridDepLaunchDependents

use super::kernel_eval::{KernelArg, KernelTrap, STEP_LIMIT};
use super::kernel_launch::{Leniency, launch_logged};
use super::kernel_mem::{Log, prior_log};
use crate::kernel::{KernelFn, ParamKind, check_kernel};

/// One launch of a [`run_dependent_launch`]: the kernel and one argument per parameter.
#[derive(Debug)]
pub struct GridLaunch<'a> {
    /// A kernel with a one-device launch shape.
    pub kernel: &'a KernelFn,
    /// Its arguments, in parameter order.
    pub args: &'a mut [KernelArg],
}

/// Run `primary`, then `dependent` as a grid that may have been launched before `primary` finished.
///
/// `shared` lists the buffers both grids use, as `(primary parameter, dependent parameter)`. The dependent grid gets the
/// primary's buffer for the run, so whatever it passes at that position is ignored, and the result is left in the
/// primary's arguments.
///
/// # Errors
///
/// A [`KernelTrap`] from either grid; [`KernelTrap::ArgMismatch`] when a `shared` pair does not name two buffer
/// parameters of one element type, names a parameter twice, or a kernel launches on several devices.
pub fn run_dependent_launch(
    primary: GridLaunch<'_>,
    dependent: GridLaunch<'_>,
    shared: &[(usize, usize)],
) -> Result<(), KernelTrap> {
    let resolved = (
        primary.kernel.resolve_aggregates(),
        dependent.kernel.resolve_aggregates(),
    );
    let primary = GridLaunch {
        kernel: &resolved.0,
        ..primary
    };
    let dependent = GridLaunch {
        kernel: &resolved.1,
        ..dependent
    };
    check_one_device(primary.kernel)?;
    check_one_device(dependent.kernel)?;
    check_shared(primary.kernel, dependent.kernel, shared)?;
    let options = (None, STEP_LIMIT, Leniency::default());
    let mut log = Log::new();
    launch_logged(
        primary.kernel,
        None,
        primary.args,
        options,
        (&mut None, &mut log),
    )?;
    if dependent.args.len() != dependent.kernel.params.len() {
        return Err(KernelTrap::ArgMismatch("one argument per parameter"));
    }
    let mut log = prior_log(&log, |b| {
        let pair = shared.iter().find(|(p, _)| *p == b as usize)?;
        u32::try_from(pair.1).ok()
    });
    swap_shared(shared, primary.args, dependent.args);
    let ran = launch_logged(
        dependent.kernel,
        None,
        dependent.args,
        options,
        (&mut None, &mut log),
    );
    swap_shared(shared, primary.args, dependent.args);
    ran
}

/// A kernel of a dependent launch: well formed, and on one device.
fn check_one_device(k: &KernelFn) -> Result<(), KernelTrap> {
    check_kernel(k).map_err(KernelTrap::Malformed)?;
    if k.launch.is_some_and(|l| l.devices != 1) {
        return Err(KernelTrap::ArgMismatch(
            "a dependent launch is on one device",
        ));
    }
    Ok(())
}

/// Exchange each shared pair's two arguments; a second call puts them back.
fn swap_shared(shared: &[(usize, usize)], primary: &mut [KernelArg], dependent: &mut [KernelArg]) {
    for &(p, d) in shared {
        std::mem::swap(&mut primary[p], &mut dependent[d]);
    }
}

fn check_shared(
    primary: &KernelFn,
    dependent: &KernelFn,
    shared: &[(usize, usize)],
) -> Result<(), KernelTrap> {
    let elem = |k: &KernelFn, i: usize| match k.params.get(i).map(|p| &p.kind) {
        Some(ParamKind::Buffer { elem, .. }) => Some(*elem),
        _ => None,
    };
    for (n, &(p, d)) in shared.iter().enumerate() {
        let (a, b) = (elem(primary, p), elem(dependent, d));
        if a.is_none() || a != b {
            return Err(KernelTrap::ArgMismatch(
                "a shared pair names two buffer parameters of one element type",
            ));
        }
        if shared[..n].iter().any(|&(q, e)| q == p || e == d) {
            return Err(KernelTrap::ArgMismatch("a parameter is shared once"));
        }
    }
    Ok(())
}
