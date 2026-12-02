// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Running a `Stmt::LaunchGrid`** (ROADMAP U49). The launching thread records the grid with its arguments' values and
//! goes on; the grids run once the parent grid has finished, which the programming model allows (CUDA Programming Guide
//! v13.5, 4.21.4.2.1.1: a child need not start before the launching thread reaches an implicit synchronization point).
//! The grids of the `Null` and fire-and-forget streams run first, in launch order, each with everything it launched,
//! then the tail grids in order (5.7.4.8). This is **one legal schedule**: a parent that reads or writes, after a
//! launch, memory the child writes is a race on a device that this interpreter does not report.

use super::kernel_eval::{KernelArg, KernelTrap, Machine};
use crate::ir::ScalarExpr;
use crate::kernel::{CallArg, LaunchStream, Module, ParamKind};
use crate::types;
use unpopped_vocab::ElementKind;

/// The most grids one run may launch: the default pending-launch count of the CUDA device runtime.
pub(super) const MAX_LAUNCHES: usize = 2048;

/// One argument of a recorded launch.
pub(super) enum LaunchArg {
    /// A scalar, read at the launch.
    Value(KernelArg),
    /// The launching kernel's argument at this index, a buffer.
    Buffer(usize),
}

/// A grid a thread has launched and the oracle has not yet run.
pub(super) struct Launched {
    pub(super) callee: u32,
    pub(super) grid: [u32; 3],
    pub(super) block: [u32; 3],
    pub(super) stream: LaunchStream,
    pub(super) args: Vec<LaunchArg>,
}

impl Machine<'_> {
    pub(super) fn launch_grid(
        &mut self,
        module: Option<&Module>,
        (callee, grid, block, stream, args): (
            u32,
            &[ScalarExpr; 3],
            [u32; 3],
            LaunchStream,
            &[CallArg],
        ),
    ) -> Result<(), KernelTrap> {
        let Some(m) = module else {
            return Err(KernelTrap::Unsupported(
                "a LaunchGrid outside run_launch_module",
            ));
        };
        let mut extent = [0u32; 3];
        for (out, e) in extent.iter_mut().zip(grid) {
            let v = self.eval_int(e, ElementKind::U32)?;
            *out = u32::try_from(v)
                .ok()
                .filter(|v| *v > 0)
                .ok_or(KernelTrap::Unsupported("a child grid extent of zero"))?;
        }
        let mut values = Vec::with_capacity(args.len());
        for (a, p) in args.iter().zip(&m.fns[callee as usize].params) {
            values.push(match (a, &p.kind) {
                (CallArg::Buffer(b), _) => LaunchArg::Buffer(
                    // the entry has no buffer map: its parameter index is its argument index
                    self.bufmap.get(*b as usize).copied().unwrap_or(*b as usize),
                ),
                (CallArg::Scalar(e), ParamKind::Scalar { ty, .. }) => {
                    LaunchArg::Value(if types::int_range(*ty).is_some() {
                        KernelArg::Int(self.eval_int(e, *ty)?)
                    } else {
                        let v = self.eval_expr(e)?.f64();
                        KernelArg::Float(super::round_to_compute(v, *ty))
                    })
                }
                _ => return Err(KernelTrap::ArgMismatch("a launch argument")),
            });
        }
        self.launched.push(Launched {
            callee,
            grid: extent,
            block,
            stream,
            args: values,
        });
        Ok(())
    }
}
