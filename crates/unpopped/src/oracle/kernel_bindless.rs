// SPDX-License-Identifier: MIT OR Apache-2.0
//! The oracle's choice of buffer for `Stmt::BindlessLoad` and `Stmt::BindlessStore`.

use super::kernel_eval::{KernelTrap, Machine};
use crate::ir::ScalarExpr;
use crate::kernel::Place;

impl Machine<'_> {
    /// The element `coords` of the buffer `handle` selects from `table`.
    pub(super) fn bindless_place(
        &mut self,
        table: &[u32],
        handle: &ScalarExpr,
        coords: &[ScalarExpr],
    ) -> Result<Place, KernelTrap> {
        let handle = self.eval_expr(handle)?.f64() as u32;
        let Some(&buffer) = table.get(handle as usize) else {
            return Err(KernelTrap::BindlessHandle {
                handle,
                entries: table.len() as u32,
            });
        };
        Ok(Place::Logical {
            buffer,
            coords: coords.to_vec(),
        })
    }
}
