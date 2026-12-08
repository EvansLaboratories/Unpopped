// SPDX-License-Identifier: MIT OR Apache-2.0
//! The oracle's `Stmt::Sample`.

use super::kernel_eval::{KernelArg, KernelTrap, Machine};
use crate::ir::ScalarExpr;
use crate::kernel::{Place, SampleAddress, SampleFilter};
use unpopped_vocab::ElementKind;

/// The texels one dimension reads, as (index, weight).
fn taps(c: f32, extent: i64, filter: SampleFilter, address: SampleAddress) -> Vec<(i128, f32)> {
    let n = i128::from(extent);
    let at = |i: i128| match address {
        SampleAddress::Clamp => i.clamp(0, n - 1),
        SampleAddress::Wrap => i.rem_euclid(n),
    };
    match filter {
        SampleFilter::Nearest => vec![(at(c.floor() as i128), 1.0)],
        SampleFilter::Linear => {
            let u = c - 0.5;
            let low = u.floor();
            let t = u - low;
            let i = low as i128;
            vec![(at(i), 1.0 - t), (at(i.saturating_add(1)), t)]
        }
    }
}

impl Machine<'_> {
    pub(super) fn sample(
        &mut self,
        buffer: u32,
        coords: &[ScalarExpr],
        filter: SampleFilter,
        address: SampleAddress,
    ) -> Result<f32, KernelTrap> {
        let KernelArg::Buffer(tb) = self
            .args
            .get(self.root(buffer))
            .ok_or(KernelTrap::Unsupported("a Sample of an allocation"))?
        else {
            return Err(KernelTrap::ArgMismatch("a Sample of a non-buffer argument"));
        };
        let shape = tb.shape.clone();
        let mut axes = Vec::with_capacity(coords.len());
        for (c, &extent) in coords.iter().zip(&shape) {
            let c = self.eval_expr(c)?.f64() as f32;
            if !c.is_finite() {
                return Err(KernelTrap::Unsupported(
                    "a Sample coordinate that is not finite",
                ));
            }
            if extent < 1 {
                return Err(KernelTrap::OutOfBounds { buffer });
            }
            axes.push(taps(c, extent, filter, address));
        }
        self.filtered(buffer, &axes, &mut Vec::new())
    }

    /// Interpolate over `axes`, the last dimension first. `at` holds the indices of the outer dimensions.
    fn filtered(
        &mut self,
        buffer: u32,
        axes: &[Vec<(i128, f32)>],
        at: &mut Vec<ScalarExpr>,
    ) -> Result<f32, KernelTrap> {
        let Some(taps) = axes.get(at.len()) else {
            let place = Place::Logical {
                buffer,
                coords: at.clone(),
            };
            return Ok(self.load(&place)?.f64() as f32);
        };
        let mut sum = None;
        for &(i, weight) in taps {
            at.push(ScalarExpr::ConstInt(i, ElementKind::I64));
            let texel = self.filtered(buffer, axes, at);
            at.pop();
            let term = texel? * weight;
            sum = Some(sum.map_or(term, |s: f32| s + term));
        }
        Ok(sum.unwrap_or(0.0))
    }
}
