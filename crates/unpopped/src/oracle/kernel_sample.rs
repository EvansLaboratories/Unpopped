// SPDX-License-Identifier: MIT OR Apache-2.0
//! The oracle's `Stmt::Sample`.

use super::kernel_eval::{KernelArg, KernelTrap, Machine};
use crate::ir::ScalarExpr;
use crate::kernel::{ImageQueryKind, Place, SampleAddress, SampleFilter};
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
    /// A `Stmt::ImageQuery`: the extent of one dimension of the buffer argument, or its one level.
    pub(super) fn image_query(
        &self,
        buffer: u32,
        query: ImageQueryKind,
    ) -> Result<u32, KernelTrap> {
        let KernelArg::Buffer(tb) = self
            .args
            .get(self.root(buffer))
            .ok_or(KernelTrap::Unsupported("an ImageQuery of an allocation"))?
        else {
            return Err(KernelTrap::ArgMismatch(
                "an ImageQuery of a non-buffer argument",
            ));
        };
        match query {
            ImageQueryKind::Levels => Ok(1),
            ImageQueryKind::Size(axis) => tb
                .shape
                .get(usize::from(axis))
                .and_then(|&n| u32::try_from(n).ok())
                .ok_or(KernelTrap::OutOfBounds { buffer }),
        }
    }

    pub(super) fn sample(
        &mut self,
        buffer: u32,
        layer: Option<&ScalarExpr>,
        coords: &[ScalarExpr],
        (filter, address): (SampleFilter, SampleAddress),
    ) -> Result<f32, KernelTrap> {
        let KernelArg::Buffer(tb) = self
            .args
            .get(self.root(buffer))
            .ok_or(KernelTrap::Unsupported("a Sample of an allocation"))?
        else {
            return Err(KernelTrap::ArgMismatch("a Sample of a non-buffer argument"));
        };
        let mut shape = tb.shape.clone();
        let mut at = Vec::new();
        if let Some(layer) = layer {
            // the layer is the first dimension, never filtered, and clamped whatever the address mode says
            let extent = shape.remove(0);
            if extent < 1 {
                return Err(KernelTrap::OutOfBounds { buffer });
            }
            let l = self.eval_expr(layer)?.f64();
            let l = (l as i128).clamp(0, i128::from(extent) - 1);
            at.push(ScalarExpr::ConstInt(l, ElementKind::I64));
        }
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
        let skip = at.len();
        self.filtered(buffer, &axes, &mut at, skip)
    }

    /// Interpolate over `axes`, the last dimension first. `at` holds the indices of the outer dimensions, the first `skip` of them a layer that no axis filters.
    fn filtered(
        &mut self,
        buffer: u32,
        axes: &[Vec<(i128, f32)>],
        at: &mut Vec<ScalarExpr>,
        skip: usize,
    ) -> Result<f32, KernelTrap> {
        let Some(taps) = axes.get(at.len() - skip) else {
            let place = Place::Logical {
                buffer,
                coords: at.clone(),
            };
            return Ok(self.load(&place)?.f64() as f32);
        };
        let mut sum = None;
        for &(i, weight) in taps {
            at.push(ScalarExpr::ConstInt(i, ElementKind::I64));
            let texel = self.filtered(buffer, axes, at, skip);
            at.pop();
            let term = texel? * weight;
            sum = Some(sum.map_or(term, |s: f32| s + term));
        }
        Ok(sum.unwrap_or(0.0))
    }
}
