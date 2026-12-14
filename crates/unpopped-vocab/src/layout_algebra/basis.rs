// SPDX-License-Identifier: MIT OR Apache-2.0
//! Layouts with **basis-element strides** (union rows CuTe 13 and 44): an index maps to a coordinate, not to one offset.
//!
//! A stride here is a scaled basis element (`E<axis>` times an integer), so the map is one integer [`Layout`] per
//! coordinate axis over a common shape: the axis's layout has the scale on the modes that step along it and 0 elsewhere.
//! Slicing and composition are those of [`Layout`], axis by axis.

use super::{IntTuple, Layout, LayoutError, SliceCrd};

/// A layout from an index to a coordinate.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct BasisLayout {
    axes: Vec<Layout>,
}

impl BasisLayout {
    /// The layout whose value at an index is that index's coordinate in `shape`, one axis per top-level mode (CuTe's
    /// `make_identity_layout`). Within a nested mode the coordinate is the mode's own linear index.
    pub fn identity(shape: &IntTuple) -> Result<Self, LayoutError> {
        let modes = match shape {
            IntTuple::Int(_) => std::slice::from_ref(shape),
            IntTuple::Tuple(items) => items.as_slice(),
        };
        let axes = (0..modes.len())
            .map(|axis| identity_axis(shape, modes, axis))
            .collect::<Result<_, _>>()?;
        Ok(Self { axes })
    }

    /// The number of coordinate axes.
    #[must_use]
    pub fn axes(&self) -> usize {
        self.axes.len()
    }

    /// The shape the index runs over.
    #[must_use]
    pub fn shape(&self) -> &IntTuple {
        self.axes[0].shape()
    }

    /// The coordinate of index `idx`.
    pub fn call(&self, idx: i64) -> Result<Vec<i64>, LayoutError> {
        self.axes.iter().map(|a| a.call(idx)).collect()
    }

    /// Multiply the basis stride of each axis: a coordinate counted in elements `scales[axis]` apart.
    pub fn scaled(&self, scales: &[i64]) -> Result<Self, LayoutError> {
        if scales.len() != self.axes.len() {
            return Err(LayoutError::ProfileMismatch);
        }
        let axes = self
            .axes
            .iter()
            .zip(scales)
            .map(|(a, &k)| Layout::new(a.shape().clone(), times(a.stride(), k)?))
            .collect::<Result<_, _>>()?;
        Ok(Self { axes })
    }

    /// [`Layout::slice`] of every axis: the sliced layout and the coordinate its index 0 is at.
    pub fn slice(&self, pattern: &SliceCrd) -> Result<(Self, Vec<i64>), LayoutError> {
        let mut axes = Vec::with_capacity(self.axes.len());
        let mut origin = Vec::with_capacity(self.axes.len());
        for axis in &self.axes {
            let (layout, offset) = axis.slice(pattern)?;
            axes.push(layout);
            origin.push(offset);
        }
        Ok((Self { axes }, origin))
    }

    /// The coordinate of `rhs(i)`: [`Layout::composition_within`] of every axis.
    pub fn composition(&self, rhs: &Layout) -> Result<Self, LayoutError> {
        let axes = self
            .axes
            .iter()
            .map(|a| a.composition_within(rhs))
            .collect::<Result<_, _>>()?;
        Ok(Self { axes })
    }
}

/// The identity layout's axis `axis`: the column-major strides inside that top-level mode of `shape`, 0 in the others.
fn identity_axis(shape: &IntTuple, modes: &[IntTuple], axis: usize) -> Result<Layout, LayoutError> {
    let mut strides = Vec::with_capacity(modes.len());
    for (i, mode) in modes.iter().enumerate() {
        strides.push(stride_of(mode, i64::from(i == axis))?.0);
    }
    let stride = match (shape, strides.len()) {
        (IntTuple::Int(_), 1) => strides.remove(0),
        _ => IntTuple::tuple(strides),
    };
    Layout::new(shape.clone(), stride)
}

/// The strides of `mode` counting from `next`, leaf by leaf, and the stride after its last leaf; all 0 when `next` is 0.
fn stride_of(mode: &IntTuple, next: i64) -> Result<(IntTuple, i64), LayoutError> {
    match mode {
        IntTuple::Int(extent) => {
            let after = next.checked_mul(*extent).ok_or(LayoutError::Overflow)?;
            Ok((IntTuple::Int(next), after))
        }
        IntTuple::Tuple(items) => {
            let mut at = next;
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let (stride, after) = stride_of(item, at)?;
                out.push(stride);
                at = after;
            }
            Ok((IntTuple::tuple(out), at))
        }
    }
}

/// Every leaf of `strides` times `k`.
fn times(strides: &IntTuple, k: i64) -> Result<IntTuple, LayoutError> {
    Ok(match strides {
        IntTuple::Int(s) => IntTuple::Int(s.checked_mul(k).ok_or(LayoutError::Overflow)?),
        IntTuple::Tuple(items) => IntTuple::tuple(
            items
                .iter()
                .map(|s| times(s, k))
                .collect::<Result<Vec<_>, _>>()?,
        ),
    })
}
