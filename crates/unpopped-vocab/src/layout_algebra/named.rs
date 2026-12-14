// SPDX-License-Identifier: MIT OR Apache-2.0
//! Named interleaved layouts (union row CUDA 56) and `reshape` (Triton 2). An index into each layout is colex over its
//! leaf modes, so `crd2idx` takes the coordinates in the order given here.
//!
//! Nibble order is not a layout: two 4-bit elements in a byte hold the even index low, always
//! (`TypedBuffer::from_sub_byte` in `unpopped`). Data packed high nibble first is read at `index ^ 1`.

use super::{IntTuple, Layout, LayoutError};

/// `value` cut into blocks of `block`: the number of blocks, or `NotDivisible`.
fn blocks(value: i64, block: i64) -> Result<i64, LayoutError> {
    if block < 1 || value < 1 {
        return Err(LayoutError::NonPositiveShape(block.min(value)));
    }
    if value % block != 0 {
        return Err(LayoutError::NotDivisible);
    }
    Ok(value / block)
}

/// The product of `extents`, or `Overflow`.
fn product(extents: &[i64]) -> Result<i64, LayoutError> {
    extents
        .iter()
        .try_fold(1_i64, |p, &e| p.checked_mul(e))
        .ok_or(LayoutError::Overflow)
}

/// A mode split in two: `inner` neighbours `inner_stride` apart, then `outer` blocks `outer_stride` apart.
fn split(
    inner: i64,
    outer: i64,
    inner_stride: i64,
    outer_stride: i64,
) -> Result<Layout, LayoutError> {
    Layout::new(
        IntTuple::ints([inner, outer]),
        IntTuple::ints([inner_stride, outer_stride]),
    )
}

impl Layout {
    /// A `rows` by `cols` matrix stored as groups of `block` columns, each group row-major. Coordinates
    /// `(row, (col % block, col / block))`.
    pub fn column_major_interleaved(rows: i64, cols: i64, block: i64) -> Result<Self, LayoutError> {
        let groups = blocks(cols, block)?;
        let across = split(block, groups, 1, product(&[rows, block])?)?;
        Self::from_modes(&[Self::leaf(rows, block)?, across])
    }

    /// A `rows` by `cols` matrix stored as groups of `block` rows, each group column-major. Coordinates
    /// `((row % block, row / block), col)`.
    pub fn row_major_interleaved(rows: i64, cols: i64, block: i64) -> Result<Self, LayoutError> {
        let groups = blocks(rows, block)?;
        let down = split(block, groups, 1, product(&[cols, block])?)?;
        Self::from_modes(&[down, Self::leaf(cols, block)?])
    }

    /// An `n, c, h, w` tensor with the channels blocked innermost (`NCxHWx`, x = `block`). Coordinates
    /// `(n, (c % block, c / block), h, w)`.
    pub fn channel_blocked(
        n: i64,
        c: i64,
        h: i64,
        w: i64,
        block: i64,
    ) -> Result<Self, LayoutError> {
        let groups = blocks(c, block)?;
        let channels = split(block, groups, 1, product(&[h, w, block])?)?;
        Self::from_modes(&[
            Self::leaf(n, product(&[c, h, w])?)?,
            channels,
            Self::leaf(h, product(&[w, block])?)?,
            Self::leaf(w, block)?,
        ])
    }

    /// The same elements in the same index order under another `shape`. `ProfileMismatch` when the sizes differ, and the
    /// composition's own refusal when the strides cannot express it.
    pub fn reshape(&self, shape: IntTuple) -> Result<Self, LayoutError> {
        if shape.product()? != self.size() {
            return Err(LayoutError::ProfileMismatch);
        }
        self.coalesce().composition(&Self::col_major(shape)?)
    }
}
