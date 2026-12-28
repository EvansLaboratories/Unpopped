// SPDX-License-Identifier: MIT OR Apache-2.0
//! [`View`] as a [`Layout`]: the bridge between the read-through enum and the
//! layout algebra of `unpopped_vocab::layout_algebra`.
//!
//! A `View` is a statement about *which producer address an iteration
//! coordinate reads*; given the iteration extents and the producer's physical
//! strides, that is a [`Layout`], and [`view_to_layout`] builds it (a
//! [`View::Layout`] carries its own extents and strides and ignores the
//! producer's). [`layout_to_view`] goes back with the producer-relative variant
//! (`Identity`/`Broadcast`/`Permute`) when one says exactly the same thing, else
//! with [`View::Layout`] for a flat layout, and `None` for a nested one: it never
//! returns a nearest `View`.
//!
//! **Axis order.** The oracle and emitters iterate LAST-AXIS-FASTEST; a
//! `Layout` indexes FIRST-MODE-FASTEST. So the layout's modes are the
//! iteration axes in *reverse* order, and `layout.call(i)` is the producer
//! element offset of the iteration coordinate whose row-major linear index is
//! `i`. Forgetting the reversal is the characteristic bug here; the oracle
//! differential in `tests/view_layout_oracle.rs` is what pins it.
//!
//! **Strides are the producer's physical strides** (`OperandDesc::strides`),
//! per producer axis, exactly as the oracle's `read_strided` reads them:
//! `offset = sum_d coord[d] * strides[perm[d]]`. A broadcast axis is a
//! producer stride of 0 (the key already encodes it); a negative (flipped)
//! stride is outside `Layout`'s domain and is declined.

use crate::ir::View;
use unpopped_vocab::AxisMask;
use unpopped_vocab::layout_algebra::{IntTuple, Layout, LayoutError};

/// Why a [`View`] could not be turned into a [`Layout`].
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ViewLayoutError {
    /// `iter_shape` and `producer_strides` differ in length, or are empty, or
    /// exceed the rank cap of 8.
    RankMismatch,
    /// A `Permute` that is not a permutation of `0..rank`.
    NotAPermutation,
    /// A `Layout` view whose extents differ from `iter_shape`.
    ExtentMismatch,
    /// A `Broadcast` view names an axis whose producer stride is not 0 (the key
    /// drives the address math, so a view-only broadcast would be a lie).
    BroadcastDisagrees {
        /// The offending iteration axis.
        axis: u8,
    },
    /// A `Reshape` whose producer rank differs from the iteration rank: the `View` carries no producer shape, so
    /// [`view_to_layout`] has no address math for it. [`reshape_to_layout`] takes the shape.
    RankChangingReshape,
    /// The layout algebra declined the strides or extents (negative stride,
    /// non-positive extent, overflow).
    Layout(LayoutError),
}

impl std::fmt::Display for ViewLayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RankMismatch => {
                write!(f, "iteration shape and producer strides disagree in rank")
            }
            Self::ExtentMismatch => {
                write!(f, "Layout view extents differ from the iteration shape")
            }
            Self::NotAPermutation => write!(f, "Permute is not a permutation of 0..rank"),
            Self::BroadcastDisagrees { axis } => {
                write!(
                    f,
                    "Broadcast names axis {axis}, whose producer stride is not 0"
                )
            }
            Self::RankChangingReshape => write!(
                f,
                "rank-changing Reshape of a producer that is not dense has no address math"
            ),
            Self::Layout(e) => write!(f, "layout algebra declined: {e}"),
        }
    }
}

impl std::error::Error for ViewLayoutError {}

impl From<LayoutError> for ViewLayoutError {
    fn from(e: LayoutError) -> Self {
        Self::Layout(e)
    }
}

/// The layout of a view that carries its own strides (`Layout`, `Nested`); `None` for one that reads the producer's.
fn self_strided_layout(view: &View, iter_shape: &[i64]) -> Result<Option<Layout>, ViewLayoutError> {
    let rank = iter_shape.len();
    // A `Layout` view carries its own strides and never consults the producer's.
    if let View::Layout { shape, stride } = view {
        if shape.len() != rank || stride.len() != rank {
            return Err(ViewLayoutError::RankMismatch);
        }
        if shape.as_slice() != iter_shape {
            return Err(ViewLayoutError::ExtentMismatch);
        }
        return Ok(Some(reversed_layout(shape, stride)?));
    }
    if let View::Nested { axes } = view {
        if axes.len() != rank || axes.iter().any(Vec::is_empty) {
            return Err(ViewLayoutError::RankMismatch);
        }
        if view.declared_extents().as_deref() != Some(iter_shape) {
            return Err(ViewLayoutError::ExtentMismatch);
        }
        return Ok(Some(nested_layout(axes)?));
    }
    Ok(None)
}

/// Row-major packed over `shape` (an axis of extent 1 may have any stride).
fn is_dense(shape: &[i64], strides: &[i64]) -> bool {
    let mut next = 1i64;
    shape.iter().zip(strides).rev().all(|(&n, &s)| {
        let ok = n <= 1 || s == next;
        next = next.saturating_mul(n);
        ok
    })
}

/// The layout of the producer reads `view` performs over `iter_shape`, given the
/// producer's physical `producer_strides` (see the module docs for axis order).
pub fn view_to_layout(
    view: &View,
    iter_shape: &[i64],
    producer_strides: &[i64],
) -> Result<Layout, ViewLayoutError> {
    let rank = iter_shape.len();
    if rank == 0 || rank > 8 {
        return Err(ViewLayoutError::RankMismatch);
    }
    if let Some(layout) = self_strided_layout(view, iter_shape)? {
        return Ok(layout);
    }
    if producer_strides.len() != rank {
        return Err(ViewLayoutError::RankMismatch);
    }
    let strides: Vec<i64> = match view {
        View::Identity => producer_strides.to_vec(),
        View::Reshape { producer_rank } if usize::from(*producer_rank) == rank => {
            producer_strides.to_vec()
        }
        // Another rank: the producer's own linear order is the iteration's only when it is dense.
        View::Reshape { .. } if is_dense(iter_shape, producer_strides) => producer_strides.to_vec(),
        View::Reshape { .. } => return Err(ViewLayoutError::RankChangingReshape),
        View::Permute { perm } => {
            if !is_permutation(perm, rank) {
                return Err(ViewLayoutError::NotAPermutation);
            }
            perm.iter()
                .map(|&p| producer_strides[usize::from(p)])
                .collect()
        }
        View::Layout { .. } | View::Nested { .. } => unreachable!("handled above"),
        View::Broadcast { bcast } => {
            for (d, &s) in producer_strides.iter().enumerate() {
                if bcast.is_set(d as u8) && s != 0 {
                    return Err(ViewLayoutError::BroadcastDisagrees { axis: d as u8 });
                }
            }
            producer_strides.to_vec()
        }
    };
    Ok(reversed_layout(iter_shape, &strides)?)
}

/// The layout of a reshape, of any rank change, over a producer that need not be contiguous: the producer of
/// `producer_shape` and physical `producer_strides`, read over `iter_shape` in the same row-major element order. So
/// `layout.call(i)` is the producer offset of the producer's `i`-th element, and `i` is also the row-major index of the
/// iteration coordinate (module docs, axis order). The result has one top-level mode per iteration axis, and an axis that
/// spans several producer axes is a nested tuple (with one iteration axis, the whole layout is that tuple). No [`View`]
/// holds a nested mode, and [`layout_to_view`] reads each mode of a flat tuple as an iteration axis, so pass it a result
/// only when `flat_modes().len()` equals the number of iteration axes.
///
/// [`ViewLayoutError::Layout`] with [`LayoutError::ProfileMismatch`] when the two shapes differ in element count, and
/// with [`LayoutError::NotDivisible`] when the new axes do not align with the producer's (no layout says that reshape, or
/// composition's sufficient condition does not prove it).
pub fn reshape_to_layout(
    producer_shape: &[i64],
    producer_strides: &[i64],
    iter_shape: &[i64],
) -> Result<Layout, ViewLayoutError> {
    let ranks = 1..=8;
    if !ranks.contains(&producer_shape.len())
        || !ranks.contains(&iter_shape.len())
        || producer_strides.len() != producer_shape.len()
    {
        return Err(ViewLayoutError::RankMismatch);
    }
    let producer = reversed_layout(producer_shape, producer_strides)?;
    let target = if let [n] = iter_shape {
        IntTuple::from(*n)
    } else {
        IntTuple::ints(iter_shape.iter().rev().copied())
    };
    Ok(producer.retile(&target)?)
}

/// One top-level mode per axis, last axis first; an axis of several modes is a tuple, and a rank-1 layout is its one axis.
fn nested_layout(axes: &[Vec<(i64, i64)>]) -> Result<Layout, LayoutError> {
    let tree = |pick: fn(&(i64, i64)) -> i64| {
        let mut tops: Vec<IntTuple> = axes
            .iter()
            .rev()
            .map(|modes| match modes.as_slice() {
                [one] => IntTuple::Int(pick(one)),
                many => IntTuple::ints(many.iter().map(pick)),
            })
            .collect();
        if tops.len() == 1 {
            tops.remove(0)
        } else {
            IntTuple::tuple(tops)
        }
    };
    Layout::new(tree(|m| m.0), tree(|m| m.1))
}

/// The [`View`] that reads as `layout` does over `iter_shape`, whose axes may be hierarchical: the layout's modes,
/// fastest first, are dealt to the iteration axes from the last one, each axis taking modes until their extents make its
/// own. [`View::Layout`] when every axis took one mode, else [`View::Nested`]. `None` when the modes do not split at the
/// axis boundaries, or `iter_shape` is empty, longer than 8 or holds an extent below 1.
#[must_use]
pub fn layout_to_nested_view(layout: &Layout, iter_shape: &[i64]) -> Option<View> {
    if iter_shape.is_empty() || iter_shape.len() > 8 || iter_shape.iter().any(|&n| n < 1) {
        return None;
    }
    let mut modes = layout.flat_modes().into_iter().peekable();
    let mut axes = Vec::with_capacity(iter_shape.len());
    for &extent in iter_shape.iter().rev() {
        let (mut taken, mut have) = (Vec::new(), 1i64);
        while have < extent {
            let mode = modes.next()?;
            have = have.checked_mul(mode.0)?;
            taken.push(mode);
        }
        if have != extent {
            return None;
        }
        if taken.is_empty() {
            taken.push(modes.next_if(|m| m.0 == 1).unwrap_or((1, 0)));
        }
        axes.push(taken);
    }
    if modes.any(|m| m.0 != 1) {
        return None;
    }
    axes.reverse();
    Some(if axes.iter().all(|m| m.len() == 1) {
        let (shape, stride) = axes.iter().map(|m| m[0]).unzip();
        View::Layout { shape, stride }
    } else {
        View::Nested { axes }
    })
}

/// Modes in reverse axis order; a rank-1 layout is a bare mode.
fn reversed_layout(shape: &[i64], strides: &[i64]) -> Result<Layout, LayoutError> {
    let s = IntTuple::ints(shape.iter().rev().copied());
    let d = IntTuple::ints(strides.iter().rev().copied());
    if shape.len() == 1 {
        return Layout::leaf(shape[0], strides[0]);
    }
    Layout::new(s, d)
}

fn is_permutation(perm: &[u8], rank: usize) -> bool {
    let mut seen = vec![false; rank];
    perm.len() == rank
        && perm.iter().all(|&p| {
            let p = usize::from(p);
            p < rank && !std::mem::replace(&mut seen[p], true)
        })
}

/// The `View` that reads exactly as `layout` does, or `None` for a nested layout.
///
/// `layout` must be flat (depth at most 1: one mode per iteration axis, in the
/// reverse axis order [`view_to_layout`] produces). Returns:
/// - [`View::Identity`] when every stride equals the producer's;
/// - [`View::Broadcast`] when the strides equal the producer's and some axis of
///   extent above 1 has stride 0 (the key encodes the broadcast already);
/// - [`View::Permute`] when a *unique* assignment of producer axes reproduces
///   every stride, none being a broadcast (Permute and Broadcast stay
///   orthogonal in v1);
/// - otherwise (a foreign stride, a permute-and-broadcast mix, an ambiguous
///   permutation, a rank different from the producer's) [`View::Layout`] with the
///   layout's own extents and strides, which says exactly the same thing.
///
/// [`View::Reshape`] is never returned: a same-rank reshape reads exactly like
/// `Identity`, which is returned instead.
#[must_use]
pub fn layout_to_view(layout: &Layout, producer_strides: &[i64]) -> Option<View> {
    if layout.depth() > 1 {
        return None;
    }
    let modes = layout.flat_modes();
    if modes.is_empty() || modes.len() > 8 {
        return None;
    }
    producer_relative_view(&modes, producer_strides).or_else(|| {
        // Exactly what the layout says, in iteration-axis order.
        let (shape, stride) = modes.iter().rev().copied().unzip();
        Some(View::Layout { shape, stride })
    })
}

/// `Identity` / `Broadcast` / `Permute` when one reads like `modes` (reverse axis
/// order) over `producer_strides`; `None` otherwise.
fn producer_relative_view(modes: &[(i64, i64)], producer_strides: &[i64]) -> Option<View> {
    if producer_strides.is_empty() {
        return None;
    }
    let rank = producer_strides.len();
    if modes.len() != rank || rank > 8 {
        return None;
    }
    // Iteration axis d is mode rank-1-d.
    let axis = |d: usize| modes[rank - 1 - d];
    if (0..rank).all(|d| axis(d).1 == producer_strides[d]) {
        let mut mask = AxisMask::EMPTY;
        for d in 0..rank {
            if axis(d).1 == 0 && axis(d).0 > 1 {
                mask.set(d as u8);
            }
        }
        return Some(if mask.is_empty() {
            View::Identity
        } else {
            View::Broadcast { bcast: mask }
        });
    }
    if (0..rank).any(|d| axis(d).1 == 0 && axis(d).0 > 1) {
        return None;
    }
    let mut found: Vec<Vec<u8>> = Vec::new();
    assign(
        &(0..rank).map(|d| axis(d).1).collect::<Vec<_>>(),
        producer_strides,
        &mut Vec::new(),
        &mut found,
    );
    (found.len() == 1).then(|| View::Permute {
        perm: found.remove(0),
    })
}

/// All bijections `perm` with `wanted[d] == producer[perm[d]]` (stops at two).
fn assign(wanted: &[i64], producer: &[i64], cur: &mut Vec<u8>, out: &mut Vec<Vec<u8>>) {
    if out.len() > 1 {
        return;
    }
    let d = cur.len();
    if d == wanted.len() {
        out.push(cur.clone());
        return;
    }
    for j in 0..producer.len() {
        if producer[j] == wanted[d] && !cur.contains(&(j as u8)) {
            cur.push(j as u8);
            assign(wanted, producer, cur, out);
            cur.pop();
        }
    }
}
