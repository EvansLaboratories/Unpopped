// SPDX-License-Identifier: MIT OR Apache-2.0
//! Tiled MMA and tiled copy objects over thread-value layouts: pure vocabulary (CuTe `TiledMMA` / `ThrMMA` / `TiledCopy`, union
//! rows CuTe 26 and 30, CUTLASS 87), no IR and no kernel statement.
//!
//! A **thread-value layout** has exactly two modes, `(thread, value)`: it maps a thread and the number of a value that thread
//! holds to a colex index of an operand tile. [`TiledMma`] holds one for each of `A` (tile `M x K`, index `m + M k`), `B`
//! (`N x K`, index `n + N k`) and `C` (`M x N`, index `m + M n`); [`TiledCopy`] holds one for the source and one for the
//! destination of a copy. A thread mode of stride 0 projects that thread coordinate away, so several threads hold the same
//! elements.
//!
//! **Binding** composes an operand's own layout with a thread-value layout; a **partition** is the binding pinned at one thread:
//! the layout of that thread's values and its offset. The definitions are worked from `composition` here, not checked against
//! CuTe's headers. A permuted tiling is a property of the operand layout the caller passes in (compose the permutation into the
//! mode it permutes), not of these objects.

use super::{IntTuple, Layout, LayoutError};

/// The number of threads of a thread-value layout over a tile of `area` elements, or why it is none.
fn check_tv(tv: &Layout, area: i64) -> Result<i64, LayoutError> {
    if tv.rank() != 2 {
        return Err(LayoutError::ProfileMismatch);
    }
    if tv.cosize() > area {
        return Err(LayoutError::ExceedsExtent);
    }
    Ok(tv.modes()[0].size())
}

fn area(a: i64, b: i64) -> Result<i64, LayoutError> {
    for d in [a, b] {
        if d < 1 {
            return Err(LayoutError::NonPositiveShape(d));
        }
    }
    a.checked_mul(b).ok_or(LayoutError::Overflow)
}

/// `operand` read through `tv`: `bound(t, v) == operand(tv(t, v))`. `operand` must cover the whole tile of `len` elements.
fn bind(operand: &Layout, tv: &Layout, len: i64) -> Result<Layout, LayoutError> {
    if operand.size() != len {
        return Err(LayoutError::ProfileMismatch);
    }
    operand.composition_within(tv)
}

/// `bound` pinned at thread `thread`: the layout of its values and its offset.
fn pin_thread(bound: &Layout, thread: i64) -> Result<(Layout, i64), LayoutError> {
    let modes = bound.modes();
    if thread < 0 || thread >= modes[0].size() {
        return Err(LayoutError::OutOfRange);
    }
    Ok((modes[1].clone(), modes[0].call(thread)?))
}

/// An MMA atom, or a thread grid of one ([`TiledMma::repeat`]), as three thread-value layouts over an `M x N x K` tile.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct TiledMma {
    tile: [i64; 3],
    threads: i64,
    tv_a: Layout,
    tv_b: Layout,
    tv_c: Layout,
}

impl TiledMma {
    /// `tile` is `[M, N, K]`. [`LayoutError::ProfileMismatch`] unless each layout has the two modes `(thread, value)` and all
    /// three have the same number of threads; [`LayoutError::ExceedsExtent`] for a layout that reaches past its operand tile.
    pub fn new(
        tile: [i64; 3],
        tv_a: Layout,
        tv_b: Layout,
        tv_c: Layout,
    ) -> Result<Self, LayoutError> {
        let [m, n, k] = tile;
        let threads = check_tv(&tv_a, area(m, k)?)?;
        if check_tv(&tv_b, area(n, k)?)? != threads || check_tv(&tv_c, area(m, n)?)? != threads {
            return Err(LayoutError::ProfileMismatch);
        }
        Ok(Self {
            tile,
            threads,
            tv_a,
            tv_b,
            tv_c,
        })
    }

    /// `[M, N, K]`.
    pub fn tile(&self) -> [i64; 3] {
        self.tile
    }

    /// The number of threads.
    pub fn threads(&self) -> i64 {
        self.threads
    }

    /// The thread-value layout of `A`.
    pub fn tv_a(&self) -> &Layout {
        &self.tv_a
    }

    /// The thread-value layout of `B`.
    pub fn tv_b(&self) -> &Layout {
        &self.tv_b
    }

    /// The thread-value layout of `C`.
    pub fn tv_c(&self) -> &Layout {
        &self.tv_c
    }

    /// A `grid = [pm, pn, pk]` thread grid of this tiled MMA: the tile becomes `[M pm, N pn, K pk]`, this object's thread index
    /// is fastest and then `pm`, `pn`, `pk`. Each operand ignores the grid axis it does not have, so with `pk > 1` several
    /// threads hold the same element of `C`, and combining their partial sums is the kernel's job.
    pub fn repeat(&self, grid: [i64; 3]) -> Result<Self, LayoutError> {
        let [m, n, k] = self.tile;
        let [pm, pn, pk] = grid;
        let (big_m, big_n, big_k) = (area(m, pm)?, area(n, pn)?, area(k, pk)?);
        // One operand: its two atom extents, its big first extent, and the stride of each grid axis in the big tile.
        let grow = |tv: &Layout, rows: i64, cols: i64, big_rows: i64, steps: [i64; 3]| {
            let widen = Layout::new(IntTuple::ints([rows, cols]), IntTuple::ints([1, big_rows]))?;
            let modes = widen.composition_within(tv)?.modes();
            let grid = Layout::new(IntTuple::ints(grid), IntTuple::ints(steps))?;
            let thread = Layout::from_modes(&[modes[0].clone(), grid])?;
            Layout::from_modes(&[thread, modes[1].clone()])
        };
        let tv_a = grow(&self.tv_a, m, k, big_m, [m, 0, area(big_m, k)?])?;
        let tv_b = grow(&self.tv_b, n, k, big_n, [0, n, area(big_n, k)?])?;
        let tv_c = grow(&self.tv_c, m, n, big_m, [m, area(big_m, n)?, 0])?;
        Self::new([big_m, big_n, big_k], tv_a, tv_b, tv_c)
    }

    /// The `(thread, value)` layout of `A`'s elements in memory, for an `operand` layout of size `M K` (colex `m + M k`).
    pub fn bind_a(&self, operand: &Layout) -> Result<Layout, LayoutError> {
        bind(operand, &self.tv_a, area(self.tile[0], self.tile[2])?)
    }

    /// As [`TiledMma::bind_a`] for `B`, of size `N K`.
    pub fn bind_b(&self, operand: &Layout) -> Result<Layout, LayoutError> {
        bind(operand, &self.tv_b, area(self.tile[1], self.tile[2])?)
    }

    /// As [`TiledMma::bind_a`] for `C`, of size `M N`.
    pub fn bind_c(&self, operand: &Layout) -> Result<Layout, LayoutError> {
        bind(operand, &self.tv_c, area(self.tile[0], self.tile[1])?)
    }

    /// CuTe `partition_A`: the layout of thread `thread`'s values of `A` and its offset. [`LayoutError::OutOfRange`] for a
    /// thread past the grid.
    pub fn partition_a(&self, operand: &Layout, thread: i64) -> Result<(Layout, i64), LayoutError> {
        pin_thread(&self.bind_a(operand)?, thread)
    }

    /// CuTe `partition_B`, as [`TiledMma::partition_a`].
    pub fn partition_b(&self, operand: &Layout, thread: i64) -> Result<(Layout, i64), LayoutError> {
        pin_thread(&self.bind_b(operand)?, thread)
    }

    /// CuTe `partition_C`, as [`TiledMma::partition_a`].
    pub fn partition_c(&self, operand: &Layout, thread: i64) -> Result<(Layout, i64), LayoutError> {
        pin_thread(&self.bind_c(operand)?, thread)
    }
}

/// A copy of a tile of `len` elements by a thread grid: a thread-value layout for the source and one for the destination.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct TiledCopy {
    len: i64,
    tv_s: Layout,
    tv_d: Layout,
}

impl TiledCopy {
    /// [`LayoutError::ProfileMismatch`] unless each layout has the two modes `(thread, value)` and both move the same numbers of
    /// threads and of values; [`LayoutError::ExceedsExtent`] for a layout that reaches past the tile of `len` elements.
    pub fn new(len: i64, tv_s: Layout, tv_d: Layout) -> Result<Self, LayoutError> {
        area(len, 1)?;
        if check_tv(&tv_s, len)? != check_tv(&tv_d, len)? || tv_s.size() != tv_d.size() {
            return Err(LayoutError::ProfileMismatch);
        }
        Ok(Self { len, tv_s, tv_d })
    }

    /// The copy of [`TiledCopy::new`] that moves every element of the tile exactly once, on both sides (CuTe `PartitionCopy`
    /// over a tile its threads divide): a loop over each thread's partition then needs no bounds guard.
    /// [`LayoutError::NotDivisible`] when an element is left out or held twice; [`LayoutError::Overflow`] for a tile of
    /// more than 2^20 elements, which is not checked.
    pub fn exact(len: i64, tv_s: Layout, tv_d: Layout) -> Result<Self, LayoutError> {
        let copy = Self::new(len, tv_s, tv_d)?;
        if len > 1 << 20 {
            return Err(LayoutError::Overflow);
        }
        for tv in [&copy.tv_s, &copy.tv_d] {
            if tv.size() != len {
                return Err(LayoutError::NotDivisible);
            }
            let mut held = vec![false; usize::try_from(len).map_err(|_| LayoutError::Overflow)?];
            for i in 0..len {
                let element = usize::try_from(tv.call(i)?).ok();
                let free = element.and_then(|e| held.get_mut(e)).filter(|h| !**h);
                *free.ok_or(LayoutError::NotDivisible)? = true;
            }
        }
        Ok(copy)
    }

    /// The number of elements of the tile.
    pub fn len(&self) -> i64 {
        self.len
    }

    /// Never true: [`TiledCopy::new`] refuses an empty tile.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The number of threads.
    pub fn threads(&self) -> i64 {
        self.tv_s.modes()[0].size()
    }

    /// The `(thread, value)` layout of the source's elements in memory, for an `operand` layout of size [`TiledCopy::len`].
    pub fn bind_s(&self, operand: &Layout) -> Result<Layout, LayoutError> {
        bind(operand, &self.tv_s, self.len)
    }

    /// As [`TiledCopy::bind_s`] for the destination.
    pub fn bind_d(&self, operand: &Layout) -> Result<Layout, LayoutError> {
        bind(operand, &self.tv_d, self.len)
    }

    /// CuTe `partition_S`: the layout of thread `thread`'s source values and its offset.
    pub fn partition_s(&self, operand: &Layout, thread: i64) -> Result<(Layout, i64), LayoutError> {
        pin_thread(&self.bind_s(operand)?, thread)
    }

    /// CuTe `partition_D`, as [`TiledCopy::partition_s`].
    pub fn partition_d(&self, operand: &Layout, thread: i64) -> Result<(Layout, i64), LayoutError> {
        pin_thread(&self.bind_d(operand)?, thread)
    }
}
