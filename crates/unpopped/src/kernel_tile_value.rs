// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Tile values** (`docs/design-tile-values.md`): a tile declared in [`KernelFn::tiles`] is bound once by
//! [`Stmt::TileBind`], from an allocation or from another tile, and its elements are [`Place::Tile`].
//!
//! [`KernelFn::resolve_aggregates`] lowers them, as it lowers views: a bind is a `Let` of the tile's first element (an `I32`
//! index in its allocation) and a tile element is a [`Place::Alloc`] (or, recast, [`Place::AllocRaw`]) element. So the checker,
//! the interpreter and an emitter that calls `resolve_aggregates` see no tile value.
//!
//! **A tile is one value:** one bind, before every use, in the block of the uses or an enclosing one. A tile that nothing binds
//! owns its storage, a `Private` array of its own.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use unpopped_vocab::ElementKind::{self, I32};
use unpopped_vocab::layout_algebra::{Layout, LayoutError, SliceCrd, TiledCopy, TiledMma};

use crate::exec::{AllocDecl, Extent, MemorySpace};
use crate::ir::ScalarExpr;
use crate::kernel::{Block, KernelFn, LocalDecl, Place, Stmt};
use crate::kernel_tile::{TileDecl, TiledCopyDecl, TiledMmaDecl};
use crate::kernel_view::ViewDecl;
use crate::types::map_children;

/// The most elements a [`Stmt::TileMap`] writes: it is one scalar load per operand element and one store per element.
pub const MAX_MAP_ELEMENTS: i64 = 1024;

/// Whether `body` holds a [`Stmt::TileMap`] at any depth: a backend that does not take register fragment values refuses the
/// kernel before it lowers its tiles.
#[must_use]
pub fn has_tile_map(body: &Block) -> bool {
    body.0.iter().any(|st| match st {
        Stmt::TileMap { .. } => true,
        Stmt::If { then, els, .. } => has_tile_map(then) || has_tile_map(els),
        Stmt::For { body, .. } | Stmt::While { body, .. } => has_tile_map(body),
        _ => false,
    })
}

/// What a [`Stmt::TileBind`] binds its tile to. The tile's declared layout states the result's shape and strides: its leaf
/// modes must be those of the layout the source gives, grouped as the declaration likes. Only offsets are known at run time.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TileFrom {
    /// The elements of an allocation from element `origin` (an `I32`): element `i` of the tile is element
    /// `origin + layout(i)` of the allocation, with the tile's own layout.
    Alloc {
        /// Index into [`KernelFn::allocs`].
        alloc: u32,
        /// The allocation element the tile starts at.
        origin: ScalarExpr,
    },
    /// A slice of a tile: one entry per mode of its layout, `Some(c)` fixing that mode at coordinate `c` (an `I32`) and
    /// `None` keeping it.
    Slice {
        /// The tile sliced: an index into [`KernelFn::tiles`].
        tile: u32,
        /// One entry per mode.
        at: Vec<Option<ScalarExpr>>,
    },
    /// Tile number `coord` of the tiling of a tile by `tilers`, one per mode ([`Layout::local_tile`]). `coord` is an `I32`
    /// linear number, the first mode's fastest. The tiling is exact: a tiler that does not divide its mode is refused.
    LocalTile {
        /// The tile tiled.
        tile: u32,
        /// One tiler per mode.
        #[serde(with = "layouts_text")]
        tilers: Vec<Layout>,
        /// The number of the tile.
        coord: ScalarExpr,
    },
    /// The share of thread `thread` when `tilers` give the thread grid ([`Layout::local_partition`]). `thread` is an `I32`
    /// linear thread number, the first mode's fastest. The partition is exact: a grid that does not divide is refused.
    Partition {
        /// The tile partitioned.
        tile: u32,
        /// One thread extent per mode.
        #[serde(with = "layouts_text")]
        tilers: Vec<Layout>,
        /// The number of the thread.
        thread: ScalarExpr,
    },
    /// The source or destination values of thread `thread` under a tiled copy ([`KernelFn::tiled_copies`], CuTe
    /// `partition_S` / `partition_D`). The tile has the copy's number of elements. `thread` is an `I32`.
    CopyPartition {
        /// The tile partitioned.
        tile: u32,
        /// Index into [`KernelFn::tiled_copies`].
        copy: u32,
        /// Which side of the copy.
        side: CopySide,
        /// The number of the thread.
        thread: ScalarExpr,
    },
    /// The values of thread `thread` of one operand of a tiled MMA ([`KernelFn::tiled_mmas`], CuTe `partition_A` / `_B` /
    /// `_C`). The tile has that operand's number of elements. `thread` is an `I32`.
    MmaPartition {
        /// The operand's tile.
        tile: u32,
        /// Index into [`KernelFn::tiled_mmas`].
        mma: u32,
        /// Which operand.
        operand: MmaSide,
        /// The number of the thread.
        thread: ScalarExpr,
    },
    /// The same bytes under the element type of the bound tile ([`ViewDecl::recast`]).
    Recast {
        /// The tile recast.
        tile: u32,
    },
}

impl TileFrom {
    /// The tile this is cut from; `None` for an allocation.
    fn source_tile(&self) -> Option<u32> {
        match self {
            Self::Alloc { .. } => None,
            Self::Slice { tile, .. }
            | Self::LocalTile { tile, .. }
            | Self::Partition { tile, .. }
            | Self::CopyPartition { tile, .. }
            | Self::MmaPartition { tile, .. }
            | Self::Recast { tile } => Some(*tile),
        }
    }
}

/// A side of a tiled copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CopySide {
    /// Where the copy reads.
    Source,
    /// Where it writes.
    Destination,
}

/// An operand of a tiled MMA.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MmaSide {
    /// `M x K`.
    A,
    /// `N x K`.
    B,
    /// `M x N`.
    C,
}

/// Why a tile value is not well formed.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TileValueError {
    /// A tile index past [`KernelFn::tiles`].
    NoSuchTile {
        /// The index.
        tile: u32,
    },
    /// An allocation index past [`KernelFn::allocs`].
    NoSuchAlloc {
        /// The index.
        alloc: u32,
    },
    /// Two binds of one tile.
    BoundTwice {
        /// The tile.
        tile: u32,
    },
    /// A use (or a source) of a tile outside the reach of its bind.
    NotBound {
        /// The tile.
        tile: u32,
    },
    /// A tile nothing binds owns its storage, so it is `Private`.
    UnboundNotPrivate {
        /// The tile.
        tile: u32,
    },
    /// The tile's element type or space is not its source's.
    Mismatch {
        /// The tile bound.
        tile: u32,
    },
    /// The allocation has a layout of its own, so its elements are not numbered as a tile's are.
    AllocHasLayout {
        /// The allocation.
        alloc: u32,
    },
    /// The tile's declared layout is not the one its source gives.
    Layout {
        /// The tile bound.
        tile: u32,
        /// The layout the source gives.
        expected: String,
    },
    /// A slice states one entry per mode of the sliced layout.
    SliceRank {
        /// The tile bound.
        tile: u32,
    },
    /// An operand of a [`Stmt::TileMap`] does not have the extents of its destination.
    Shape {
        /// The operand.
        tile: u32,
    },
    /// The expression of a [`Stmt::TileMap`] names an operand it does not have.
    NoSuchOperand {
        /// The `ScalarExpr::Input` index.
        input: u8,
    },
    /// A [`Stmt::TileMap`] over more than [`MAX_MAP_ELEMENTS`] elements.
    TooManyElements {
        /// The destination.
        tile: u32,
    },
    /// A tiled object index past [`KernelFn::tiled_copies`] or [`KernelFn::tiled_mmas`].
    NoSuchObject {
        /// The index.
        index: u32,
    },
    /// A tiled object is not exact: its layouts are not thread-value layouts over its tile, or leave an element of it out
    /// (a tiled copy: or hold one twice).
    Object {
        /// The object's name.
        name: String,
        /// Why the layout algebra refuses it.
        why: LayoutError,
    },
    /// The layout algebra refuses the slice, tiling, partition or recast: a tiling that is not exact among them.
    Algebra {
        /// The tile bound.
        tile: u32,
        /// Its reason.
        why: LayoutError,
    },
}

/// The tiled MMA of `d`, exact.
fn tiled_mma(d: &TiledMmaDecl) -> Result<TiledMma, TileValueError> {
    let bad = |why| TileValueError::Object {
        name: d.name.clone(),
        why,
    };
    let mma = TiledMma::new(d.tile, d.a.clone(), d.b.clone(), d.c.clone()).map_err(bad)?;
    let [m, n, k] = d.tile;
    for (tv, len) in [(&d.a, m * k), (&d.b, n * k), (&d.c, m * n)] {
        covers(tv, len).map_err(bad)?;
    }
    Ok(mma)
}

/// Every element of a tile of `len` is held by some `(thread, value)` of `tv`.
fn covers(tv: &Layout, len: i64) -> Result<(), LayoutError> {
    let size = tv.size();
    if len > 1 << 20 || size > 1 << 20 {
        return Err(LayoutError::Overflow);
    }
    let mut held = BTreeSet::new();
    for i in 0..size {
        held.insert(tv.call(i)?);
    }
    if held.into_iter().eq(0..len) {
        Ok(())
    } else {
        Err(LayoutError::NotDivisible)
    }
}

fn tiled_copy(d: &TiledCopyDecl) -> Result<TiledCopy, TileValueError> {
    TiledCopy::exact(d.len, d.source.clone(), d.destination.clone()).map_err(|why| {
        TileValueError::Object {
            name: d.name.clone(),
            why,
        }
    })
}

/// Check every tiled object of `k`, used or not.
pub(crate) fn check_objects(k: &KernelFn) -> Result<(), TileValueError> {
    k.tiled_copies
        .iter()
        .try_for_each(|d| tiled_copy(d).map(drop))?;
    k.tiled_mmas.iter().try_for_each(|d| tiled_mma(d).map(drop))
}

/// The kernel with its tile values lowered: `body`, the locals added for the tiles' origins and the allocations added for the
/// tiles that own their storage. `Ok(false)` when there is no tile statement or element.
pub(crate) fn lower(
    k: &KernelFn,
    body: &mut Block,
    locals: &mut Vec<LocalDecl>,
    allocs: &mut Vec<AllocDecl>,
) -> Result<bool, TileValueError> {
    let mut bound = BTreeSet::new();
    let mut used = false;
    scan(body, &mut bound, &mut used)?;
    if bound.is_empty() && !used {
        return Ok(false);
    }
    let mut cx = Cx {
        tiles: &k.tiles,
        copies: &k.tiled_copies,
        mmas: &k.tiled_mmas,
        binds: bound,
        locals,
        allocs,
        owned: BTreeMap::new(),
    };
    cx.block(body, &mut BTreeMap::new())?;
    Ok(true)
}

/// The tiles that are bound anywhere in `b`, refusing a second bind, and whether a tile element is used.
fn scan(b: &Block, bound: &mut BTreeSet<u32>, used: &mut bool) -> Result<(), TileValueError> {
    for st in &b.0 {
        match st {
            Stmt::TileBind { tile, .. } => {
                if !bound.insert(*tile) {
                    return Err(TileValueError::BoundTwice { tile: *tile });
                }
            }
            Stmt::Load { place, .. } | Stmt::Store { place, .. } => {
                *used |= matches!(place, Place::Tile { .. });
            }
            Stmt::TileMap { .. } => *used = true,
            Stmt::If { then, els, .. } => {
                scan(then, bound, used)?;
                scan(els, bound, used)?;
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => scan(body, bound, used)?,
            _ => {}
        }
    }
    Ok(())
}

struct Cx<'a> {
    tiles: &'a [TileDecl],
    copies: &'a [TiledCopyDecl],
    mmas: &'a [TiledMmaDecl],
    binds: BTreeSet<u32>,
    locals: &'a mut Vec<LocalDecl>,
    allocs: &'a mut Vec<AllocDecl>,
    owned: BTreeMap<u32, ViewDecl>,
}

/// The tiles in scope, each as the view of its allocation.
type InScope = BTreeMap<u32, ViewDecl>;

impl Cx<'_> {
    fn block(&mut self, b: &mut Block, scope: &mut InScope) -> Result<(), TileValueError> {
        let mut out = Vec::with_capacity(b.0.len());
        for mut st in std::mem::take(&mut b.0) {
            match &mut st {
                Stmt::TileMap { dst, args, value } => {
                    self.map(*dst, args, value, scope, &mut out)?;
                    continue;
                }
                Stmt::TileBind { tile, from } => {
                    let (view, origin) = self.bind(*tile, from, scope)?;
                    let local = u32::try_from(self.locals.len()).unwrap_or(u32::MAX);
                    self.locals.push(LocalDecl::scalar(I32));
                    let mut view = view;
                    view.origin = ScalarExpr::Local(local);
                    scope.insert(*tile, view);
                    st = Stmt::Let {
                        local,
                        init: origin,
                    };
                }
                Stmt::Load { place, .. } | Stmt::Store { place, .. } => {
                    self.element(place, scope)?;
                }
                Stmt::If { then, els, .. } => {
                    self.block(then, &mut scope.clone())?;
                    self.block(els, &mut scope.clone())?;
                }
                Stmt::For { body, .. } | Stmt::While { body, .. } => {
                    self.block(body, &mut scope.clone())?;
                }
                _ => {}
            }
            out.push(st);
        }
        b.0 = out;
        Ok(())
    }

    /// Lower one [`Stmt::TileMap`]: every operand element is loaded before any element is stored.
    fn map(
        &mut self,
        dst: u32,
        args: &[u32],
        value: &ScalarExpr,
        scope: &InScope,
        out: &mut Vec<Stmt>,
    ) -> Result<(), TileValueError> {
        let to = self.source(dst, scope)?;
        let extents = to.layout.shape().leaves();
        let size = to.layout.size();
        if size > MAX_MAP_ELEMENTS {
            return Err(TileValueError::TooManyElements { tile: dst });
        }
        let from = self.operand_views(args, value, &extents, scope)?;
        let index = |i: i64| ScalarExpr::ConstInt(i128::from(i), I32);
        let place = |tile: u32, view: &ViewDecl, i: i64| {
            view.place(&index(i)).ok_or(TileValueError::Algebra {
                tile,
                why: LayoutError::Overflow,
            })
        };
        let mut read = Vec::new();
        for i in 0..size {
            let mut locals = BTreeMap::new();
            for (&input, (tile, view, elem)) in &from {
                let local = u32::try_from(self.locals.len()).unwrap_or(u32::MAX);
                self.locals.push(LocalDecl::scalar(*elem));
                out.push(Stmt::Load {
                    local,
                    place: place(*tile, view, i)?,
                });
                locals.insert(input, local);
            }
            read.push(locals);
        }
        for (i, locals) in (0..size).zip(&read) {
            out.push(Stmt::Store {
                place: place(dst, &to, i)?,
                value: operands(value, locals),
            });
        }
        Ok(())
    }

    /// The view and element type of every operand `value` names, each with the extents `extents`.
    fn operand_views(
        &mut self,
        args: &[u32],
        value: &ScalarExpr,
        extents: &[i64],
        scope: &InScope,
    ) -> Result<BTreeMap<u8, (u32, ViewDecl, ElementKind)>, TileValueError> {
        let mut used = BTreeSet::new();
        inputs(value, &mut used);
        let mut from = BTreeMap::new();
        for &input in &used {
            let tile = *args
                .get(usize::from(input))
                .ok_or(TileValueError::NoSuchOperand { input })?;
            let view = self.source(tile, scope)?;
            if view.layout.shape().leaves() != extents {
                return Err(TileValueError::Shape { tile });
            }
            let elem = self
                .elem_of(&view)
                .ok_or(TileValueError::Mismatch { tile })?;
            from.insert(input, (tile, view, elem));
        }
        Ok(from)
    }

    fn element(&mut self, place: &mut Place, scope: &InScope) -> Result<(), TileValueError> {
        let Place::Tile { tile, index } = place else {
            return Ok(());
        };
        let tile = *tile;
        let view = match scope.get(&tile) {
            Some(v) => v.clone(),
            None if self.binds.contains(&tile) => return Err(TileValueError::NotBound { tile }),
            None => self.own(tile)?,
        };
        *place = view.place(index).ok_or(TileValueError::Algebra {
            tile,
            why: LayoutError::Overflow,
        })?;
        Ok(())
    }

    fn decl(&self, tile: u32) -> Result<&TileDecl, TileValueError> {
        self.tiles
            .get(tile as usize)
            .ok_or(TileValueError::NoSuchTile { tile })
    }

    /// The storage of a tile nothing binds.
    fn own(&mut self, tile: u32) -> Result<ViewDecl, TileValueError> {
        if let Some(v) = self.owned.get(&tile) {
            return Ok(v.clone());
        }
        let d = self.decl(tile)?;
        if d.ty.space != MemorySpace::Private {
            return Err(TileValueError::UnboundNotPrivate { tile });
        }
        let size = u32::try_from(d.ty.layout.cosize()).map_err(|_| TileValueError::Algebra {
            tile,
            why: LayoutError::Overflow,
        })?;
        let alloc = u32::try_from(self.allocs.len()).unwrap_or(u32::MAX);
        let zero = ScalarExpr::ConstInt(0, I32);
        let view = ViewDecl::new(d.name.clone(), alloc, d.ty.layout.clone(), zero);
        self.allocs.push(AllocDecl::new(
            format!("tile_{}", d.name),
            MemorySpace::Private,
            d.ty.elem,
            Extent::Static(size),
        ));
        self.owned.insert(tile, view.clone());
        Ok(view)
    }

    fn source(&mut self, tile: u32, scope: &InScope) -> Result<ViewDecl, TileValueError> {
        match scope.get(&tile) {
            Some(v) => Ok(v.clone()),
            None if self.binds.contains(&tile) => Err(TileValueError::NotBound { tile }),
            None => self.own(tile),
        }
    }

    /// The element type a view reads its allocation as.
    fn elem_of(&self, v: &ViewDecl) -> Option<ElementKind> {
        v.elem
            .or_else(|| self.allocs.get(v.alloc as usize).map(|a| a.elem))
    }

    /// The view tile `tile` is bound to, and its first element.
    fn bind(
        &mut self,
        tile: u32,
        from: &TileFrom,
        scope: &InScope,
    ) -> Result<(ViewDecl, ScalarExpr), TileValueError> {
        let decl = self.decl(tile)?.clone();
        let src = from
            .source_tile()
            .map(|of| self.source(of, scope))
            .transpose()?;
        let cut = match (from, src) {
            (TileFrom::Alloc { alloc, origin }, _) => self.of_alloc(tile, &decl, *alloc, origin),
            (TileFrom::Slice { at, .. }, Some(src)) => slice(tile, src, at),
            (TileFrom::LocalTile { tilers, coord, .. }, Some(src)) => {
                local_tile(tile, src, tilers, coord)
            }
            (TileFrom::Partition { tilers, thread, .. }, Some(src)) => {
                partition(tile, src, tilers, thread)
            }
            (
                TileFrom::CopyPartition {
                    copy, side, thread, ..
                },
                Some(src),
            ) => self.copy_partition(tile, src, (*copy, *side), thread),
            (
                TileFrom::MmaPartition {
                    mma,
                    operand,
                    thread,
                    ..
                },
                Some(src),
            ) => self.mma_partition(tile, src, (*mma, *operand), thread),
            (TileFrom::Recast { .. }, Some(src)) => self.recast(tile, &decl, src),
            // every other form names a source tile
            (_, None) => Err(TileValueError::NoSuchTile { tile }),
        }?;
        self.fit(tile, &decl, cut)
    }

    /// The tile is what its source gives: element type, space and leaf modes. Its view, and its first element.
    fn fit(
        &self,
        tile: u32,
        decl: &TileDecl,
        cut: Cut,
    ) -> Result<(ViewDecl, ScalarExpr), TileValueError> {
        let Cut {
            mut view,
            layout,
            offset,
        } = cut;
        let space = self.allocs.get(view.alloc as usize).map(|a| a.space);
        if space != Some(decl.ty.space) || self.elem_of(&view) != Some(decl.ty.elem) {
            return Err(TileValueError::Mismatch { tile });
        }
        if layout.flat_modes() != decl.ty.layout.flat_modes() {
            return Err(TileValueError::Layout {
                tile,
                expected: layout.to_string(),
            });
        }
        // the declared form names the modes a later slice pins
        view.layout = decl.ty.layout.clone();
        let origin =
            plus(Some(view.origin.clone()), offset.unwrap_or_else(zero)).unwrap_or_else(zero);
        Ok((view, origin))
    }

    fn of_alloc(
        &self,
        tile: u32,
        decl: &TileDecl,
        alloc: u32,
        origin: &ScalarExpr,
    ) -> Result<Cut, TileValueError> {
        let a = self
            .allocs
            .get(alloc as usize)
            .ok_or(TileValueError::NoSuchAlloc { alloc })?;
        if a.layout.is_some() || a.dyn_layout.is_some() {
            return Err(TileValueError::AllocHasLayout { alloc });
        }
        if a.space != decl.ty.space {
            return Err(TileValueError::Mismatch { tile });
        }
        let layout = decl.ty.layout.clone();
        let view = ViewDecl::new(decl.name.clone(), alloc, layout.clone(), origin.clone());
        Ok(Cut {
            view,
            layout,
            offset: None,
        })
    }

    fn copy_partition(
        &self,
        tile: u32,
        src: ViewDecl,
        (index, side): (u32, CopySide),
        thread: &ScalarExpr,
    ) -> Result<Cut, TileValueError> {
        let d = self
            .copies
            .get(index as usize)
            .ok_or(TileValueError::NoSuchObject { index })?;
        let copy = tiled_copy(d)?;
        let bound = match side {
            CopySide::Source => copy.bind_s(&src.layout),
            CopySide::Destination => copy.bind_d(&src.layout),
        };
        thread_values(tile, src, bound, thread)
    }

    fn mma_partition(
        &self,
        tile: u32,
        src: ViewDecl,
        (index, operand): (u32, MmaSide),
        thread: &ScalarExpr,
    ) -> Result<Cut, TileValueError> {
        let d = self
            .mmas
            .get(index as usize)
            .ok_or(TileValueError::NoSuchObject { index })?;
        let mma = tiled_mma(d)?;
        let bound = match operand {
            MmaSide::A => mma.bind_a(&src.layout),
            MmaSide::B => mma.bind_b(&src.layout),
            MmaSide::C => mma.bind_c(&src.layout),
        };
        thread_values(tile, src, bound, thread)
    }

    fn recast(&self, tile: u32, decl: &TileDecl, src: ViewDecl) -> Result<Cut, TileValueError> {
        let a = self
            .allocs
            .get(src.alloc as usize)
            .ok_or(TileValueError::NoSuchAlloc { alloc: src.alloc })?;
        let view = src
            .recast(decl.name.clone(), a, decl.ty.elem)
            .map_err(|why| TileValueError::Algebra { tile, why })?;
        let layout = view.layout.clone();
        Ok(Cut {
            view,
            layout,
            offset: None,
        })
    }
}

/// What a bind takes from its source: the source's view, the layout the source gives, and the offset from its first element.
struct Cut {
    view: ViewDecl,
    layout: Layout,
    offset: Option<ScalarExpr>,
}

/// One thread's values of a `(thread, value)` layout bound to the source: the value mode, at the thread mode's offset.
fn thread_values(
    tile: u32,
    src: ViewDecl,
    bound: Result<Layout, LayoutError>,
    thread: &ScalarExpr,
) -> Result<Cut, TileValueError> {
    let modes = bound
        .map_err(|why| TileValueError::Algebra { tile, why })?
        .modes();
    let offset = at_coord(tile, &src, &modes[0], thread)?;
    Ok(Cut {
        view: src,
        layout: modes[1].clone(),
        offset: Some(offset),
    })
}

fn slice(tile: u32, src: ViewDecl, at: &[Option<ScalarExpr>]) -> Result<Cut, TileValueError> {
    let modes = src.layout.modes();
    if at.len() != modes.len() {
        return Err(TileValueError::SliceRank { tile });
    }
    let pattern = at
        .iter()
        .map(|c| {
            if c.is_some() {
                SliceCrd::At(0)
            } else {
                SliceCrd::All
            }
        })
        .collect();
    let (layout, _) = src
        .layout
        .slice(&SliceCrd::Tuple(pattern))
        .map_err(|why| TileValueError::Algebra { tile, why })?;
    let mut offset = None;
    for (mode, coord) in modes.iter().zip(at) {
        if let Some(coord) = coord {
            offset = plus(offset, at_coord(tile, &src, mode, coord)?);
        }
    }
    Ok(Cut {
        view: src,
        layout,
        offset,
    })
}

fn local_tile(
    tile: u32,
    src: ViewDecl,
    tilers: &[Layout],
    coord: &ScalarExpr,
) -> Result<Cut, TileValueError> {
    let algebra = |why| TileValueError::Algebra { tile, why };
    let halves = src.layout.zipped_divide_exact(tilers).map_err(algebra)?;
    let zeros = vec![0; tilers.len()];
    let (layout, _) = src.layout.local_tile(tilers, &zeros).map_err(algebra)?;
    let offset = at_coord(tile, &src, &halves.modes()[1], coord)?;
    Ok(Cut {
        view: src,
        layout,
        offset: Some(offset),
    })
}

fn partition(
    tile: u32,
    src: ViewDecl,
    tilers: &[Layout],
    thread: &ScalarExpr,
) -> Result<Cut, TileValueError> {
    let algebra = |why| TileValueError::Algebra { tile, why };
    let halves = src.layout.zipped_divide_exact(tilers).map_err(algebra)?;
    let zeros = vec![0; tilers.len()];
    let (layout, _) = src
        .layout
        .outer_partition(tilers, &zeros)
        .map_err(algebra)?;
    let offset = at_coord(tile, &src, &halves.modes()[0], thread)?;
    Ok(Cut {
        view: src,
        layout,
        offset: Some(offset),
    })
}

/// The operand numbers `e` names.
fn inputs(e: &ScalarExpr, out: &mut BTreeSet<u8>) {
    if let ScalarExpr::Input(i) = e {
        out.insert(*i);
    }
    let _ = map_children(e, &mut |c| {
        inputs(c, out);
        Ok::<_, ()>(c.clone())
    });
}

/// `e` with each operand replaced by the local that holds its element.
fn operands(e: &ScalarExpr, locals: &BTreeMap<u8, u32>) -> ScalarExpr {
    if let ScalarExpr::Input(i) = e {
        if let Some(&local) = locals.get(i) {
            return ScalarExpr::Local(local);
        }
    }
    map_children(e, &mut |c| Ok::<_, ()>(operands(c, locals))).unwrap_or_else(|()| e.clone())
}

fn zero() -> ScalarExpr {
    ScalarExpr::ConstInt(0, I32)
}

/// `a + b`, without the constant zeros.
fn plus(a: Option<ScalarExpr>, b: ScalarExpr) -> Option<ScalarExpr> {
    Some(match a {
        None | Some(ScalarExpr::ConstInt(0, _)) => b,
        Some(a) if matches!(b, ScalarExpr::ConstInt(0, _)) => a,
        Some(a) => ScalarExpr::Add(Box::new(a), Box::new(b)),
    })
}

/// The offset `mode(coord)` of one pinned mode of a source's layout.
fn at_coord(
    tile: u32,
    src: &ViewDecl,
    mode: &Layout,
    coord: &ScalarExpr,
) -> Result<ScalarExpr, TileValueError> {
    ViewDecl::new("mode", src.alloc, mode.clone(), zero())
        .element(coord)
        .ok_or(TileValueError::Algebra {
            tile,
            why: LayoutError::Overflow,
        })
}

/// The canonical text of each [`Layout`] of a list.
mod layouts_text {
    use serde::{Deserialize, Deserializer, Serializer, ser::SerializeSeq};
    use unpopped_vocab::layout_algebra::Layout;

    pub(super) fn serialize<S: Serializer>(v: &[Layout], s: S) -> Result<S::Ok, S::Error> {
        let mut seq = s.serialize_seq(Some(v.len()))?;
        for layout in v {
            seq.serialize_element(&layout.to_string())?;
        }
        seq.end()
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Layout>, D::Error> {
        Vec::<String>::deserialize(d)?
            .iter()
            .map(|t| {
                t.parse()
                    .map_err(|e| serde::de::Error::custom(format!("a tiler: {e:?}")))
            })
            .collect()
    }
}
