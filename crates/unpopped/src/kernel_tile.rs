// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A tile value's type** ("a tile or tensor value in the IR"; `docs/design-tile-and-schedule-plan.md` step T1):
//! [`TileTy`] is an element type, a memory space and a [`Layout`], and [`TileDecl`] names one in [`KernelFn::tiles`].
//!
//! This is the declaration only. No statement reads, writes or binds a tile yet, so the oracle and every emitter pass a declared
//! tile by, and a kernel without one keeps its text and its revision hash. A tile is not an allocation: it owns no storage of its
//! own here, and a view ([`crate::kernel_view`]) is the way a sub-tile of an allocation is read and written.

use serde::{Deserialize, Serialize};
use unpopped_vocab::ElementKind;
use unpopped_vocab::layout_algebra::Layout;

use crate::exec::MemorySpace;
use crate::kernel::KernelFn;

/// The type of a tile: its element, where it lives, and how its coordinates map to offsets.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TileTy {
    /// The element type.
    #[serde(with = "crate::text::ek")]
    pub elem: ElementKind,
    /// Where the tile lives: `Global`, `Shared`, `Private` or `Constant`.
    pub space: MemorySpace,
    /// The tile's index to offset map.
    #[serde(with = "crate::kernel_view::layout_text")]
    pub layout: Layout,
}

impl TileTy {
    /// A tile of `elem` in `space` through `layout`.
    #[must_use]
    pub fn new(elem: ElementKind, space: MemorySpace, layout: Layout) -> Self {
        Self {
            elem,
            space,
            layout,
        }
    }
}

/// A named tile value of a kernel.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TileDecl {
    /// Name, for diagnostics; unique among the kernel's tiles.
    pub name: String,
    /// The tile's type.
    pub ty: TileTy,
}

impl TileDecl {
    /// A tile named `name` of type `ty`.
    #[must_use]
    pub fn new(name: impl Into<String>, ty: TileTy) -> Self {
        Self {
            name: name.into(),
            ty,
        }
    }
}

/// Why a [`TileDecl`] is not well formed.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TileError {
    /// The tile's name is empty.
    EmptyName {
        /// The tile's index in [`KernelFn::tiles`].
        tile: u32,
    },
    /// Two tiles share a name.
    DuplicateName {
        /// The index of the second tile with the name.
        tile: u32,
    },
    /// The layout reaches an offset past what an `I32` index names.
    LayoutTooLarge {
        /// The tile's index.
        tile: u32,
    },
    /// A tile lives in `Global`, `Shared`, `Private` or `Constant` only.
    Space {
        /// The tile's index.
        tile: u32,
        /// The space it names.
        space: MemorySpace,
    },
}

/// Check every tile declaration of `k`: a non-empty unique name, a layout whose offsets fit an `I32` (a `Layout` of no element cannot be built), and
/// a space a tile may live in.
///
/// # Errors
///
/// The first violation, in declaration order.
pub fn check_tiles(k: &KernelFn) -> Result<(), TileError> {
    for (i, t) in k.tiles.iter().enumerate() {
        let tile = u32::try_from(i).unwrap_or(u32::MAX);
        if t.name.is_empty() {
            return Err(TileError::EmptyName { tile });
        }
        if k.tiles[..i].iter().any(|o| o.name == t.name) {
            return Err(TileError::DuplicateName { tile });
        }
        if i32::try_from(t.ty.layout.cosize()).is_err() {
            return Err(TileError::LayoutTooLarge { tile });
        }
        if !matches!(
            t.ty.space,
            MemorySpace::Global
                | MemorySpace::Shared
                | MemorySpace::Private
                | MemorySpace::Constant
        ) {
            return Err(TileError::Space {
                tile,
                space: t.ty.space,
            });
        }
    }
    Ok(())
}

/// A tiled copy object (CuTe `TiledCopy`): which thread moves which values of a tile of `len` elements, as a
/// `(thread, value)` layout for the source and one for the destination. Exact: each side holds every element once
/// ([`unpopped_vocab::layout_algebra::TiledCopy::exact`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TiledCopyDecl {
    /// Name, for diagnostics.
    pub name: String,
    /// The number of elements of the tile.
    pub len: i64,
    /// The source's `(thread, value)` layout.
    #[serde(with = "crate::kernel_view::layout_text")]
    pub source: Layout,
    /// The destination's `(thread, value)` layout.
    #[serde(with = "crate::kernel_view::layout_text")]
    pub destination: Layout,
}

impl TiledCopyDecl {
    /// A tiled copy named `name` over `len` elements.
    #[must_use]
    pub fn new(name: impl Into<String>, len: i64, source: Layout, destination: Layout) -> Self {
        Self {
            name: name.into(),
            len,
            source,
            destination,
        }
    }
}

/// A tiled MMA object (CuTe `TiledMMA`): the `(thread, value)` layouts of `A` (`M x K`), `B` (`N x K`) and `C`
/// (`M x N`) of an `[M, N, K]` tile. Exact: every element of each operand is held by some thread. It states who holds what,
/// and names no multiply.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TiledMmaDecl {
    /// Name, for diagnostics.
    pub name: String,
    /// `[M, N, K]`.
    pub tile: [i64; 3],
    /// `A`'s `(thread, value)` layout.
    #[serde(with = "crate::kernel_view::layout_text")]
    pub a: Layout,
    /// `B`'s `(thread, value)` layout.
    #[serde(with = "crate::kernel_view::layout_text")]
    pub b: Layout,
    /// `C`'s `(thread, value)` layout.
    #[serde(with = "crate::kernel_view::layout_text")]
    pub c: Layout,
}

impl TiledMmaDecl {
    /// A tiled MMA named `name` over an `[M, N, K]` tile.
    #[must_use]
    pub fn new(name: impl Into<String>, tile: [i64; 3], a: Layout, b: Layout, c: Layout) -> Self {
        Self {
            name: name.into(),
            tile,
            a,
            b,
            c,
        }
    }
}
