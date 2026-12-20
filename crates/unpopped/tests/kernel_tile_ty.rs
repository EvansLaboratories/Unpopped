// SPDX-License-Identifier: MIT OR Apache-2.0
//! A tile value's type (step T1 of the tile value plan): `TileTy` and `TileDecl` in `KernelFn::tiles`, and the rules `check_kernel`
//! applies to them. Each refusal sits beside an accepted control.

use unpopped::exec::MemorySpace;
use unpopped::kernel::{Block, KernelError, KernelFn, check_kernel};
use unpopped::kernel_tile::{TileDecl, TileError, TileTy};
use unpopped_vocab::ElementKind::{F16, F32};
use unpopped_vocab::layout_algebra::{IntTuple, Layout};

fn kernel(tiles: Vec<TileDecl>) -> KernelFn {
    let mut k = KernelFn::new("k", F32, Vec::new(), Vec::new(), Block(Vec::new()));
    k.tiles = tiles;
    k
}

fn row_major(rows: i64, cols: i64) -> Layout {
    Layout::new(IntTuple::ints([rows, cols]), IntTuple::ints([cols, 1])).expect("a layout")
}

fn tile(name: &str, space: MemorySpace, layout: Layout) -> TileDecl {
    TileDecl::new(name, TileTy::new(F16, space, layout))
}

fn refused(tiles: Vec<TileDecl>) -> TileError {
    match check_kernel(&kernel(tiles)) {
        Err(KernelError::TileDecl(e)) => e,
        other => panic!("expected a tile error, got {other:?}"),
    }
}

#[test]
fn a_well_formed_tile_is_accepted() {
    for space in [
        MemorySpace::Global,
        MemorySpace::Shared,
        MemorySpace::Private,
        MemorySpace::Constant,
    ] {
        let k = kernel(vec![tile("a", space, row_major(4, 8))]);
        assert_eq!(check_kernel(&k), Ok(()), "{space:?}");
    }
}

#[test]
fn an_empty_or_repeated_name_is_refused() {
    assert_eq!(
        refused(vec![tile("", MemorySpace::Shared, row_major(2, 2))]),
        TileError::EmptyName { tile: 0 }
    );
    assert_eq!(
        refused(vec![
            tile("a", MemorySpace::Shared, row_major(2, 2)),
            tile("a", MemorySpace::Shared, row_major(2, 2)),
        ]),
        TileError::DuplicateName { tile: 1 }
    );
}

#[test]
fn a_layout_that_reaches_past_an_i32_is_refused() {
    assert!(Layout::new(IntTuple::ints([0, 4]), IntTuple::ints([4, 1])).is_err());
    let wide =
        Layout::new(IntTuple::ints([2, 2]), IntTuple::ints([1 << 30, 1 << 30])).expect("a layout");
    assert_eq!(
        refused(vec![tile("a", MemorySpace::Shared, wide)]),
        TileError::LayoutTooLarge { tile: 0 }
    );
}

#[test]
fn a_space_a_tile_cannot_live_in_is_refused() {
    for space in [
        MemorySpace::Tensor,
        MemorySpace::Tile,
        MemorySpace::WorkgroupTile,
    ] {
        assert_eq!(
            refused(vec![tile("a", space, row_major(2, 2))]),
            TileError::Space { tile: 0, space }
        );
    }
}

#[test]
fn a_kernel_without_tiles_keeps_its_text_and_a_tile_round_trips() {
    let bare = serde_json::to_string(&kernel(Vec::new())).expect("json");
    assert!(!bare.contains("tiles"), "{bare}");
    let with = kernel(vec![tile("a", MemorySpace::Shared, row_major(4, 8))]);
    let text = serde_json::to_string(&with).expect("json");
    let back: KernelFn = serde_json::from_str(&text).expect("parses");
    assert_eq!(back, with);
}
