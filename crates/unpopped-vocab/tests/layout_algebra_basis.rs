// SPDX-License-Identifier: MIT OR Apache-2.0
//! Basis-element strides: the identity layout gives back each index's coordinate, and a slice, a scale and a composition
//! of it move the coordinates the way the integer algebra moves offsets.

use unpopped_vocab::layout_algebra::{BasisLayout, IntTuple, Layout, LayoutError, SliceCrd};

#[test]
fn the_identity_layout_maps_an_index_to_its_coordinate() {
    let id = BasisLayout::identity(&IntTuple::ints([4, 8])).expect("a shape");
    assert_eq!(id.axes(), 2);
    for i in 0..32 {
        assert_eq!(id.call(i), Ok(vec![i % 4, i / 4]), "{i}");
    }
    let line = BasisLayout::identity(&IntTuple::Int(6)).expect("a shape");
    assert_eq!(line.call(5), Ok(vec![5]));
}

#[test]
fn a_nested_mode_counts_along_one_axis() {
    let shape = IntTuple::tuple([IntTuple::ints([2, 3]), IntTuple::Int(5)]);
    let id = BasisLayout::identity(&shape).expect("a shape");
    assert_eq!(id.axes(), 2);
    for i in 0..30 {
        assert_eq!(id.call(i), Ok(vec![i % 6, i / 6]), "{i}");
    }
}

#[test]
fn a_tile_of_the_coordinates_is_an_origin_and_a_smaller_layout() {
    // 4 by 8 cut into 2 by 4 tiles: ((in-tile, tile), (in-tile, tile))
    let shape = IntTuple::tuple([IntTuple::ints([2, 2]), IntTuple::ints([4, 2])]);
    let id = BasisLayout::identity(&shape).expect("a shape");
    let pick = |tile: i64| SliceCrd::Tuple(vec![SliceCrd::All, SliceCrd::At(tile)]);
    let (tile, origin) = id
        .slice(&SliceCrd::Tuple(vec![pick(1), pick(1)]))
        .expect("in range");
    assert_eq!(origin, vec![2, 4]);
    for i in 0..8 {
        assert_eq!(tile.call(i), Ok(vec![i % 2, i / 2]), "{i}");
    }
}

#[test]
fn a_scaled_basis_and_a_composition_move_the_coordinates() {
    let id = BasisLayout::identity(&IntTuple::ints([4, 8])).expect("a shape");
    let spread = id.scaled(&[2, 16]).expect("two axes");
    assert_eq!(spread.call(5), Ok(vec![2, 16]));
    assert_eq!(id.scaled(&[2]), Err(LayoutError::ProfileMismatch));
    let evens = Layout::new(IntTuple::ints([2, 8]), IntTuple::ints([2, 4])).expect("a layout");
    let half = id.composition(&evens).expect("divides");
    for i in 0..16 {
        assert_eq!(half.call(i), Ok(vec![2 * (i % 2), i / 2]), "{i}");
    }
}
