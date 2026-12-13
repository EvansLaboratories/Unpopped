// SPDX-License-Identifier: MIT OR Apache-2.0
//! The named interleaved layouts against flat offset formulas written independently of them, over every coordinate, and
//! `reshape` against the layout it reshapes, over every index.

use unpopped_vocab::layout_algebra::{IntTuple, Layout, LayoutError};

const BLOCK: i64 = 4;

fn at(layout: &Layout, coords: &[i64]) -> i64 {
    let shape = layout.shape().leaves();
    let (mut index, mut below) = (0, 1);
    for (&c, &e) in coords.iter().zip(&shape) {
        index += c * below;
        below *= e;
    }
    layout.call(index).expect("in range")
}

#[test]
fn an_interleaved_matrix_stores_blocks_of_the_minor_dimension_together() {
    let (rows, cols) = (8, 12);
    let by_cols = Layout::column_major_interleaved(rows, cols, BLOCK).expect("cols divide");
    let by_rows = Layout::row_major_interleaved(rows, cols, BLOCK).expect("rows divide");
    for r in 0..rows {
        for c in 0..cols {
            let want = (c / BLOCK) * rows * BLOCK + r * BLOCK + c % BLOCK;
            assert_eq!(at(&by_cols, &[r, c % BLOCK, c / BLOCK]), want, "({r},{c})");
            let want = (r / BLOCK) * cols * BLOCK + c * BLOCK + r % BLOCK;
            assert_eq!(at(&by_rows, &[r % BLOCK, r / BLOCK, c]), want, "({r},{c})");
        }
    }
}

#[test]
fn a_channel_blocked_tensor_keeps_each_block_of_channels_innermost() {
    let (n, ch, h, w) = (2, 8, 3, 5);
    let l = Layout::channel_blocked(n, ch, h, w, BLOCK).expect("channels divide");
    assert_eq!(l.size(), n * ch * h * w);
    for i in 0..n * ch * h * w {
        let (b, c, y, x) = (i / (ch * h * w), i / (h * w) % ch, i / w % h, i % w);
        let want = (b * (ch / BLOCK) + c / BLOCK) * h * w * BLOCK + (y * w + x) * BLOCK + c % BLOCK;
        assert_eq!(at(&l, &[b, c % BLOCK, c / BLOCK, y, x]), want, "{i}");
    }
}

#[test]
fn a_size_the_block_does_not_divide_is_refused() {
    let odd = Layout::column_major_interleaved(8, 10, BLOCK);
    assert_eq!(odd, Err(LayoutError::NotDivisible));
    let odd = Layout::channel_blocked(1, 6, 2, 2, BLOCK);
    assert_eq!(odd, Err(LayoutError::NotDivisible));
    assert!(Layout::row_major_interleaved(8, 8, 0).is_err());
}

#[test]
fn a_reshape_keeps_every_element_at_its_index() {
    let strided = Layout::new(IntTuple::ints([4, 6]), IntTuple::ints([1, 8])).expect("a layout");
    let out = strided
        .reshape(IntTuple::ints([2, 2, 3, 2]))
        .expect("expressible");
    assert_eq!(out.shape().leaves(), vec![2, 2, 3, 2]);
    for i in 0..strided.size() {
        assert_eq!(out.call(i), strided.call(i), "{i}");
    }
    // two modes that lie end to end are one run, so they can be cut anywhere the size allows
    let dense = Layout::new(IntTuple::ints([6, 4]), IntTuple::ints([1, 6])).expect("a layout");
    let out = dense.reshape(IntTuple::ints([8, 3])).expect("one run");
    for i in 0..dense.size() {
        assert_eq!(out.call(i), dense.call(i), "{i}");
    }
    assert_eq!(
        strided.reshape(IntTuple::ints([5, 5])),
        Err(LayoutError::ProfileMismatch)
    );
    // a mode of 6 cannot be cut across the gap between the two stride runs
    assert_eq!(
        strided.reshape(IntTuple::ints([3, 8])),
        Err(LayoutError::NotDivisible)
    );
}
