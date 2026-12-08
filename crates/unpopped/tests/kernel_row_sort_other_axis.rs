// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A sort along an axis other than last, as a C-recipe** (Triton union row 24): the lifted row sort addresses its buffers
//! logically, so a view that swaps the wanted axis to the end (permuted shape and strides over the same memory) sorts that
//! axis with no new IR. The reference sorts each lane by hand with a stable `sort_by_key`. Triton's own tie order is not
//! stated in its documentation, so the order here is the IR's: ties keep ascending original index.

use unpopped::ir::{OpDef, SortOrder};
use unpopped::kernel::check_kernel;
use unpopped::kernel_lift::lift_row_sort_opdef;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, run_kernel};
use unpopped_vocab::ElementKind::I32;

/// `[2, 5, 3]`: sorting dim 0 or dim 1 both differ from sorting dim 2.
const SHAPE: [usize; 3] = [2, 5, 3];
const LEN: usize = 30;

/// Distinct enough to be unsorted along every axis, with ties.
fn input() -> Vec<i32> {
    (0..LEN as i32).map(|i| (i * 17 + i / 4) % 7 - 3).collect()
}

fn strides() -> [usize; 3] {
    [SHAPE[1] * SHAPE[2], SHAPE[2], 1]
}

/// The row-major memory of `SHAPE`, seen with `axis` swapped to the end.
fn view(values: &[i32], axis: usize) -> TypedBuffer {
    let mut shape: Vec<i64> = SHAPE.iter().map(|&e| e as i64).collect();
    let mut st: Vec<i64> = strides().iter().map(|&e| e as i64).collect();
    shape.swap(axis, 2);
    st.swap(axis, 2);
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    TypedBuffer::new(I32, shape, st, bytes)
}

fn ints(arg: &KernelArg) -> Vec<i32> {
    let KernelArg::Buffer(b) = arg else {
        unreachable!("a buffer")
    };
    b.bytes
        .chunks(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Values and indices of the lifted sort, run through views that put `axis` last.
fn sorted(order: SortOrder, axis: usize) -> (Vec<i32>, Vec<i32>) {
    let op = OpDef::row_sort_indices("s", I32, order);
    let k = lift_row_sort_opdef(&op, I32, 3).expect("the row sort lifts");
    assert_eq!(check_kernel(&k), Ok(()));
    let zero = [0; LEN];
    let mut args: Vec<KernelArg> = [&input()[..], &zero, &zero]
        .iter()
        .map(|v| KernelArg::Buffer(view(v, axis)))
        .collect();
    let mut extents = SHAPE;
    extents.swap(axis, 2);
    args.extend(extents.iter().map(|&e| KernelArg::Int(e as i128)));
    run_kernel(&k, &mut args).expect("the kernel runs");
    (ints(&args[1]), ints(&args[2]))
}

/// Each lane along `axis`, sorted by hand.
fn reference(order: SortOrder, axis: usize) -> (Vec<i32>, Vec<i32>) {
    let (data, step, n) = (input(), strides()[axis], SHAPE[axis]);
    let (mut vals, mut idx) = (vec![0; LEN], vec![0; LEN]);
    for base in (0..LEN).filter(|b| (b / step) % n == 0) {
        let mut lane: Vec<usize> = (0..n).collect();
        lane.sort_by_key(|&i| {
            let v = data[base + i * step];
            match order {
                SortOrder::Asc => v,
                SortOrder::Desc => -v,
            }
        });
        for (pos, &i) in lane.iter().enumerate() {
            vals[base + pos * step] = data[base + i * step];
            idx[base + pos * step] = i as i32;
        }
    }
    (vals, idx)
}

#[test]
fn a_permuted_view_sorts_the_chosen_axis() {
    for order in [SortOrder::Asc, SortOrder::Desc] {
        for axis in 0..3 {
            assert_eq!(
                sorted(order, axis),
                reference(order, axis),
                "{order:?} axis {axis}"
            );
        }
    }
}

#[test]
fn sorting_the_last_axis_is_not_the_answer_for_another() {
    // Control: the corpus tells the axes apart, so a view that was ignored would fail above.
    let last = sorted(SortOrder::Asc, 2);
    for axis in 0..2 {
        assert_ne!(sorted(SortOrder::Asc, axis).0, last.0, "axis {axis}");
    }
}
