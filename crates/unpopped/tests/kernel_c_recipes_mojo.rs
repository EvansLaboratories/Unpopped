// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Mojo `LayoutTensor` operations as recipes** (union row Mojo 39): `tile`, `distribute`, `vectorize`, `slice`,
//! `copy_from` and the async copy to shared memory. A tensor is (allocation, `Layout`); each operation is index arithmetic
//! over it, and the async copy is `Stmt::CopyAsync`. The source is an 8x8 row-major tensor in allocation 0.
//! Each test has a hand-written reference and a mutant that changes the VALUE.

#[path = "c_recipes/harness.rs"]
mod harness;
use harness::*;
use unpopped::kernel::{BarrierKind, CacheHint, KernelFn, Stmt};
use unpopped_vocab::ElementKind::U32;

fn one_block(threads: u32, locals: u32, allocs: u32) -> Shape {
    let mut shapes = vec![shared(64)];
    shapes.extend((1..allocs).map(|_| shared(64)));
    Shape {
        threads,
        blocks: 1,
        total: 64,
        locals: vec![U32; locals as usize],
        allocs: shapes,
    }
}

// ---- tile ------------------------------------------------------------------------------------------------------------

/// `t.tile[4, 4](ti, tj)`: thread `t` of 4 takes tile `(t / 2, t % 2)` of the 8x8 tensor and stores it densely. The mutant
/// steps the tile row by one element row, not by the tile's height.
fn tile_kernel(row_step: i64) -> KernelFn {
    let origin = add(
        mul(div(tid(), 2), u(8 * row_step)),
        mul(rem(tid(), 2), u(4)),
    );
    let inner = lay("(4,4):(1,8)");
    let mut mid = load_all(2, 16, &|i| {
        sh(0, add(origin.clone(), lay_expr(&inner, u(i64::from(i)))))
    });
    mid.extend(store_all(mul(tid(), u(16)), 16, &|i| l(2 + i)));
    kernel(one_block(4, 18, 1), vec![], mid)
}

#[test]
fn mojo_39_tile_at_a_tile_coordinate() {
    let want: Vec<u32> = (0..64i64)
        .map(|g| {
            let (t, i) = (g / 16, g % 16);
            val(8 * (4 * (t / 2) + i / 4) + 4 * (t % 2) + i % 4)
        })
        .collect();
    assert_eq!(run64(&tile_kernel(4), 64), want);
    assert_ne!(run64(&tile_kernel(1), 64), want, "mutant: tile row step");
}

// ---- distribute ------------------------------------------------------------------------------------------------------

/// `distribute` with a thread layout: 4 threads share 16 elements cyclically, thread `t` owning `t, t + 4, t + 8, t + 12`
/// (the thread is the fast axis, so the map `16:1` of `t + 4 k` is the identity). The mutant's map `(4,4):(4,1)` gives each
/// thread a contiguous block.
fn distribute_kernel(map: &str) -> KernelFn {
    let m = lay(map);
    let mine = |k: u32| lay_expr(&m, add(tid(), u(4 * i64::from(k))));
    let mut mid = load_all(2, 4, &|k| sh(0, mine(k)));
    mid.extend(store_all(mul(tid(), u(4)), 4, &|k| l(2 + k)));
    kernel(one_block(4, 6, 1), vec![], mid)
}

#[test]
fn mojo_39_distribute_by_a_thread_layout() {
    let want: Vec<u32> = (0..16i64).map(|g| val(g / 4 + 4 * (g % 4))).collect();
    assert_eq!(run64(&distribute_kernel("16:1"), 16), want);
    assert_ne!(
        run64(&distribute_kernel("(4,4):(4,1)"), 16),
        want,
        "mutant: contiguous blocks"
    );
}

// ---- vectorize -------------------------------------------------------------------------------------------------------

/// `vectorize[1, 4]`: the element is a width-4 run along a row, so thread `t` of 16 holds four adjacent lanes and stores their
/// sum. The mutant takes its lanes one row apart (a vector along the column).
fn vectorize_kernel(lane_step: i64) -> KernelFn {
    let base = mul(tid(), u(4));
    let mut mid = load_all(2, 4, &|j| {
        sh(0, add(base.clone(), u(i64::from(j) * lane_step)))
    });
    let sum = (0..4).fold(u(0), |a, j| add(a, l(2 + j)));
    mid.extend(store_all(tid(), 1, &|_| sum.clone()));
    kernel(one_block(10, 6, 1), vec![], mid)
}

#[test]
fn mojo_39_vectorize_takes_a_run_of_lanes() {
    let want: Vec<u32> = (0..10i64)
        .map(|t| (0..4).map(|j| val(4 * t + j)).sum())
        .collect();
    assert_eq!(run64(&vectorize_kernel(1), 10), want);
    assert_ne!(
        run64(&vectorize_kernel(8), 10),
        want,
        "mutant: lanes down a column"
    );
}

// ---- slice -----------------------------------------------------------------------------------------------------------

/// `slice`: the 2x3 window at row `t + 1` (a runtime coordinate) and column 2 (a static one). The mutant drops the static
/// column.
fn slice_kernel(column: i64) -> KernelFn {
    let view = lay("(2,3):(8,1)");
    let origin = add(mul(add(tid(), u(1)), u(8)), u(column));
    let mut mid = load_all(2, 6, &|i| {
        sh(0, add(origin.clone(), lay_expr(&view, u(i64::from(i)))))
    });
    mid.extend(store_all(mul(tid(), u(6)), 6, &|i| l(2 + i)));
    kernel(one_block(4, 8, 1), vec![], mid)
}

#[test]
fn mojo_39_slice_at_a_static_and_a_runtime_coordinate() {
    let want: Vec<u32> = (0..24i64)
        .map(|g| {
            let (t, i) = (g / 6, g % 6);
            // colex over (2,3): the row index moves fastest
            val(8 * (t + 1 + i % 2) + 2 + i / 2)
        })
        .collect();
    assert_eq!(run64(&slice_kernel(2), 24), want);
    assert_ne!(run64(&slice_kernel(0), 24), want, "mutant: column dropped");
}

// ---- copy_from -------------------------------------------------------------------------------------------------------

fn barrier() -> Stmt {
    Stmt::Barrier {
        scope: unpopped::exec::Scope::Block,
        kind: BarrierKind::Full,
    }
}

/// `dst.copy_from(src)` between two layouts: the row-major 8x8 source into a column-major destination (allocation 1), one
/// element per thread, then the destination's storage is stored. The mutant gives the destination the source's layout.
fn copy_from_kernel(dst: &str) -> KernelFn {
    let d = lay(dst);
    let logical = add(mul(rem(tid(), 8), u(8)), div(tid(), 8));
    let mut mid = load_all(2, 1, &|_| sh(0, logical.clone()));
    mid.push(Stmt::Store {
        place: sh(1, lay_expr(&d, tid())),
        value: l(2),
    });
    mid.push(barrier());
    mid.extend(load_all(3, 1, &|_| sh(1, tid())));
    mid.extend(store_all(tid(), 1, &|_| l(3)));
    kernel(one_block(64, 4, 2), vec![], mid)
}

#[test]
fn mojo_39_copy_from_converts_between_layouts() {
    // thread t holds logical (row t / 8 .. column t % 8) read in column order, so storage i is val(8 (i % 8) + i / 8)
    let want: Vec<u32> = (0..64i64).map(|i| val(8 * (i % 8) + i / 8)).collect();
    assert_eq!(run64(&copy_from_kernel("64:1"), 64), want);
    assert_ne!(
        run64(&copy_from_kernel("(8,8):(8,1)"), 64),
        want,
        "mutant: destination in the source's order"
    );
}

// ---- async copy to shared memory -------------------------------------------------------------------------------------

/// The async copy: tile `(1, 1)` of the 8x8 global source, a 4x4 block, staged into a dense shared array, four elements per
/// thread, committed, waited for, and read after a barrier. `stride` is the source's row stride (8; the mutant says 4).
fn async_kernel(stride: i64) -> KernelFn {
    let from = add(mul(add(u(4), tid()), u(stride)), u(4));
    let to = mul(tid(), u(4));
    let mut mid = vec![
        Stmt::CopyAsync {
            valid: None,
            cache: CacheHint::Auto,
            l2_prefetch: None,
            dst: sh(1, to.clone()),
            src: at(0, from),
            elems: 4,
        },
        Stmt::AsyncCommit,
        Stmt::AsyncWait { pending: 0 },
        barrier(),
    ];
    mid.extend(load_all(2, 4, &|j| sh(1, add(to.clone(), u(i64::from(j))))));
    mid.extend(store_all(to, 4, &|j| l(2 + j)));
    kernel(one_block(4, 6, 2), vec![], mid)
}

#[test]
fn mojo_39_async_copy_stages_a_tile_into_shared_memory() {
    let want: Vec<u32> = (0..16i64)
        .map(|i| val(8 * (4 + i / 4) + 4 + i % 4))
        .collect();
    assert_eq!(run64(&async_kernel(8), 16), want);
    assert_ne!(run64(&async_kernel(4), 16), want, "mutant: source stride");
}
