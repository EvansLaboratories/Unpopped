// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Tile values** (`docs/design-tile-values.md`; union rows CuTe 17 and 22 to 25, Mojo 38): a tile is bound once, from an
//! allocation or from another tile, and its elements are read and written through `Place::Tile`. The `Shared` array holds
//! `0..64` (element `i` is `i`), so what a thread reads is the element it named.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, Stmt, Unroll, check_kernel,
};
use unpopped::kernel_tile::{TileDecl, TileTy};
use unpopped::kernel_tile_value::{TileFrom, TileValueError};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, I32, U8};
use unpopped_vocab::layout_algebra::{IntTuple, Layout};

fn c(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), I32)
}

fn tid() -> ScalarExpr {
    let spec = CastSpec {
        to: I32,
        round: RoundMode::NearestEven,
        sat: Saturation::Wrap,
    };
    ScalarExpr::Cast(Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))), spec)
}

fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}

fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Mul(Box::new(a), Box::new(b))
}

fn lay(t: &str) -> Layout {
    t.parse().unwrap_or_else(|e| panic!("{t}: {e}"))
}

/// A tiler of `n` elements.
fn tiler(n: i64) -> Layout {
    Layout::col_major(IntTuple::ints([n])).expect("a tiler")
}

fn tile(name: &str, elem: ElementKind, layout: &str) -> TileDecl {
    TileDecl::new(name, TileTy::new(elem, MemorySpace::Shared, lay(layout)))
}

fn bind(tile: u32, from: TileFrom) -> Stmt {
    Stmt::TileBind { tile, from }
}

/// The whole 8 by 8 row-major matrix at allocation element 0.
fn whole() -> Stmt {
    bind(
        0,
        TileFrom::Alloc {
            alloc: 0,
            origin: c(0),
        },
    )
}

/// `threads` threads: fill the array with `0..64`, run `mid`, which writes `out`.
fn kernel(threads: u32, tiles: Vec<TileDecl>, mid: Vec<Stmt>) -> KernelFn {
    let fill = Block(vec![Stmt::Store {
        place: Place::Alloc {
            alloc: 0,
            index: ScalarExpr::Local(0),
        },
        value: ScalarExpr::Local(0),
    }]);
    let mut body = vec![
        Stmt::For {
            local: 0,
            start: tid(),
            end: c(64),
            step: c(i64::from(threads)),
            unroll: Unroll::None,
            body: fill,
        },
        Stmt::barrier(Scope::Block),
    ];
    body.extend(mid);
    let mut k = KernelFn::new(
        "tile_value",
        I32,
        vec![Param::buffer("out", I32, BufferRole::Write, Some(1))],
        vec![LocalDecl::scalar(I32); FIRST as usize + 16],
        Block(body),
    )
    .with_launch(LaunchShape::new([threads, 1, 1], [1, 1, 1]))
    .with_allocs(vec![AllocDecl::new(
        "m",
        MemorySpace::Shared,
        I32,
        Extent::Static(64),
    )]);
    k.tiles = tiles;
    k
}

/// The first local of `copy_out`: a `Load` declares its local, so each element has its own.
const FIRST: u32 = 2;

/// `out[base + i] = tile[i]` for `i < n`.
fn copy_out(tile: u32, n: i64, base: ScalarExpr) -> Vec<Stmt> {
    (0..n)
        .flat_map(|i| {
            vec![
                Stmt::Load {
                    local: FIRST + i as u32,
                    place: Place::Tile { tile, index: c(i) },
                },
                Stmt::Store {
                    place: Place::Logical {
                        buffer: 0,
                        coords: vec![add(base.clone(), c(i))],
                    },
                    value: ScalarExpr::Local(FIRST + i as u32),
                },
            ]
        })
        .collect()
}

fn run(k: &KernelFn, len: i64) -> Vec<i32> {
    assert_eq!(check_kernel(k), Ok(()), "well formed");
    let out = TypedBuffer::new(I32, vec![len], vec![1], vec![0; 4 * len as usize]);
    let mut args = [KernelArg::Buffer(out)];
    run_launch(k, &mut args).unwrap_or_else(|e| panic!("{e:?}"));
    let KernelArg::Buffer(b) = &args[0] else {
        unreachable!("a buffer")
    };
    b.bytes
        .chunks(4)
        .map(|w| i32::from_le_bytes(w.try_into().expect("four bytes")))
        .collect()
}

fn refused(k: &KernelFn) -> TileValueError {
    match check_kernel(k) {
        Err(KernelError::TileValue(e)) => e,
        other => panic!("not refused for its tile value: {other:?}"),
    }
}

// ---- local_tile and slice --------------------------------------------------------------------------------------------

/// Thread `t` of 4 takes tile `t` (column fastest) of the 4 by 4 tiling of the matrix, then row 2 of that tile.
fn local_tile_kernel(coord: ScalarExpr, row: i64) -> KernelFn {
    let tiles = vec![
        tile("m", I32, "(8,8):(8,1)"),
        tile("t", I32, "(4,4):(8,1)"),
        tile("row", I32, "(4):(1)"),
    ];
    let mut mid = vec![
        whole(),
        bind(
            1,
            TileFrom::LocalTile {
                tile: 0,
                tilers: vec![tiler(4), tiler(4)],
                coord,
            },
        ),
        bind(
            2,
            TileFrom::Slice {
                tile: 1,
                at: vec![Some(c(row)), None],
            },
        ),
    ];
    mid.extend(copy_out(2, 4, mul(tid(), c(4))));
    kernel(4, tiles, mid)
}

/// The elements of row `row` of tile `t` of the tiling, from the definitions: tile `(t % 2, t / 2)`, row-major matrix.
fn row_of_tile(row: i64) -> Vec<i32> {
    (0..4)
        .flat_map(|t: i64| (0..4).map(move |j| (8 * (4 * (t % 2) + row) + 4 * (t / 2) + j) as i32))
        .collect()
}

#[test]
fn a_local_tile_and_a_slice_of_it_hold_the_elements_the_definitions_name() {
    assert_eq!(run(&local_tile_kernel(tid(), 2), 16), row_of_tile(2));
    // the mutants: every thread the same tile; another row
    assert_ne!(run(&local_tile_kernel(c(0), 2), 16), row_of_tile(2));
    assert_ne!(run(&local_tile_kernel(tid(), 1), 16), row_of_tile(2));
}

#[test]
fn the_tile_value_is_captured_at_the_bind() {
    // local 1 is the origin at the bind; changing it afterwards moves nothing
    let tiles = vec![tile("t", I32, "(4):(1)")];
    let origin = |value| Stmt::Assign { local: 1, value };
    let mut mid = vec![
        Stmt::Let {
            local: 1,
            init: c(8),
        },
        bind(
            0,
            TileFrom::Alloc {
                alloc: 0,
                origin: ScalarExpr::Local(1),
            },
        ),
        origin(c(40)),
    ];
    mid.extend(copy_out(0, 4, c(0)));
    assert_eq!(run(&kernel(1, tiles, mid), 4), vec![8, 9, 10, 11]);
}

// ---- partition -------------------------------------------------------------------------------------------------------

/// Four threads share the 8 by 8 matrix by a 2 by 2 thread grid: thread `t` holds rows `t % 2 + 2 i`, columns
/// `t / 2 + 2 j`.
fn partition_kernel(thread: ScalarExpr) -> KernelFn {
    let tiles = vec![
        tile("m", I32, "(8,8):(8,1)"),
        tile("mine", I32, "(4,4):(16,2)"),
    ];
    let mut mid = vec![
        whole(),
        bind(
            1,
            TileFrom::Partition {
                tile: 0,
                tilers: vec![tiler(2), tiler(2)],
                thread,
            },
        ),
    ];
    mid.extend(copy_out(1, 16, mul(tid(), c(16))));
    kernel(4, tiles, mid)
}

#[test]
fn a_partition_gives_each_thread_its_strided_share() {
    let want: Vec<i32> = (0..4)
        .flat_map(|t: i64| {
            (0..16).map(move |k| (8 * (t % 2 + 2 * (k % 4)) + t / 2 + 2 * (k / 4)) as i32)
        })
        .collect();
    let got = run(&partition_kernel(tid()), 64);
    assert_eq!(got, want);
    let mut all = got;
    all.sort_unstable();
    assert_eq!(all, (0..64).collect::<Vec<_>>(), "exactly once each");
    assert_ne!(
        run(&partition_kernel(c(0)), 64),
        want,
        "mutant: one thread's share"
    );
}

// ---- owned storage and recast ----------------------------------------------------------------------------------------

#[test]
fn a_tile_nothing_binds_owns_private_storage() {
    let mut own = tile("own", I32, "(4):(1)");
    own.ty.space = MemorySpace::Private;
    let written = |scale: i64| {
        let mut mid: Vec<Stmt> = (0..4)
            .map(|i| Stmt::Store {
                place: Place::Tile {
                    tile: 0,
                    index: c(i),
                },
                value: add(tid(), c(scale * i)),
            })
            .collect();
        mid.extend(copy_out(0, 4, mul(tid(), c(4))));
        run(&kernel(2, vec![own.clone()], mid), 8)
    };
    let want: Vec<i32> = (0..2)
        .flat_map(|t| (0..4).map(move |i| t + 10 * i))
        .collect();
    assert_eq!(written(10), want);
    assert_ne!(written(9), want, "mutant: the step between elements");
}

/// Four pipeline stages of 16 elements each, the stage the slowest mode: step `s` cuts stage `stage(s)` and copies it out.
fn stages(stage: ScalarExpr) -> Vec<i32> {
    let tiles = vec![
        tile("m", I32, "(4,16):(16,1)"),
        tile("stage", I32, "(16):(1)"),
    ];
    let mut body = vec![bind(
        1,
        TileFrom::Slice {
            tile: 0,
            at: vec![Some(stage), None],
        },
    )];
    body.extend(copy_out(1, 16, mul(ScalarExpr::Local(1), c(16))));
    let mid = vec![
        whole(),
        Stmt::For {
            local: 1,
            start: c(0),
            end: c(4),
            step: c(1),
            unroll: Unroll::None,
            body: Block(body),
        },
    ];
    run(&kernel(1, tiles, mid), 64)
}

#[test]
fn a_loop_cuts_each_pipeline_stage_in_turn() {
    let want: Vec<i32> = (0..64).collect();
    assert_eq!(stages(ScalarExpr::Local(1)), want);
    assert_ne!(stages(c(0)), want, "mutant: every step reads stage 0");
}

#[test]
fn a_recast_tile_reads_the_same_bytes_as_a_narrower_type() {
    let tiles = vec![tile("t", I32, "(4):(1)"), tile("b", U8, "(16):(1)")];
    let mut mid = vec![
        bind(
            0,
            TileFrom::Alloc {
                alloc: 0,
                origin: c(8),
            },
        ),
        bind(1, TileFrom::Recast { tile: 0 }),
    ];
    for i in 0..16 {
        mid.push(Stmt::Load {
            local: FIRST + i as u32,
            place: Place::Tile {
                tile: 1,
                index: c(i),
            },
        });
        mid.push(Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![c(i)],
            },
            value: ScalarExpr::Cast(
                Box::new(ScalarExpr::Local(FIRST + i as u32)),
                CastSpec {
                    to: I32,
                    round: RoundMode::NearestEven,
                    sat: Saturation::Wrap,
                },
            ),
        });
    }
    let mut k = kernel(1, tiles, mid);
    k.locals[FIRST as usize..].fill(LocalDecl::scalar(U8));
    let want: Vec<i32> = (0..16)
        .map(|i| if i % 4 == 0 { 8 + i / 4 } else { 0 })
        .collect();
    assert_eq!(run(&k, 16), want);
}

// ---- refusals, and the text ------------------------------------------------------------------------------------------

#[test]
fn an_uneven_tiling_or_partition_is_refused() {
    for from in [
        TileFrom::LocalTile {
            tile: 0,
            tilers: vec![tiler(3), tiler(4)],
            coord: c(0),
        },
        TileFrom::Partition {
            tile: 0,
            tilers: vec![tiler(3), tiler(2)],
            thread: tid(),
        },
    ] {
        let tiles = vec![tile("m", I32, "(8,8):(8,1)"), tile("t", I32, "(3,4):(8,1)")];
        let k = kernel(1, tiles, vec![whole(), bind(1, from)]);
        assert!(
            matches!(refused(&k), TileValueError::Algebra { tile: 1, .. }),
            "{k:?}"
        );
    }
}

#[test]
fn a_wrong_declared_layout_a_second_bind_and_a_use_before_the_bind_are_refused() {
    let tiles = || vec![tile("m", I32, "(8,8):(8,1)"), tile("t", I32, "(4,4):(1,4)")];
    let local_tile = || {
        bind(
            1,
            TileFrom::LocalTile {
                tile: 0,
                tilers: vec![tiler(4), tiler(4)],
                coord: c(0),
            },
        )
    };
    let k = kernel(1, tiles(), vec![whole(), local_tile()]);
    assert!(matches!(
        refused(&k),
        TileValueError::Layout { tile: 1, .. }
    ));
    let k = kernel(1, tiles(), vec![whole(), whole()]);
    assert_eq!(refused(&k), TileValueError::BoundTwice { tile: 0 });
    let mut mid = copy_out(0, 1, c(0));
    mid.push(whole());
    let k = kernel(1, tiles(), mid);
    assert_eq!(refused(&k), TileValueError::NotBound { tile: 0 });
    // bound inside a branch: not in scope after it
    let mut mid = vec![Stmt::If {
        cond: c(1),
        then: Block(vec![whole()]),
        els: Block(vec![]),
    }];
    mid.extend(copy_out(0, 1, c(0)));
    let k = kernel(1, tiles(), mid);
    assert_eq!(refused(&k), TileValueError::NotBound { tile: 0 });
}

#[test]
fn an_unbound_tile_outside_private_memory_is_refused() {
    let k = kernel(1, vec![tile("s", I32, "(4):(1)")], copy_out(0, 1, c(0)));
    assert_eq!(refused(&k), TileValueError::UnboundNotPrivate { tile: 0 });
}

#[test]
fn every_bind_form_survives_a_serde_round_trip() {
    for k in [local_tile_kernel(tid(), 2), partition_kernel(tid())] {
        let text = serde_json::to_string(&k).expect("serializes");
        let back: KernelFn = serde_json::from_str(&text).expect("parses");
        assert_eq!(back, k);
    }
}
