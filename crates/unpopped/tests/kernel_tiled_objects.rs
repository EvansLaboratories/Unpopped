// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Tiled copy and tiled MMA objects** (union rows CuTe 26 and 30): `KernelFn::tiled_copies` and `KernelFn::tiled_mmas`
//! declare who holds what, and `TileFrom::CopyPartition` / `MmaPartition` cut one thread's values. Both are exact.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, Stmt, Unroll, check_kernel,
};
use unpopped::kernel_tile::{TileDecl, TileTy, TiledCopyDecl, TiledMmaDecl};
use unpopped::kernel_tile_value::{CopySide, MmaSide, TileFrom, TileValueError};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::I32;
use unpopped_vocab::layout_algebra::Layout;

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

fn lay(t: &str) -> Layout {
    t.parse().unwrap_or_else(|e| panic!("{t}: {e}"))
}

fn tile(name: &str, layout: &str) -> TileDecl {
    TileDecl::new(name, TileTy::new(I32, MemorySpace::Shared, lay(layout)))
}

fn whole(alloc_origin: i64) -> Stmt {
    Stmt::TileBind {
        tile: 0,
        from: TileFrom::Alloc {
            alloc: 0,
            origin: c(alloc_origin),
        },
    }
}

/// Fill `m` with `0..16`, four threads, and bind it whole as tile 0.
fn fill() -> Vec<Stmt> {
    vec![
        Stmt::For {
            local: 0,
            start: tid(),
            end: c(16),
            step: c(4),
            unroll: Unroll::None,
            body: Block(vec![Stmt::Store {
                place: Place::Alloc {
                    alloc: 0,
                    index: ScalarExpr::Local(0),
                },
                value: ScalarExpr::Local(0),
            }]),
        },
        Stmt::barrier(Scope::Block),
        whole(0),
    ]
}

/// Four threads over `m = 0..16`: tile 0 is the first `len` elements, tile 1 is what `from` cuts for thread `t`, and its
/// `values` elements go to `out[t * values + i]`.
fn kernel(tiles: Vec<TileDecl>, from: TileFrom, values: i64) -> KernelFn {
    let mut body = fill();
    body.push(Stmt::TileBind { tile: 1, from });
    for i in 0..values {
        let local = 1 + i as u32;
        let base = ScalarExpr::Mul(Box::new(tid()), Box::new(c(values)));
        body.push(Stmt::Load {
            local,
            place: Place::Tile {
                tile: 1,
                index: c(i),
            },
        });
        body.push(Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![add(base, c(i))],
            },
            value: ScalarExpr::Local(local),
        });
    }
    let mut k = KernelFn::new(
        "tiled",
        I32,
        vec![Param::buffer("out", I32, BufferRole::Write, Some(1))],
        vec![LocalDecl::scalar(I32); 1 + values as usize],
        Block(body),
    )
    .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]))
    .with_allocs(vec![AllocDecl::new(
        "m",
        MemorySpace::Shared,
        I32,
        Extent::Static(16),
    )]);
    k.tiles = tiles;
    k
}

fn run(k: &KernelFn) -> Vec<i32> {
    assert_eq!(check_kernel(k), Ok(()), "well formed");
    let n = 4 * (k.locals.len() as i64 - 1);
    let out = TypedBuffer::new(I32, vec![n], vec![1], vec![0; 4 * n as usize]);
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

/// Thread `t` of 4 reads elements `4 t + v` (source) and writes `t + 4 v` (destination).
fn copy_kernel(side: CopySide, thread: ScalarExpr) -> KernelFn {
    // the source values of a thread are side by side, the destination's are 4 apart
    let declared = match side {
        CopySide::Source => "(4):(1)",
        CopySide::Destination => "(4):(4)",
    };
    let tiles = vec![tile("m", "(16):(1)"), tile("mine", declared)];
    let from = TileFrom::CopyPartition {
        tile: 0,
        copy: 0,
        side,
        thread,
    };
    let mut k = kernel(tiles, from, 4);
    k.tiled_copies = vec![TiledCopyDecl::new(
        "c",
        16,
        lay("(4,4):(4,1)"),
        lay("(4,4):(1,4)"),
    )];
    k
}

#[test]
fn a_copy_partition_holds_the_values_of_its_side() {
    let source: Vec<i32> = (0..16).collect();
    assert_eq!(run(&copy_kernel(CopySide::Source, tid())), source);
    let destination: Vec<i32> = (0..4)
        .flat_map(|t| (0..4).map(move |v| t + 4 * v))
        .collect();
    assert_eq!(run(&copy_kernel(CopySide::Destination, tid())), destination);
    let mutant = run(&copy_kernel(CopySide::Source, c(0)));
    assert_ne!(mutant, source, "mutant: one thread's values");
}

/// A `4 x 4 x 4` tile: thread `t` holds row `t` of `A` (`m + 4 k`).
fn mma_kernel(operand: MmaSide) -> KernelFn {
    let tiles = vec![tile("m", "(16):(1)"), tile("mine", "(4):(4)")];
    let from = TileFrom::MmaPartition {
        tile: 0,
        mma: 0,
        operand,
        thread: tid(),
    };
    let mut k = kernel(tiles, from, 4);
    k.tiled_mmas = vec![TiledMmaDecl::new(
        "g",
        [4, 4, 4],
        lay("(4,4):(1,4)"),
        lay("(4,4):(1,4)"),
        lay("(4,4):(1,4)"),
    )];
    k
}

#[test]
fn an_mma_partition_holds_the_values_of_its_operand() {
    let want: Vec<i32> = (0..4)
        .flat_map(|t| (0..4).map(move |v| t + 4 * v))
        .collect();
    for operand in [MmaSide::A, MmaSide::B, MmaSide::C] {
        assert_eq!(run(&mma_kernel(operand)), want, "{operand:?}");
    }
}

fn refused(k: &KernelFn) -> TileValueError {
    match check_kernel(k) {
        Err(KernelError::TileValue(e)) => e,
        other => panic!("not refused for its tile value: {other:?}"),
    }
}

#[test]
fn an_object_that_is_not_exact_and_a_missing_object_are_refused() {
    // the destination holds element 0 twice
    let mut k = copy_kernel(CopySide::Source, tid());
    k.tiled_copies[0].destination = lay("(4,4):(0,1)");
    assert!(matches!(refused(&k), TileValueError::Object { .. }));
    // `A` leaves half of its operand out
    let mut k = mma_kernel(MmaSide::A);
    k.tiled_mmas[0].a = lay("(4,2):(1,4)");
    assert!(matches!(refused(&k), TileValueError::Object { .. }));
    let mut k = copy_kernel(CopySide::Source, tid());
    k.tiled_copies.clear();
    assert_eq!(refused(&k), TileValueError::NoSuchObject { index: 0 });
}

#[test]
fn the_objects_survive_a_serde_round_trip() {
    for k in [
        copy_kernel(CopySide::Destination, tid()),
        mma_kernel(MmaSide::B),
    ] {
        let text = serde_json::to_string(&k).expect("serializes");
        assert_eq!(serde_json::from_str::<KernelFn>(&text).expect("parses"), k);
    }
}
