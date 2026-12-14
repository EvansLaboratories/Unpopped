// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A whole-tile persistent loop** (union rows CUDA 13 and the persistent-kernel part of Triton 51): the caller states how many blocks stay resident (the launch grid),
//! and block `b` works through tiles `b`, `b + B`, `b + 2B`, ... of a grid of `B` blocks until the tiles run out. A tile is
//! never divided between blocks. Each tile is staged in `Shared` memory and written back reversed, plus its tile index, so
//! the result is `out[8t + i] = in[8t + 7 - i] + t` for every block count.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, Unroll, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::{run_launch, run_launch_scheduled};
use unpopped_vocab::ElementKind::I32;

const WIDTH: i64 = 8;
const TILES: i64 = 7;
const NTILES: u32 = 0;
const TILE: u32 = 1;
const VALUE: u32 = 2;
const MIRRORED: u32 = 3;

fn c(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), I32)
}

fn id(e: ExecId) -> ScalarExpr {
    ScalarExpr::Cast(
        Box::new(ScalarExpr::Exec(e)),
        CastSpec {
            to: I32,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    )
}

fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}

/// Element `i` of the current tile.
fn in_tile(buffer: u32, i: ScalarExpr) -> Place {
    let base = ScalarExpr::Mul(Box::new(ScalarExpr::Local(TILE)), Box::new(c(WIDTH)));
    Place::Logical {
        buffer,
        coords: vec![add(base, i)],
    }
}

fn staged(index: ScalarExpr) -> Place {
    Place::Alloc { alloc: 0, index }
}

/// The work on one tile: stage it in `Shared`, then write it back reversed, plus the tile index.
fn one_tile() -> Vec<Stmt> {
    let tid = || id(ExecId::ThreadIdx(0));
    let mirror = ScalarExpr::Sub(Box::new(c(WIDTH - 1)), Box::new(tid()));
    vec![
        Stmt::Load {
            local: VALUE,
            place: in_tile(0, tid()),
        },
        Stmt::Store {
            place: staged(tid()),
            value: ScalarExpr::Local(VALUE),
        },
        Stmt::barrier(Scope::Block),
        Stmt::Load {
            local: MIRRORED,
            place: staged(mirror),
        },
        Stmt::Store {
            place: in_tile(1, tid()),
            value: add(ScalarExpr::Local(MIRRORED), ScalarExpr::Local(TILE)),
        },
        // the next tile reuses the staging array
        Stmt::barrier(Scope::Block),
    ]
}

/// The persistent kernel on `blocks` resident blocks; `stride` is what the tile counter advances by.
fn kernel(blocks: u32, stride: ScalarExpr) -> KernelFn {
    let body = vec![Stmt::For {
        local: TILE,
        start: id(ExecId::BlockIdx(0)),
        end: ScalarExpr::Local(NTILES),
        step: stride,
        unroll: Unroll::default(),
        body: Block(one_tile()),
    }];
    KernelFn::new(
        "persistent_tiles",
        I32,
        vec![
            Param::buffer("input", I32, BufferRole::Read, Some(1)),
            Param::buffer("out", I32, BufferRole::ReadWrite, Some(1)),
            Param::scalar("ntiles", I32, NTILES),
        ],
        vec![
            LocalDecl::scalar(I32),
            LocalDecl::scalar(I32),
            LocalDecl::scalar(I32),
            LocalDecl::scalar(I32),
        ],
        Block(body),
    )
    .with_launch(LaunchShape::new([WIDTH as u32, 1, 1], [blocks, 1, 1]))
    .with_allocs(vec![AllocDecl::new(
        "tile",
        MemorySpace::Shared,
        I32,
        Extent::Static(WIDTH as u32),
    )])
}

fn input(i: i64) -> i32 {
    (i * i % 101) as i32 - 50
}

fn run(k: &KernelFn) -> Vec<i32> {
    run_seeded(k, None)
}

/// [`run`] in program order, or in the interleaving `seed` picks.
fn run_seeded(k: &KernelFn, seed: Option<u64>) -> Vec<i32> {
    assert_eq!(check_kernel(k), Ok(()), "well formed");
    let n = WIDTH * TILES;
    let bytes = (0..n).flat_map(|i| input(i).to_le_bytes()).collect();
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::new(I32, vec![n], vec![1], bytes)),
        KernelArg::Buffer(TypedBuffer::new(
            I32,
            vec![n],
            vec![1],
            vec![0; 4 * n as usize],
        )),
        KernelArg::Int(i128::from(TILES)),
    ];
    match seed {
        Some(seed) => run_launch_scheduled(k, &mut args, seed, 10_000).expect("runs"),
        None => run_launch(k, &mut args).expect("runs"),
    }
    let KernelArg::Buffer(b) = &args[1] else {
        unreachable!("a buffer")
    };
    b.bytes
        .chunks(4)
        .map(|w| i32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

fn reference() -> Vec<i32> {
    (0..TILES)
        .flat_map(|t| (0..WIDTH).map(move |i| input(t * WIDTH + WIDTH - 1 - i) + t as i32))
        .collect()
}

#[test]
fn every_block_count_computes_every_tile() {
    // one block, a count that does not divide the tiles, one block per tile, and more blocks than tiles
    for blocks in [1, 3, 7, 10] {
        assert_eq!(
            run(&kernel(blocks, id(ExecId::GridDim(0)))),
            reference(),
            "{blocks} blocks"
        );
    }
}

#[test]
fn a_stride_past_the_block_count_leaves_tiles_undone() {
    let wrong = run(&kernel(3, add(id(ExecId::GridDim(0)), c(1))));
    assert_ne!(wrong, reference());
    // tile 3 belongs to no block under a stride of 4
    assert_eq!(wrong[24..32], [0; 8]);
}

#[test]
fn every_interleaving_of_the_resident_blocks_computes_every_tile() {
    for seed in 0..32 {
        let k = kernel(3, id(ExecId::GridDim(0)));
        assert_eq!(run_seeded(&k, Some(seed)), reference(), "seed {seed}");
    }
}
