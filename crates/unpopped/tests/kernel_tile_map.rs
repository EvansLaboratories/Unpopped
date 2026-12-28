// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Register fragment values** (union row CuTe 20): `Stmt::TileMap` computes a tile value elementwise from tile values of
//! the same extents. Here each thread cuts its share of a `Shared` array, copies it into a `Private` fragment, computes on
//! the fragment and writes the share back.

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
use unpopped_vocab::ElementKind::I32;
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

fn tile(name: &str, space: MemorySpace, n: i64, stride: i64) -> TileDecl {
    let layout = Layout::new(IntTuple::Int(n), IntTuple::Int(stride)).expect("a layout");
    TileDecl::new(name, TileTy::new(I32, space, layout))
}

fn map(dst: u32, args: &[u32], value: ScalarExpr) -> Stmt {
    Stmt::TileMap {
        dst,
        args: args.to_vec(),
        value,
    }
}

/// Fill `m` with `0..8`, two threads, and cut thread `t`'s share `t, t + 2, ..` as tile 0.
fn fill_and_bind() -> Vec<Stmt> {
    vec![
        Stmt::For {
            local: 0,
            start: tid(),
            end: c(8),
            step: c(2),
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
        Stmt::TileBind {
            tile: 0,
            from: TileFrom::Alloc {
                alloc: 0,
                origin: tid(),
            },
        },
    ]
}

/// Thread `t` writes `out[4 t + i] = share[i]`.
fn read_back() -> Vec<Stmt> {
    (0..4)
        .flat_map(|i| {
            let local = 1 + i as u32;
            vec![
                Stmt::Load {
                    local,
                    place: Place::Tile {
                        tile: 0,
                        index: c(i),
                    },
                },
                Stmt::Store {
                    place: Place::Logical {
                        buffer: 0,
                        coords: vec![add(mul(tid(), c(4)), c(i))],
                    },
                    value: ScalarExpr::Local(local),
                },
            ]
        })
        .collect()
}

/// `fill_and_bind`, `mid`, `read_back`.
fn kernel(tiles: Vec<TileDecl>, mid: Vec<Stmt>) -> KernelFn {
    let mut body = fill_and_bind();
    body.extend(mid);
    body.extend(read_back());
    let mut k = KernelFn::new(
        "fragment",
        I32,
        vec![Param::buffer("out", I32, BufferRole::Write, Some(1))],
        vec![LocalDecl::scalar(I32); 5],
        Block(body),
    )
    .with_launch(LaunchShape::new([2, 1, 1], [1, 1, 1]))
    .with_allocs(vec![AllocDecl::new(
        "m",
        MemorySpace::Shared,
        I32,
        Extent::Static(8),
    )]);
    k.tiles = tiles;
    k
}

fn tiles() -> Vec<TileDecl> {
    vec![
        tile("share", MemorySpace::Shared, 4, 2),
        tile("r", MemorySpace::Private, 4, 1),
    ]
}

/// copy in, `r = 10 r + share`, copy out.
fn compute(scale: i64) -> Vec<Stmt> {
    let input = |i| ScalarExpr::Input(i);
    vec![
        map(1, &[0], input(0)),
        map(1, &[1, 0], add(mul(input(0), c(scale)), input(1))),
        map(0, &[1], input(0)),
    ]
}

fn run(k: &KernelFn) -> Vec<i32> {
    assert_eq!(check_kernel(k), Ok(()), "well formed");
    let out = TypedBuffer::new(I32, vec![8], vec![1], vec![0; 32]);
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

fn want() -> Vec<i32> {
    (0..2)
        .flat_map(|t| (0..4).map(move |i| 11 * (t + 2 * i)))
        .collect()
}

#[test]
fn a_fragment_is_computed_elementwise_and_written_back() {
    assert_eq!(run(&kernel(tiles(), compute(10))), want());
    assert_ne!(
        run(&kernel(tiles(), compute(9))),
        want(),
        "mutant: the scale"
    );
}

#[test]
fn every_element_is_read_before_any_is_written() {
    // a tile shifted one element along its own destination: a loop that wrote as it read would smear element 0
    let tiles = vec![
        tile("share", MemorySpace::Shared, 4, 2),
        tile("from", MemorySpace::Shared, 3, 2),
        tile("to", MemorySpace::Shared, 3, 2),
    ];
    let cut = |dst, origin| Stmt::TileBind {
        tile: dst,
        from: TileFrom::Alloc { alloc: 0, origin },
    };
    let mid = vec![
        cut(1, tid()),
        cut(2, add(tid(), c(2))),
        map(2, &[1], ScalarExpr::Input(0)),
    ];
    let want: Vec<i32> = (0..2).flat_map(|t| [t, t, t + 2, t + 4]).collect();
    assert_eq!(run(&kernel(tiles, mid)), want);
}

#[test]
fn another_shape_and_a_missing_operand_are_refused() {
    let refused = |mid| match check_kernel(&kernel(tiles_and_short(), mid)) {
        Err(KernelError::TileValue(e)) => e,
        other => panic!("not refused for its tile value: {other:?}"),
    };
    let shape = refused(vec![map(1, &[2], ScalarExpr::Input(0))]);
    assert_eq!(shape, TileValueError::Shape { tile: 2 });
    let operand = refused(vec![map(1, &[0], ScalarExpr::Input(1))]);
    assert_eq!(operand, TileValueError::NoSuchOperand { input: 1 });
}

fn tiles_and_short() -> Vec<TileDecl> {
    let mut t = tiles();
    t.push(tile("short", MemorySpace::Private, 3, 1));
    t
}

#[test]
fn an_unwritten_fragment_traps_when_it_is_read() {
    let k = kernel(tiles(), vec![map(0, &[1], ScalarExpr::Input(0))]);
    assert_eq!(check_kernel(&k), Ok(()));
    let out = TypedBuffer::new(I32, vec![8], vec![1], vec![0; 32]);
    assert!(run_launch(&k, &mut [KernelArg::Buffer(out)]).is_err());
}
