// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A layout conversion (ThunderKittens `swap_layout`, `convert`, `transpose`) is a copy between two tiles of different
//! layout**, with no statement of its own: a `Shared` tile's layout is the map from its logical index to storage, so
//! storing logical element `i` of one tile into logical element `i` of a tile with the transposed layout puts the data in
//! transposed order, and reading the other tile at its own logical indices returns the same values. The test stores a 4x4
//! tile through a transposing layout and reads the storage order back through `AllocRaw`; the control is the plain layout,
//! whose storage order is the logical order.

use unpopped::exec::{AllocDecl, AllocLayout, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    BarrierKind, Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{I32, U32};

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}
fn buf(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![tid()],
    }
}

/// 16 threads: `tile[t] = in[t]` (logical), barrier, then `out[t]` = the storage word `t` of the tile, read raw.
fn storage_order(layout: Option<&str>) -> Vec<u32> {
    let mut decl = AllocDecl::new("tile", MemorySpace::Shared, U32, Extent::Static(16));
    if let Some(text) = layout {
        let l: AllocLayout = text.parse().expect("layout");
        decl = decl.with_layout(l);
    }
    let four = ScalarExpr::ConstInt(4, U32);
    let body = vec![
        Stmt::Load {
            local: 0,
            place: buf(0),
        },
        Stmt::Store {
            place: Place::Alloc {
                alloc: 0,
                index: tid(),
            },
            value: ScalarExpr::Local(0),
        },
        Stmt::Barrier {
            scope: Scope::Block,
            kind: BarrierKind::Full,
        },
        Stmt::Load {
            local: 1,
            place: Place::AllocRaw {
                alloc: 0,
                byte_offset: ScalarExpr::Mul(Box::new(tid()), Box::new(four)),
                elem: U32,
            },
        },
        Stmt::Store {
            place: buf(1),
            value: ScalarExpr::Local(1),
        },
    ];
    let k = KernelFn::new(
        "convert",
        I32,
        vec![
            Param::buffer("in", U32, BufferRole::Read, Some(1)),
            Param::buffer("out", U32, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(U32), LocalDecl::scalar(U32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([16, 1, 1], [1, 1, 1]))
    .with_allocs(vec![decl]);
    assert_eq!(check_kernel(&k), Ok(()));
    let words: Vec<u8> = (0..16u32).flat_map(|v| (100 + v).to_le_bytes()).collect();
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::new(U32, vec![16], vec![1], words)),
        KernelArg::Buffer(TypedBuffer::new(U32, vec![16], vec![1], vec![0; 64])),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(b) = &args[1] else {
        unreachable!("a buffer")
    };
    b.bytes
        .chunks(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

#[test]
fn a_transposing_layout_converts_a_tile_with_a_plain_copy() {
    // control: the plain layout keeps storage order equal to logical order
    let plain: Vec<u32> = (0..16).map(|v| 100 + v).collect();
    assert_eq!(storage_order(None), plain);
    // the transposing layout (4,4):(4,1) stores logical (row r, col c) at offset 4c + r
    let want: Vec<u32> = (0..16).map(|o| 100 + (o % 4) * 4 + o / 4).collect();
    assert_eq!(storage_order(Some("(4,4):(4,1)")), want);
    assert_ne!(want, plain);
}

/// A `Shared` tile of 16 words.
fn tile(name: &str) -> AllocDecl {
    AllocDecl::new(name, MemorySpace::Shared, U32, Extent::Static(16))
}

/// Element `tid` of allocation `alloc`, at its logical index.
fn at(alloc: u32) -> Place {
    Place::Alloc {
        alloc,
        index: tid(),
    }
}

/// Storage word `tid` of allocation `alloc`, read raw.
fn raw(alloc: u32) -> Place {
    Place::AllocRaw {
        alloc,
        byte_offset: ScalarExpr::Mul(Box::new(tid()), Box::new(ScalarExpr::ConstInt(4, U32))),
        elem: U32,
    }
}

/// Output word `tid + base`.
fn out(base: i128) -> Place {
    Place::Logical {
        buffer: 1,
        coords: vec![ScalarExpr::Add(
            Box::new(tid()),
            Box::new(ScalarExpr::ConstInt(base, U32)),
        )],
    }
}

fn barrier() -> Stmt {
    Stmt::Barrier {
        scope: Scope::Block,
        kind: BarrierKind::Full,
    }
}

/// `to[tid] = from[tid]` through `local`, then a barrier.
fn copy_pair(local: u32, from: u32, to: u32) -> Vec<Stmt> {
    vec![
        Stmt::Load {
            local,
            place: at(from),
        },
        Stmt::Store {
            place: at(to),
            value: ScalarExpr::Local(local),
        },
        barrier(),
    ]
}

/// Tile 0 (plain) takes `in`; tile 1 (transposing) takes tile 0; tile 2 (plain) takes tile 1. Output words `0..16`: tile 1
/// read at its logical indices; `16..32`: its storage words read raw; `32..48`: tile 2's storage words read raw.
fn convert_and_back_body() -> Vec<Stmt> {
    let mut body = vec![
        Stmt::Load {
            local: 0,
            place: buf(0),
        },
        Stmt::Store {
            place: at(0),
            value: ScalarExpr::Local(0),
        },
        barrier(),
    ];
    body.extend(copy_pair(1, 0, 1));
    body.extend(copy_pair(2, 1, 2));
    for (local, place, base) in [(3, at(1), 0), (4, raw(1), 16), (5, raw(2), 32)] {
        body.push(Stmt::Load { local, place });
        body.push(Stmt::Store {
            place: out(base),
            value: ScalarExpr::Local(local),
        });
    }
    body
}

/// 16 threads convert a tile as a copy pair, into a tile with the transposing layout `(4,4):(4,1)` and back to a plain one.
fn convert_and_back() -> Vec<u32> {
    let transposing: AllocLayout = "(4,4):(4,1)".parse().expect("layout");
    let allocs = vec![tile("t0"), tile("t1").with_layout(transposing), tile("t2")];
    let k = KernelFn::new(
        "convert_and_back",
        I32,
        vec![
            Param::buffer("in", U32, BufferRole::Read, Some(1)),
            Param::buffer("out", U32, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(U32); 6],
        Block(convert_and_back_body()),
    )
    .with_launch(LaunchShape::new([16, 1, 1], [1, 1, 1]))
    .with_allocs(allocs);
    assert_eq!(check_kernel(&k), Ok(()));
    let words: Vec<u8> = (0..16u32).flat_map(|v| (100 + v).to_le_bytes()).collect();
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::new(U32, vec![16], vec![1], words)),
        KernelArg::Buffer(TypedBuffer::new(U32, vec![48], vec![1], vec![0; 192])),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(b) = &args[1] else {
        unreachable!("a buffer")
    };
    b.bytes
        .chunks(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

#[test]
fn a_tile_copied_into_a_transposing_layout_and_back_is_converted_and_restored() {
    let logical: Vec<u32> = (0..16).map(|v| 100 + v).collect();
    let transposed: Vec<u32> = (0..16).map(|o| 100 + (o % 4) * 4 + o / 4).collect();
    let got = convert_and_back();
    // the converted tile still reads back as the same logical values
    assert_eq!(got[0..16], logical[..], "tile 1 at its logical indices");
    // its storage order is the transposed one, and it is not the plain one
    assert_eq!(got[16..32], transposed[..], "tile 1 storage words");
    assert_ne!(transposed, logical);
    // converting back to the plain layout restores the plain storage order
    assert_eq!(got[32..48], logical[..], "tile 2 storage words");
}
