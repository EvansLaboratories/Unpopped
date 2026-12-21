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
