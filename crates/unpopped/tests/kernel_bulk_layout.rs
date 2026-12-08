// SPDX-License-Identifier: MIT OR Apache-2.0
//! `CopyBulk` and `CopyUnpack` into a `Shared` array that carries a layout: element `i` of the copy lands at logical element
//! `start + i` of the destination, wherever the layout puts it. The start is not 0, because a layout leaves element 0 in place.

use unpopped::exec::{AllocDecl, AllocLayout, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, F4E2M1, U8, U32, U64};

fn u(v: u32) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn alloc(alloc: u32, i: u32) -> Place {
    Place::Alloc { alloc, index: u(i) }
}

fn buf(buffer: u32, i: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![u(i)],
    }
}

/// Logical elements `start..start + n` of the tile, to `out`.
fn read_back(start: u32, n: u32) -> Vec<Stmt> {
    let mut body = Vec::new();
    for i in 0..n {
        body.push(Stmt::Load {
            local: i,
            place: alloc(1, start + i),
        });
        body.push(Stmt::Store {
            place: buf(1, i),
            value: ScalarExpr::Local(i),
        });
    }
    body
}

/// One thread: arm the barrier, run `copy` (it completes `bytes` bytes), wait, then store logical elements
/// `start..start + n` of the tile to `out`.
fn kernel(
    src: ElementKind,
    tile: ElementKind,
    layout: &str,
    copy: Stmt,
    bytes: u32,
    (start, n): (u32, u32),
) -> KernelFn {
    let mut body = vec![
        Stmt::MbarInit {
            bar: alloc(0, 0),
            count: u(1),
        },
        Stmt::MbarArrive {
            bar: alloc(0, 0),
            tx: Some(u(bytes)),
        },
        copy,
        Stmt::MbarWait {
            bar: alloc(0, 0),
            parity: u(0),
        },
    ];
    body.extend(read_back(start, n));
    let layout: AllocLayout = layout.parse().expect("a layout");
    let size = u32::try_from(layout.layout.size()).expect("a size");
    KernelFn::new(
        "bulk_layout",
        U32,
        vec![
            Param::buffer("in", src, BufferRole::Read, Some(1)),
            Param::buffer("out", tile, BufferRole::Write, Some(1)),
        ],
        (0..n).map(|_| LocalDecl::scalar(tile)).collect(),
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
    .with_allocs(vec![
        AllocDecl::new("bar", MemorySpace::Shared, U64, Extent::Static(1)),
        AllocDecl::new("tile", MemorySpace::Shared, tile, Extent::Static(size)).with_layout(layout),
    ])
}

fn run(k: &KernelFn, src: TypedBuffer, out: TypedBuffer) -> Vec<u8> {
    assert_eq!(check_kernel(k), Ok(()));
    let mut args = [KernelArg::Buffer(src), KernelArg::Buffer(out)];
    run_launch(k, &mut args).unwrap_or_else(|e| panic!("{e:?}"));
    let KernelArg::Buffer(b) = &args[1] else {
        unreachable!("a buffer")
    };
    b.bytes.clone()
}

#[test]
fn a_bulk_copy_lands_at_the_logical_elements_it_names() {
    let copy = Stmt::CopyBulk {
        dst: alloc(1, 4),
        src: buf(0, 0),
        elems: 4,
        bar: alloc(0, 0),
    };
    let k = kernel(U32, U32, "(2,4):(4,1)", copy, 16, (4, 4));
    let words: Vec<u8> = [11u32, 22, 33, 44]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let src = TypedBuffer::new(U32, vec![4], vec![1], words.clone());
    let out = TypedBuffer::new(U32, vec![4], vec![1], vec![0; 16]);
    assert_eq!(run(&k, src, out), words);
}

#[test]
fn a_tile_fill_lands_at_the_logical_bytes_it_names() {
    let copy = Stmt::CopyUnpack {
        dst: alloc(1, 16),
        src: buf(0, 0),
        groups: 1,
        bar: alloc(0, 0),
    };
    let k = kernel(F4E2M1, U8, "(2,32):(32,1)", copy, 16, (16, 16));
    // 16 four-bit elements 0..=15, the even one in the low nibble
    let packed: Vec<u8> = (0..8u8).map(|j| (2 * j) | ((2 * j + 1) << 4)).collect();
    let src = TypedBuffer::new(F4E2M1, vec![16], vec![1], packed.clone());
    let out = TypedBuffer::new(U8, vec![16], vec![1], vec![0; 16]);
    // one 16-byte slot: the 8 data bytes, then 8 bytes of zero padding
    let mut want = packed;
    want.resize(16, 0);
    assert_eq!(run(&k, src, out), want);
}
