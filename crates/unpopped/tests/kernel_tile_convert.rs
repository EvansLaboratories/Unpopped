// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::TileConvert` (ROADMAP U106): a tile moves into another tile's layout with every element at the same index; the
//! checker's refusals, each beside the accepted kernel; and the unwritten source.

use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    BarrierKind, Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, Stmt,
    check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{F32, U32};

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn at(buffer: u32, i: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![i],
    }
}

fn tile(rows: u32, cols: u32) -> AllocDecl {
    AllocDecl::tile("t", F32, rows, cols)
}

fn load() -> Stmt {
    Stmt::TileLoad {
        d: 1,
        src: at(0, u(0)),
        elements_per_row: u(3),
        origin: [u(0), u(0)],
        transpose: false,
    }
}

fn store() -> Stmt {
    Stmt::TileStore {
        a: 2,
        dst: at(1, u(0)),
        elements_per_row: u(3),
        origin: [u(0), u(0)],
        transpose: false,
    }
}

/// Allocations: 0 is `Shared`, 1 and 2 are the tiles given.
fn kernel(from: AllocDecl, to: AllocDecl, body: Vec<Stmt>) -> KernelFn {
    let allocs = vec![
        AllocDecl::new("s", MemorySpace::Shared, F32, Extent::Static(32)),
        from,
        to,
    ];
    let mut stmts = body;
    stmts.push(Stmt::Barrier {
        scope: Scope::Block,
        kind: BarrierKind::Full,
    });
    KernelFn::new(
        "convert",
        F32,
        vec![
            Param::buffer("in", F32, BufferRole::Read, Some(1)),
            Param::buffer("out", F32, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(F32)],
        Block(stmts),
    )
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
    .with_allocs(allocs)
}

const CONVERT: Stmt = Stmt::TileConvert { d: 2, a: 1 };

fn run(k: &KernelFn) -> Result<Vec<f32>, KernelTrap> {
    let input: Vec<f32> = (1..=6u8).map(f32::from).collect();
    let mut bufs = [
        KernelArg::Buffer(TypedBuffer::from_f32(&[6], &input)),
        KernelArg::Buffer(TypedBuffer::from_f32(&[6], &[0.0; 6])),
    ];
    run_launch(k, &mut bufs)?;
    let KernelArg::Buffer(out) = &bufs[1] else {
        unreachable!("the second argument is a buffer")
    };
    Ok(out
        .bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

#[test]
fn every_element_arrives_at_its_own_index() {
    let k = kernel(tile(2, 3), tile(2, 3), vec![load(), CONVERT, store()]);
    assert_eq!(check_kernel(&k), Ok(()));
    assert_eq!(run(&k).unwrap(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}

#[test]
fn the_tiles_agree_in_shape_type_and_holder() {
    let refused = |from, to| {
        let got = check_kernel(&kernel(from, to, vec![CONVERT]));
        assert!(matches!(got, Err(KernelError::Tile { .. })), "{got:?}");
    };
    refused(tile(2, 3), tile(3, 2));
    refused(tile(2, 3), AllocDecl::tile("t", U32, 2, 3));
    refused(tile(2, 3), AllocDecl::workgroup_tile("t", F32, 2, 3));
    // not a tile at all
    let not_a_tile = kernel(
        tile(2, 3),
        tile(2, 3),
        vec![Stmt::TileConvert { d: 0, a: 1 }],
    );
    assert!(check_kernel(&not_a_tile).is_err());
    // control: two workgroup tiles are accepted
    let wg = || AllocDecl::workgroup_tile("t", F32, 2, 3);
    assert_eq!(check_kernel(&kernel(wg(), wg(), vec![CONVERT])), Ok(()));
}

#[test]
fn an_unwritten_source_traps() {
    let k = kernel(tile(2, 3), tile(2, 3), vec![CONVERT, store()]);
    assert!(run(&k).is_err());
}
