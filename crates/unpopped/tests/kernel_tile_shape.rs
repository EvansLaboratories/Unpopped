// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::TileShape` (Triton union row 2): the checker and the oracle, one lane with a 2 x 4 source.

use unpopped::exec::{AllocDecl, LaunchShape};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, Param, Place, Stmt, TileShapeOp, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, I32};

fn tile(rows: u32, cols: u32, elem: ElementKind) -> AllocDecl {
    AllocDecl::tile("t", elem, rows, cols)
}

fn int(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, I32)
}

/// Load tiles 0 (2 x 4, `0..8`) and 1 (2 x 4, `8..16`), run `op` into tile 2 of `shape`, and store it to the output.
fn kernel(shape: (u32, u32), op: TileShapeOp) -> KernelFn {
    let load = |d, at: i128| Stmt::TileLoad {
        d,
        src: Place::Logical {
            buffer: 0,
            coords: vec![int(at)],
        },
        elements_per_row: int(4),
        origin: [int(0), int(0)],
        transpose: false,
    };
    let store = Stmt::TileStore {
        a: 2,
        dst: Place::Logical {
            buffer: 1,
            coords: vec![int(0)],
        },
        elements_per_row: int(i128::from(shape.1)),
        origin: [int(0), int(0)],
        transpose: false,
    };
    let body = vec![load(0, 0), load(1, 8), Stmt::TileShape { d: 2, op }, store];
    let params = vec![
        Param::buffer("in", I32, BufferRole::Read, Some(1)),
        Param::buffer("out", I32, BufferRole::Write, Some(1)),
    ];
    let mut k = KernelFn::new("k", I32, params, vec![], Block(body))
        .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    k.allocs = vec![
        tile(2, 4, I32),
        tile(2, 4, I32),
        tile(shape.0, shape.1, I32),
    ];
    k
}

fn run(shape: (u32, u32), op: TileShapeOp) -> Vec<i32> {
    let k = kernel(shape, op);
    assert_eq!(check_kernel(&k), Ok(()));
    let mut args = buffers(shape);
    run_launch(&k, &mut args).expect("runs");
    read(&args[1])
}

/// The source `0..16` and a zeroed output of the elements of `shape`.
fn buffers(shape: (u32, u32)) -> Vec<KernelArg> {
    let len = i64::from(shape.0 * shape.1);
    let input: Vec<u8> = (0..16_i32).flat_map(i32::to_le_bytes).collect();
    vec![
        KernelArg::Buffer(TypedBuffer::new(I32, vec![16], vec![1], input)),
        KernelArg::Buffer(TypedBuffer::new(
            I32,
            vec![len],
            vec![1],
            vec![0; len as usize * 4],
        )),
    ]
}

fn read(out: &KernelArg) -> Vec<i32> {
    let KernelArg::Buffer(b) = out else {
        unreachable!("a buffer")
    };
    let four = |c: &[u8]| i32::from_le_bytes(c.try_into().unwrap());
    b.bytes.chunks(4).map(four).collect()
}

#[test]
fn a_slice_takes_the_block_at_its_origin() {
    let op = TileShapeOp::Slice {
        a: 0,
        origin: [1, 1],
    };
    assert_eq!(run((1, 3), op), [5, 6, 7]);
}

#[test]
fn a_concat_puts_the_second_part_after_the_first_on_either_axis() {
    let rows = TileShapeOp::Concat {
        a: 0,
        b: 1,
        axis: 0,
    };
    assert_eq!(run((4, 4), rows), (0..16).collect::<Vec<_>>());
    let cols = TileShapeOp::Concat {
        a: 0,
        b: 1,
        axis: 1,
    };
    assert_eq!(
        run((2, 8), cols),
        [0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15]
    );
}

#[test]
fn an_interleave_alternates_on_either_axis() {
    let rows = TileShapeOp::Interleave {
        a: 0,
        b: 1,
        axis: 0,
    };
    assert_eq!(
        run((4, 4), rows),
        [0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15]
    );
    let cols = TileShapeOp::Interleave {
        a: 0,
        b: 1,
        axis: 1,
    };
    assert_eq!(
        run((2, 8), cols),
        [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15]
    );
}

#[test]
fn a_flip_reverses_one_axis_and_a_reshape_keeps_the_row_major_order() {
    let rows = TileShapeOp::Flip { a: 0, axis: 0 };
    assert_eq!(run((2, 4), rows), [4, 5, 6, 7, 0, 1, 2, 3]);
    let cols = TileShapeOp::Flip { a: 0, axis: 1 };
    assert_eq!(run((2, 4), cols), [3, 2, 1, 0, 7, 6, 5, 4]);
    assert_eq!(
        run((8, 1), TileShapeOp::Reshape { a: 1 }),
        (8..16).collect::<Vec<_>>()
    );
}

#[test]
fn an_arange_counts_in_row_major_order_and_wraps() {
    let op = TileShapeOp::Arange {
        start: int(i128::from(i32::MAX - 1)),
        step: int(1),
    };
    assert_eq!(
        run((2, 2), op),
        [i32::MAX - 1, i32::MAX, i32::MIN, i32::MIN + 1]
    );
}

#[test]
fn a_source_may_be_the_tile_written() {
    let mut k = kernel((2, 4), TileShapeOp::Flip { a: 2, axis: 1 });
    let copy = Stmt::TileShape {
        d: 2,
        op: TileShapeOp::Reshape { a: 0 },
    };
    k.body.0.insert(2, copy);
    assert_eq!(check_kernel(&k), Ok(()));
}

#[test]
fn shapes_types_and_axes_are_checked() {
    let refused = |shape, op: TileShapeOp| {
        let r = check_kernel(&kernel(shape, op.clone()));
        assert!(matches!(r, Err(KernelError::Tile { .. })), "{op:?} {r:?}");
    };
    refused(
        (2, 2),
        TileShapeOp::Slice {
            a: 0,
            origin: [1, 0],
        },
    );
    refused(
        (4, 4),
        TileShapeOp::Concat {
            a: 0,
            b: 1,
            axis: 1,
        },
    );
    refused(
        (4, 4),
        TileShapeOp::Concat {
            a: 0,
            b: 1,
            axis: 2,
        },
    );
    refused(
        (2, 4),
        TileShapeOp::Interleave {
            a: 0,
            b: 1,
            axis: 0,
        },
    );
    refused((4, 2), TileShapeOp::Flip { a: 0, axis: 0 });
    refused((3, 3), TileShapeOp::Reshape { a: 0 });
    let mut floats = kernel((2, 4), TileShapeOp::Reshape { a: 0 });
    floats.allocs[2] = tile(2, 4, ElementKind::F32);
    assert!(check_kernel(&floats).is_err(), "another element type");
}

/// Tile 0 is `0..8` as 2 x 4; tile 3, of `shape`, holds `positions`; gather along `axis` into tile 2.
fn gather(shape: (u32, u32), positions: ScalarExpr, step: i128, axis: u8) -> KernelFn {
    let op = TileShapeOp::Gather {
        a: 0,
        index: 3,
        axis,
    };
    let mut k = kernel(shape, op);
    k.allocs.push(tile(shape.0, shape.1, I32));
    let fill = Stmt::TileShape {
        d: 3,
        op: TileShapeOp::Arange {
            start: positions,
            step: int(step),
        },
    };
    k.body.0.insert(2, fill);
    k
}

fn gathered(shape: (u32, u32), start: i128, step: i128, axis: u8) -> Result<Vec<i32>, KernelTrap> {
    let k = gather(shape, int(start), step, axis);
    assert_eq!(check_kernel(&k), Ok(()));
    let mut args = buffers(shape);
    run_launch(&k, &mut args)?;
    Ok(read(&args[1]))
}

#[test]
fn a_gather_picks_along_either_axis() {
    // positions 3, 2, 1, 0 in the only row: each row of the source is picked in reverse
    assert_eq!(
        gathered((1, 4), 3, -1, 0).ok(),
        None,
        "a position past two rows"
    );
    assert_eq!(gathered((2, 2), 3, -1, 1), Ok(vec![3, 2, 5, 4]));
    assert_eq!(gathered((1, 4), 1, 0, 0), Ok(vec![4, 5, 6, 7]));
}

#[test]
fn a_gather_position_outside_the_source_traps() {
    for start in [-1, 4] {
        let got = gathered((2, 2), start, 0, 1);
        assert_eq!(
            got,
            Err(KernelTrap::AllocOutOfBounds { alloc: 0 }),
            "{start}"
        );
    }
}

#[test]
fn a_gather_index_and_shapes_are_checked() {
    let refused = |k: KernelFn| {
        let r = check_kernel(&k);
        assert!(matches!(r, Err(KernelError::Tile { .. })), "{r:?}");
    };
    refused(gather((2, 2), int(0), 0, 2));
    refused(gather((3, 2), int(0), 0, 1));
    let mut other = gather((2, 2), int(0), 0, 1);
    other.allocs[3] = tile(2, 3, I32);
    refused(other);
}
