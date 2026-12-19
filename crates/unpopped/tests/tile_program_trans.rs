// SPDX-License-Identifier: MIT OR Apache-2.0
//! A transpose of a rank-2 tile (ROADMAP U65 option B, slice 2): one `Shared` array, a `Barrier`, a read at the swapped index, a
//! `Barrier`. The lowered kernel on the launch oracle must equal the array interpreter bit for bit, and both must equal a value computed
//! here from the stated order; each refusal has an accepted control beside it.

use unpopped::kernel::BufferRole;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped::tile_program::TileExpr as X;
use unpopped::tile_program::{
    TileArg, TileError, TileParam, TileProgram, TileReduce, TileStmt, check_tile_program,
    interpret, lower_block_spmd,
};
use unpopped_vocab::ElementKind::F32;

fn b(e: X) -> Box<X> {
    Box::new(e)
}

fn buf(name: &str, role: BufferRole) -> TileParam {
    TileParam::Buffer {
        name: name.into(),
        role,
    }
}

/// `out[flat] = f(x)` over a `[rows, cols]` tile: load the tile, bind it to var 0, store `f(var 0)` at the same flat offsets.
fn map_program(block: u32, rows: u32, cols: u32, f: impl Fn(X) -> X) -> TileProgram {
    let tile = rows * cols;
    let mut p = TileProgram::new(
        "axis",
        vec![buf("x", BufferRole::Read), buf("out", BufferRole::Write)],
        block,
        tile,
    )
    .with_cols(cols);
    let offs = X::Add(b(X::Mul(b(X::ProgramId), b(X::ConstU(tile)))), b(X::Arange));
    p.body = vec![
        TileStmt::Let(
            0,
            X::Load {
                buffer: 0,
                offsets: b(offs.clone()),
                mask: None,
                other: 0.0,
            },
        ),
        TileStmt::Let(1, f(X::Var(0))),
        TileStmt::Store {
            buffer: 1,
            offsets: offs,
            value: X::Var(1),
            mask: None,
        },
    ];
    p
}

/// Both ways over `grid` blocks; the two outputs must be equal bit for bit, and one is returned.
fn run_both(p: &TileProgram, grid: u32, x: &[f32]) -> Vec<f32> {
    assert_eq!(check_tile_program(p), Ok(()));
    let mut targs = vec![
        TileArg::Buffer(x.to_vec()),
        TileArg::Buffer(vec![0.0; x.len()]),
    ];
    interpret(p, grid, &mut targs).unwrap_or_else(|e| panic!("interpret: {e:?}"));
    let mk = |v: &[f32]| {
        let bytes = v.iter().flat_map(|f| f.to_le_bytes()).collect();
        KernelArg::Buffer(TypedBuffer::new(F32, vec![v.len() as i64], vec![1], bytes))
    };
    let mut kargs = vec![mk(x), mk(&vec![0.0; x.len()])];
    let k = lower_block_spmd(p, grid).unwrap_or_else(|e| panic!("lower: {e:?}"));
    run_launch(&k, &mut kargs).unwrap_or_else(|e| panic!("launch: {e:?}"));
    let KernelArg::Buffer(t) = &kargs[1] else {
        panic!("not a buffer")
    };
    let kernel: Vec<f32> = t
        .bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let TileArg::Buffer(interp) = &targs[1] else {
        panic!("not a buffer")
    };
    let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(interp), bits(&kernel), "lowered kernel vs interpreter");
    kernel
}

/// Block size, rows, columns: square, wide, tall, one row, one column, and more than one slot per thread.
const SHAPES: [(u32, u32, u32); 8] = [
    (4, 4, 4),
    (4, 2, 4),
    (4, 4, 2),
    (2, 3, 4),
    (4, 1, 8),
    (4, 8, 1),
    (8, 3, 8),
    (1, 2, 7),
];

fn data(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| [1.0e8f32, 1.0, -1.0e8, 0.1, 3.25, -7.5, 0.3][i % 7] + i as f32 * 0.01)
        .collect()
}

/// The transpose of each block's `rows x cols` tile, written out by hand.
fn expect_trans(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    x.chunks(rows * cols)
        .flat_map(|t| (0..rows * cols).map(move |d| t[(d % rows) * cols + d / rows]))
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

#[test]
fn a_transposed_tile_is_the_transpose_by_hand_on_every_shape() {
    for (block, rows, cols) in SHAPES {
        let x = data(2 * (rows * cols) as usize);
        let p = map_program(block, rows, cols, |v| X::Trans(b(v)));
        let got = run_both(&p, 2, &x);
        let want = expect_trans(&x, rows as usize, cols as usize);
        assert_eq!(bits(&got), bits(&want), "{block} {rows}x{cols}");
        // control: the tile is not its own transpose unless it is symmetric, so the check can tell
        if rows != cols && rows > 1 && cols > 1 {
            assert_ne!(bits(&got), bits(&x), "{block} {rows}x{cols} control");
        }
    }
}

#[test]
fn transposing_twice_is_the_identity() {
    for (block, rows, cols) in SHAPES {
        let x = data((rows * cols) as usize);
        let p = map_program(block, rows, cols, |v| X::Trans(b(X::Trans(b(v)))));
        assert_eq!(
            bits(&run_both(&p, 1, &x)),
            bits(&x),
            "{block} {rows}x{cols}"
        );
    }
}

#[test]
fn a_column_fold_is_a_row_fold_of_the_transpose_in_the_same_order() {
    for (block, rows, cols) in SHAPES {
        let x = data((rows * cols) as usize);
        for op in [TileReduce::Sum, TileReduce::Max, TileReduce::Min] {
            let col = map_program(block, rows, cols, |v| X::ColReduce(op, b(v)));
            let via = map_program(block, rows, cols, |v| {
                X::Trans(b(X::RowReduce(op, b(X::Trans(b(v))))))
            });
            assert_eq!(
                bits(&run_both(&via, 1, &x)),
                bits(&run_both(&col, 1, &x)),
                "{op:?} {block} {rows}x{cols}"
            );
        }
    }
}

#[test]
fn a_transposed_index_tile_gives_the_row_and_column_of_the_transposed_tile() {
    // `Trans(Col)` is the row index of the transposed tile, `Trans(Row)` its column index
    let (block, rows, cols) = (4, 3, 4);
    let x = data((rows * cols) as usize);
    let p = map_program(block, rows, cols, |v| {
        let top_row = X::Lt(b(X::Trans(b(X::Col))), b(X::ConstU(1)));
        X::Where(b(top_row), b(X::Trans(b(v))), b(X::ConstF(-1.0)))
    });
    let got = run_both(&p, 1, &x);
    let t = expect_trans(&x, rows as usize, cols as usize);
    let want: Vec<f32> = t
        .iter()
        .enumerate()
        .map(|(d, v)| if d / rows as usize == 0 { *v } else { -1.0 })
        .collect();
    assert_eq!(bits(&got), bits(&want));
    // control: some elements are kept and some replaced
    assert!(want.contains(&-1.0) && want.iter().any(|v| *v != -1.0));
}

#[test]
fn two_transposes_in_one_expression_do_not_share_an_array() {
    let (block, rows, cols) = (4, 2, 4);
    let x = data((rows * cols) as usize);
    let p = map_program(block, rows, cols, |v| {
        X::Add(
            b(X::Trans(b(v.clone()))),
            b(X::Trans(b(X::Mul(b(v.clone()), b(v))))),
        )
    });
    let got = run_both(&p, 1, &x);
    let sq: Vec<f32> = x.iter().map(|v| v * v).collect();
    let (a, c) = (
        expect_trans(&x, rows as usize, cols as usize),
        expect_trans(&sq, rows as usize, cols as usize),
    );
    let want: Vec<f32> = a.iter().zip(&c).map(|(a, c)| a + c).collect();
    assert_eq!(bits(&got), bits(&want));
}

#[test]
fn a_u32_tile_transposes_as_an_f32_tile_does() {
    // store `Trans(Arange)` converted by comparison: the offsets of a store are a transposed index tile
    let (block, rows, cols) = (4, 2, 4);
    let tile = rows * cols;
    let mut p = TileProgram::new(
        "u32trans",
        vec![buf("x", BufferRole::Read), buf("out", BufferRole::Write)],
        block,
        tile,
    )
    .with_cols(cols);
    // out[Trans(Arange)... ] is an index permutation: write x[e] to out at the transposed position of e
    let pos = X::Trans(b(X::Add(
        b(X::Mul(b(X::Row), b(X::ConstU(1)))),
        b(X::Mul(b(X::Col), b(X::ConstU(rows)))),
    )));
    p.body = vec![
        TileStmt::Let(
            0,
            X::Load {
                buffer: 0,
                offsets: b(X::Arange),
                mask: None,
                other: 0.0,
            },
        ),
        TileStmt::Store {
            buffer: 1,
            offsets: X::Arange,
            value: X::Trans(b(X::Var(0))),
            mask: Some(X::Lt(b(pos), b(X::ConstU(tile)))),
        },
    ];
    let x = data(tile as usize);
    let got = run_both(&p, 1, &x);
    assert_eq!(
        bits(&got),
        bits(&expect_trans(&x, rows as usize, cols as usize))
    );
}

#[test]
fn refusals_have_an_accepted_control_beside_each() {
    let ok = |f: &dyn Fn(X) -> X, rows, cols| check_tile_program(&map_program(4, rows, cols, f));
    // dot is still declined by name
    assert!(matches!(
        ok(&|v| X::Dot(b(v.clone()), b(v)), 2, 4),
        Err(TileError::Declined(m)) if m.starts_with("dot")
    ));
    // a predicate tile cannot be transposed; the same program on a value tile is accepted
    let pred = |v: X| X::Lt(b(v), b(X::ConstF(0.0)));
    let on_pred = |v: X| X::Where(b(X::Trans(b(pred(v.clone())))), b(v.clone()), b(v));
    assert!(matches!(ok(&on_pred, 2, 4), Err(TileError::Malformed(m)) if m.contains("predicate")));
    assert_eq!(ok(&|v| X::Trans(b(v)), 2, 4), Ok(()));
    // a tile and its transpose meet only when they have one shape: refused when 2x4, accepted when 4x4
    let meet = |v: X| X::Add(b(v.clone()), b(X::Trans(b(v))));
    assert!(matches!(ok(&meet, 2, 4), Err(TileError::Malformed(m)) if m.contains("shapes")));
    assert_eq!(ok(&meet, 4, 4), Ok(()));
    // a stored value of another shape than its offsets is refused too
    let (rows, cols) = (2u32, 4u32);
    let mut p = map_program(4, rows, cols, |v| X::Trans(b(v)));
    p.body[2] = TileStmt::Store {
        buffer: 1,
        offsets: X::Row,
        value: X::Var(1),
        mask: None,
    };
    assert!(matches!(check_tile_program(&p), Err(TileError::Malformed(m)) if m.contains("shapes")));
}

#[test]
fn the_lowered_transpose_is_one_array_and_two_barriers() {
    use unpopped::kernel::Stmt;
    let p = map_program(4, 2, 4, |v| X::Trans(b(v)));
    let k = lower_block_spmd(&p, 1).unwrap();
    assert_eq!(k.allocs.len(), 1, "one array");
    let barriers = k
        .body
        .0
        .iter()
        .filter(|s| matches!(s, Stmt::Barrier { .. }))
        .count();
    assert_eq!(
        barriers, 2,
        "a barrier after the write phase and one after the read phase"
    );
}
