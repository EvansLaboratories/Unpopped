// SPDX-License-Identifier: MIT OR Apache-2.0
//! A block-level program over a rank-2 tile (ROADMAP U65 option B, slice 1): row and column indices, and a reduction along one
//! axis. The lowered kernel on the launch oracle must equal the array interpreter bit for bit, and both must equal a value computed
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

const SHAPES: [(u32, u32, u32); 6] = [
    (4, 2, 4),
    (4, 4, 4),
    (8, 3, 8),
    (2, 5, 4),
    (1, 2, 7),
    (4, 8, 2),
];

fn data(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| [1.0e8f32, 1.0, -1.0e8, 0.1, 3.25, -7.5, 0.3][i % 7] + i as f32 * 0.01)
        .collect()
}

fn sequential(op: TileReduce, line: impl Iterator<Item = f32>) -> f32 {
    let mut it = line;
    let first = it.next().expect("a line");
    it.fold(first, |a, v| match op {
        TileReduce::Sum => a + v,
        TileReduce::Prod => a * v,
        TileReduce::Max => {
            if a.is_nan() || v.is_nan() {
                if a.is_nan() { a } else { v }
            } else if a >= v {
                a
            } else {
                v
            }
        }
        TileReduce::Min => {
            if a.is_nan() || v.is_nan() {
                if a.is_nan() { a } else { v }
            } else if a <= v {
                a
            } else {
                v
            }
        }
    })
}

#[test]
fn a_row_reduction_folds_each_row_left_to_right_and_broadcasts_along_it() {
    for op in [
        TileReduce::Sum,
        TileReduce::Max,
        TileReduce::Min,
        TileReduce::Prod,
    ] {
        for (block, rows, cols) in SHAPES {
            let (r, c) = (rows as usize, cols as usize);
            let x = data(2 * r * c);
            let got = run_both(
                &map_program(block, rows, cols, |v| X::RowReduce(op, b(v))),
                2,
                &x,
            );
            for blk in 0..2 {
                for i in 0..r {
                    let base = blk * r * c + i * c;
                    let want = sequential(op, x[base..base + c].iter().copied());
                    for j in 0..c {
                        assert_eq!(
                            got[base + j].to_bits(),
                            want.to_bits(),
                            "{op:?} {block}x{rows}x{cols} row {i} col {j}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn a_column_reduction_folds_each_column_top_to_bottom_and_broadcasts_down_it() {
    for op in [
        TileReduce::Sum,
        TileReduce::Max,
        TileReduce::Min,
        TileReduce::Prod,
    ] {
        for (block, rows, cols) in SHAPES {
            let (r, c) = (rows as usize, cols as usize);
            let x = data(r * c);
            let got = run_both(
                &map_program(block, rows, cols, |v| X::ColReduce(op, b(v))),
                1,
                &x,
            );
            for j in 0..c {
                let want = sequential(op, (0..r).map(|i| x[i * c + j]));
                for i in 0..r {
                    assert_eq!(
                        got[i * c + j].to_bits(),
                        want.to_bits(),
                        "{op:?} {block}x{rows}x{cols} col {j} row {i}"
                    );
                }
            }
        }
    }
}

#[test]
fn the_axis_decides_the_answer_and_the_order_shows_in_the_data() {
    // control: a row sum and a column sum differ, and the sequential order differs from the reverse, so a wrong axis or a wrong
    // direction cannot pass
    let (block, rows, cols) = (4, 4, 4);
    let x = data(16);
    let row = run_both(
        &map_program(block, rows, cols, |v| X::RowReduce(TileReduce::Sum, b(v))),
        1,
        &x,
    );
    let col = run_both(
        &map_program(block, rows, cols, |v| X::ColReduce(TileReduce::Sum, b(v))),
        1,
        &x,
    );
    assert_ne!(row, col, "control: the two axes give different tiles");
    let reversed: f32 = x[0..4].iter().rev().fold(0.0, |a, v| a + v);
    let forward: f32 = x[0..4].iter().fold(0.0, |a, v| a + v);
    assert_ne!(
        reversed.to_bits(),
        forward.to_bits(),
        "control: the data shows the direction"
    );
}

#[test]
fn row_and_col_index_a_transposed_store() {
    // out[col * rows + row] = x[row * cols + col]: a transpose of a tile through its stored offsets (no transpose operator)
    let (block, rows, cols) = (4u32, 3u32, 4u32);
    let tile = rows * cols;
    let mut p = map_program(block, rows, cols, |v| v);
    let moved = X::Add(b(X::Mul(b(X::Col), b(X::ConstU(rows)))), b(X::Row));
    p.body[2] = TileStmt::Store {
        buffer: 1,
        offsets: moved,
        value: X::Var(1),
        mask: None,
    };
    let x: Vec<f32> = (0..tile).map(|i| i as f32 + 0.5).collect();
    let got = run_both(&p, 1, &x);
    for r in 0..rows as usize {
        for c in 0..cols as usize {
            assert_eq!(
                got[c * rows as usize + r],
                x[r * cols as usize + c],
                "({r}, {c})"
            );
        }
    }
}

#[test]
fn a_shape_that_does_not_divide_and_a_non_f32_axis_reduction_are_refused_with_controls() {
    let ok = map_program(4, 2, 4, |v| X::RowReduce(TileReduce::Sum, b(v)));
    assert_eq!(check_tile_program(&ok), Ok(()));
    for cols in [0u32, 3, 5] {
        let p = ok.clone().with_cols(cols);
        assert!(
            matches!(check_tile_program(&p), Err(TileError::Malformed(m)) if m.contains("column count")),
            "cols {cols}"
        );
    }
    for red in [X::RowReduce as fn(TileReduce, Box<X>) -> X, X::ColReduce] {
        let mut p = ok.clone();
        p.body[1] = TileStmt::Let(1, red(TileReduce::Sum, b(X::Arange)));
        assert!(
            matches!(check_tile_program(&p), Err(TileError::Malformed(m)) if m.contains("not `f32`")),
            "a `u32` tile"
        );
    }
}

#[test]
fn an_axis_max_and_min_follow_the_nan_and_tie_rule_in_the_stated_direction() {
    // one row of 4: a NaN in the middle wins; and a +0.0 / -0.0 tie keeps the earlier element (left to right)
    let nan = [1.0f32, f32::NAN, 3.0, 2.0];
    let zeros_front = [0.0f32, -0.0, -0.0, -0.0];
    let zeros_back = [-0.0f32, -0.0, -0.0, 0.0];
    for op in [TileReduce::Max, TileReduce::Min] {
        let p = map_program(4, 1, 4, |v| X::RowReduce(op, b(v)));
        assert!(
            run_both(&p, 1, &nan).iter().all(|v| v.is_nan()),
            "{op:?}: NaN wins"
        );
        assert!(
            run_both(&p, 1, &zeros_front)
                .iter()
                .all(|v| v.to_bits() == 0.0f32.to_bits()),
            "{op:?}: earlier +0.0 kept"
        );
        assert!(
            run_both(&p, 1, &zeros_back)
                .iter()
                .all(|v| v.to_bits() == (-0.0f32).to_bits()),
            "{op:?}: earlier -0.0 kept"
        );
        // the same data down a column of 4 rows
        let q = map_program(4, 4, 1, |v| X::ColReduce(op, b(v)));
        assert!(
            run_both(&q, 1, &zeros_back)
                .iter()
                .all(|v| v.to_bits() == (-0.0f32).to_bits()),
            "{op:?}: column, earlier kept"
        );
    }
}
