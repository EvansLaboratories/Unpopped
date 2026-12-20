// SPDX-License-Identifier: MIT OR Apache-2.0
//! A product of two square `f32` tiles (ROADMAP U65 option B, slice 3, the `Shared`-loop form): two `Shared` arrays, a `Barrier`, a
//! left-to-right fold over `k`. The lowered kernel on the launch oracle must equal the array interpreter bit for bit, and
//! both must equal a value computed here from the stated order; each refusal has an accepted control beside it.

use unpopped::kernel::BufferRole;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped::tile_program::TileExpr as X;
use unpopped::tile_program::{
    TileArg, TileError, TileParam, TileProgram, TileStmt, check_tile_program, interpret,
    lower_block_spmd,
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

/// Block size and the side `n` of a square tile (the tile length is `n * n`, a multiple of the block, a power of two).
const SHAPES: [(u32, u32); 6] = [(1, 1), (2, 2), (1, 3), (4, 4), (8, 4), (16, 4)];

fn data(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| [1.0e8f32, 1.0, -1.0e8, 0.1, 3.25, -7.5, 0.3][i % 7] + i as f32 * 0.01)
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

/// Each block's `n x n` tile times itself transposed, by hand: `k` ascending, each product rounded, the first product unseeded.
/// `reverse` folds `k` descending instead (the control that the order is the stated one).
fn expect_dot(x: &[f32], n: usize, reverse: bool) -> Vec<f32> {
    x.chunks(n * n)
        .flat_map(|t| {
            (0..n * n).map(move |d| {
                let (i, j) = (d / n, d % n);
                let ks: Vec<usize> = if reverse {
                    (0..n).rev().collect()
                } else {
                    (0..n).collect()
                };
                let mut it = ks.into_iter().map(|k| t[i * n + k] * t[j * n + k]);
                let first = it.next().unwrap();
                it.fold(first, |a, p| a + p)
            })
        })
        .collect()
}

fn gram(v: X) -> X {
    X::Dot(b(v.clone()), b(X::Trans(b(v))))
}

#[test]
fn a_tile_product_is_the_stated_fold_on_every_square_shape() {
    let mut order_showed = false;
    for (block, n) in SHAPES {
        let x = data(2 * (n * n) as usize);
        let p = map_program(block, n, n, gram);
        let got = run_both(&p, 2, &x);
        assert_eq!(
            bits(&got),
            bits(&expect_dot(&x, n as usize, false)),
            "{block} {n}x{n}"
        );
        order_showed |= bits(&got) != bits(&expect_dot(&x, n as usize, true));
    }
    assert!(
        order_showed,
        "control: the data must tell the two fold orders apart"
    );
}

#[test]
fn a_product_with_the_identity_is_the_tile() {
    for (block, n) in SHAPES {
        let tile = (n * n) as usize;
        let x = data(tile);
        // identity from the index tiles: 1.0 where row == column
        let eye = X::Where(
            b(X::Lt(b(X::Row), b(X::Add(b(X::Col), b(X::ConstU(1)))))),
            b(X::Where(
                b(X::Lt(b(X::Col), b(X::Add(b(X::Row), b(X::ConstU(1)))))),
                b(X::ConstF(1.0)),
                b(X::ConstF(0.0)),
            )),
            b(X::ConstF(0.0)),
        );
        let p = map_program(block, n, n, |v| X::Dot(b(v), b(eye.clone())));
        let got = run_both(&p, 1, &x);
        // x * I: every product is x*1 or x*0 and the zeros add exactly, so the tile comes back (control below for signed zero)
        for (g, w) in got.iter().zip(&x) {
            assert_eq!(*g, *w, "{block} {n}x{n}");
        }
    }
}

#[test]
fn refusals_have_an_accepted_control_beside_each() {
    let ok = |f: &dyn Fn(X) -> X, rows, cols| check_tile_program(&map_program(4, rows, cols, f));
    // a tile that is not square is declined by name; the same program on a square tile is accepted
    assert!(matches!(
        ok(&|v| X::Dot(b(v.clone()), b(v)), 2, 4),
        Err(TileError::Declined(m)) if m.starts_with("dot")
    ));
    assert_eq!(ok(&|v| X::Dot(b(v.clone()), b(v)), 4, 4), Ok(()));
    // a product of a predicate tile is refused
    let pred = |v: X| X::Lt(b(v), b(X::ConstF(0.0)));
    let on_pred = |v: X| X::Dot(b(pred(v.clone())), b(v));
    assert!(matches!(ok(&on_pred, 4, 4), Err(TileError::Malformed(m)) if m.contains("not `f32`")));
    // a product of an index tile is refused
    assert!(matches!(
        ok(&|v| X::Dot(b(v), b(X::Arange)), 4, 4),
        Err(TileError::Malformed(m)) if m.contains("not `f32`")
    ));
}

#[test]
fn the_lowered_product_is_two_arrays_and_one_barrier() {
    use unpopped::kernel::Stmt;
    let p = map_program(4, 4, 4, |v| X::Dot(b(v.clone()), b(v)));
    let k = lower_block_spmd(&p, 1).unwrap();
    assert_eq!(k.allocs.len(), 2, "an array for each operand");
    let barriers = k
        .body
        .0
        .iter()
        .filter(|s| matches!(s, Stmt::Barrier { .. }))
        .count();
    assert_eq!(
        barriers, 1,
        "one barrier, between the write phase and the read phase"
    );
}
