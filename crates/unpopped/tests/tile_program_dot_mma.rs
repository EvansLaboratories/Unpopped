// SPDX-License-Identifier: MIT OR Apache-2.0
//! A product of two square `f32` tiles lowered to one `TileMma` (ROADMAP U65 option B, slice 3, the `TileMma` form): the two
//! operand arrays are loaded into block tiles, one `TileMma` adds their product to a zero tile, and the result is stored and read
//! back. The statement list holds no wait of any count. The products are exact and summed once, so the kernel agrees with the
//! array interpreter within a tolerance, and with an `f64` sum rounded once, not bit for bit; the default form is unchanged.

use unpopped::kernel::{BufferRole, Stmt};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped::tile_program::TileExpr as X;
use unpopped::tile_program::{
    DotForm, TileArg, TileParam, TileProgram, TileStmt, check_tile_program, interpret,
    lower_block_spmd, lower_block_spmd_dot,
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

/// `out = x * x^T` over `n x n` tiles, one tile per block.
fn gram_program(block: u32, n: u32) -> TileProgram {
    let tile = n * n;
    let mut p = TileProgram::new(
        "gram",
        vec![buf("x", BufferRole::Read), buf("out", BufferRole::Write)],
        block,
        tile,
    )
    .with_cols(n);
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
        TileStmt::Let(1, X::Dot(b(X::Var(0)), b(X::Trans(b(X::Var(0)))))),
        TileStmt::Store {
            buffer: 1,
            offsets: offs,
            value: X::Var(1),
            mask: None,
        },
    ];
    p
}

fn data(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.25 * ((i % 11) as f32 - 5.0) + 0.01 * i as f32)
        .collect()
}

fn launch(p: &TileProgram, grid: u32, x: &[f32], form: DotForm) -> Vec<f32> {
    let mk = |v: &[f32]| {
        let bytes = v.iter().flat_map(|f| f.to_le_bytes()).collect();
        KernelArg::Buffer(TypedBuffer::new(F32, vec![v.len() as i64], vec![1], bytes))
    };
    let mut kargs = vec![mk(x), mk(&vec![0.0; x.len()])];
    let k = lower_block_spmd_dot(p, grid, form).unwrap_or_else(|e| panic!("lower: {e:?}"));
    run_launch(&k, &mut kargs).unwrap_or_else(|e| panic!("launch: {e:?}"));
    let KernelArg::Buffer(t) = &kargs[1] else {
        panic!("not a buffer")
    };
    t.bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Each block's tile times its transpose: the exact sum of the products, rounded once.
fn expect_once(x: &[f32], n: usize) -> Vec<f32> {
    x.chunks(n * n)
        .flat_map(|t| {
            (0..n * n).map(move |d| {
                let (i, j) = (d / n, d % n);
                (0..n)
                    .map(|k| f64::from(t[i * n + k]) * f64::from(t[j * n + k]))
                    .sum::<f64>() as f32
            })
        })
        .collect()
}

#[test]
fn a_tile_mma_product_is_the_exact_sum_rounded_once() {
    for (block, n) in [(1u32, 1u32), (2, 2), (4, 4), (8, 4), (16, 4)] {
        let p = gram_program(block, n);
        assert_eq!(check_tile_program(&p), Ok(()));
        let x = data(2 * (n * n) as usize);
        let got = launch(&p, 2, &x, DotForm::TileMma);
        let want = expect_once(&x, n as usize);
        for (g, w) in got.iter().zip(&want) {
            assert!(
                (g - w).abs() <= 1e-6 * w.abs().max(1.0),
                "{block} {n}x{n}: {g} vs {w}"
            );
        }
        // within a tolerance of the array interpreter too
        let mut targs = vec![
            TileArg::Buffer(x.clone()),
            TileArg::Buffer(vec![0.0; x.len()]),
        ];
        interpret(&p, 2, &mut targs).unwrap();
        let TileArg::Buffer(interp) = &targs[1] else {
            panic!("not a buffer")
        };
        for (g, w) in got.iter().zip(interp) {
            assert!((g - w).abs() <= 1e-4 * w.abs().max(1.0), "{g} vs {w}");
        }
    }
}

#[test]
fn the_default_form_is_unchanged_and_the_mma_form_differs_in_its_statements() {
    let p = gram_program(4, 4);
    let a = lower_block_spmd(&p, 1).unwrap();
    let b2 = lower_block_spmd_dot(&p, 1, DotForm::SharedLoop).unwrap();
    assert_eq!(a, b2, "lower_block_spmd is the SharedLoop form");
    let m = lower_block_spmd_dot(&p, 1, DotForm::TileMma).unwrap();
    assert_ne!(a, m);
    let text = format!("{:?}", m.body);
    assert!(text.contains("TileMma"), "the form holds a TileMma");
    assert!(!text.contains("TileMma") || !format!("{:?}", a.body).contains("TileMma"));
    // control: no statement of the mma form waits on a count (a barrier is the only synchronisation)
    let waits = m
        .body
        .0
        .iter()
        .filter(|s| format!("{s:?}").contains("Wait"))
        .count();
    assert_eq!(waits, 0);
    // the synchronisation is barriers only: the same kinds of statement as the default form plus the tile statements
    let kinds = |k: &unpopped::kernel::KernelFn| {
        k.body
            .0
            .iter()
            .filter(|s| matches!(s, Stmt::Barrier { .. }))
            .count()
    };
    assert!(kinds(&m) >= 1 && kinds(&m) <= kinds(&a) + 2);
}
