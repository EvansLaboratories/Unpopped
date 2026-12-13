// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::TileAxpby`: `d = alpha * x + beta * d` over tiles, with the expected values worked by hand, and the checker's
//! refusals.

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
        "axpby",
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

fn axpby(alpha: ScalarExpr, beta: ScalarExpr) -> Stmt {
    Stmt::TileAxpby {
        d: 2,
        x: 1,
        alpha,
        beta,
    }
}

fn f(v: f64) -> ScalarExpr {
    ScalarExpr::Const(v)
}

fn fill(d: u32, v: f64) -> Stmt {
    Stmt::TileFill { d, value: f(v) }
}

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
fn the_factors_scale_each_tile_before_the_sum() {
    // x = 1..=6, d = 10 everywhere: 2 x + 0.5 d
    let body = vec![load(), fill(2, 10.0), axpby(f(2.0), f(0.5)), store()];
    let k = kernel(tile(2, 3), tile(2, 3), body);
    assert_eq!(check_kernel(&k), Ok(()));
    assert_eq!(run(&k).unwrap(), [7.0, 9.0, 11.0, 13.0, 15.0, 17.0]);
}

#[test]
fn both_tiles_are_read_even_under_a_zero_factor() {
    let body = vec![load(), axpby(f(1.0), f(0.0)), store()];
    let got = run(&kernel(tile(2, 3), tile(2, 3), body));
    assert!(got.is_err(), "`d` was never written: {got:?}");
}

#[test]
fn the_tiles_and_factors_agree() {
    let refused = |from, to, st| {
        let got = check_kernel(&kernel(from, to, vec![st]));
        assert!(matches!(got, Err(KernelError::Tile { .. })), "{got:?}");
    };
    let st = || axpby(f(1.0), f(1.0));
    refused(tile(3, 2), tile(2, 3), st());
    refused(
        AllocDecl::tile("t", U32, 2, 3),
        AllocDecl::tile("t", U32, 2, 3),
        st(),
    );
    refused(tile(2, 3), tile(2, 3), axpby(u(1), f(1.0)));
    refused(tile(2, 3), tile(2, 3), axpby(f(1.0), u(1)));
}
