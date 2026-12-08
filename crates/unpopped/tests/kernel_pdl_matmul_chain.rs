// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Two matrix multiplies as dependent launches** (union row CUTLASS 61): `C = A B`, then a second grid computes
//! `D = C E`, launched before the first has finished and ordered after it by `GridDepWait`. Without the wait the oracle
//! reports the race; a second grid that reads `C` transposed fails by value.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_pdl::{GridLaunch, run_dependent_launch};
use unpopped_vocab::ElementKind::I32;

fn int(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, I32)
}

fn thread(axis: u8) -> ScalarExpr {
    let spec = CastSpec {
        to: I32,
        round: RoundMode::NearestEven,
        sat: Saturation::Wrap,
    };
    ScalarExpr::Cast(Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(axis))), spec)
}

fn at(buffer: u32, row: ScalarExpr, col: ScalarExpr) -> Place {
    let two_row = ScalarExpr::Mul(Box::new(row), Box::new(int(2)));
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::Add(Box::new(two_row), Box::new(col))],
    }
}

/// A 2x2 `out = lhs rhs`, one thread per output element.
fn matmul(wait: bool, transpose_lhs: bool) -> KernelFn {
    let (col, row) = (thread(0), thread(1));
    let mut body = Vec::new();
    if wait {
        body.push(Stmt::GridDepWait);
    }
    for k in 0..2u32 {
        let lhs = if transpose_lhs {
            at(0, int(k.into()), row.clone())
        } else {
            at(0, row.clone(), int(k.into()))
        };
        body.push(Stmt::Load {
            local: 2 * k,
            place: lhs,
        });
        body.push(Stmt::Load {
            local: 2 * k + 1,
            place: at(1, int(k.into()), col.clone()),
        });
    }
    let term = |k: u32| {
        ScalarExpr::Mul(
            Box::new(ScalarExpr::Local(2 * k)),
            Box::new(ScalarExpr::Local(2 * k + 1)),
        )
    };
    body.push(Stmt::Store {
        place: at(2, row, col),
        value: ScalarExpr::Add(Box::new(term(0)), Box::new(term(1))),
    });
    let buf = |name| Param::buffer(name, I32, BufferRole::ReadWrite, Some(1));
    let k = KernelFn::new(
        "pdl_matmul",
        I32,
        vec![buf("lhs"), buf("rhs"), buf("out")],
        vec![LocalDecl::scalar(I32); 4],
        Block(body),
    )
    .with_launch(LaunchShape::new([2, 2, 1], [1, 1, 1]));
    assert_eq!(check_kernel(&k), Ok(()));
    k
}

fn matrix(v: [i32; 4]) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::from_i32(&[4], &v))
}

const A: [i32; 4] = [1, 2, 3, 4];
const B: [i32; 4] = [5, 6, 7, 8];
const E: [i32; 4] = [1, -1, 2, 0];
/// `(A B) E`, by hand: `A B = [19 22; 43 50]`.
const D: [i128; 4] = [63, -19, 143, -43];

fn chain(second: &KernelFn) -> Result<Vec<i128>, KernelTrap> {
    let first = matmul(false, false);
    let mut one = vec![matrix(A), matrix(B), matrix([0; 4])];
    let mut two = vec![matrix([0; 4]), matrix(E), matrix([0; 4])];
    run_dependent_launch(
        GridLaunch {
            kernel: &first,
            args: &mut one,
        },
        GridLaunch {
            kernel: second,
            args: &mut two,
        },
        &[(2, 0)],
    )?;
    let KernelArg::Buffer(out) = &two[2] else {
        unreachable!("a buffer")
    };
    Ok(out.to_i128_vec())
}

#[test]
fn the_chain_that_waits_matches_the_product_of_three() {
    assert_eq!(chain(&matmul(true, false)).unwrap(), D);
}

#[test]
fn without_the_wait_the_second_grid_races_with_the_first() {
    assert_eq!(chain(&matmul(false, false)), Err(KernelTrap::DataRace));
}

#[test]
fn reading_the_first_result_transposed_fails_by_value() {
    assert_ne!(chain(&matmul(true, true)).unwrap(), D);
}
