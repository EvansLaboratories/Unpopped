// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`CollectiveKind::TransposeM8N8`** (CUDA 39, PTX `movmatrix`): element `(r, c)` of the matrix is the 16-bit value
//! `256 * r + c`, so every expected word is written down from the two fragment layouts, not from the interpreter.

use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, CollectiveKind, KernelError, KernelFn, LocalDecl, Param, Place, Stmt,
    check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch_with_subgroup;
use unpopped_vocab::ElementKind::{self, I32, U32};

/// `r = transpose(value); out[lane] = r`, transposed `times` times, over one block of `threads` threads.
fn kernel(value: ScalarExpr, ty: ElementKind, scope: Scope, threads: u32, times: u32) -> KernelFn {
    let mut body = vec![Stmt::Let {
        local: 0,
        init: value,
    }];
    for i in 0..times {
        body.push(Stmt::Collective {
            kind: CollectiveKind::TransposeM8N8,
            value: ScalarExpr::Local(i),
            result: i + 1,
            scope,
        });
    }
    body.push(Stmt::Store {
        place: Place::Logical {
            buffer: 0,
            coords: vec![ScalarExpr::Exec(ExecId::ThreadIdx(0))],
        },
        value: ScalarExpr::Local(times),
    });
    KernelFn::new(
        "transpose",
        ty,
        vec![Param::buffer("out", ty, BufferRole::Write, Some(1))],
        (0..=times).map(|_| LocalDecl::scalar(ty)).collect(),
        Block(body),
    )
    .with_launch(LaunchShape::new([threads, 1, 1], [1, 1, 1]))
}

/// Lane `L`'s word in the source layout: row `L / 4`, columns `2 (L % 4)` and the next one.
fn source_word() -> ScalarExpr {
    let n = |v| Box::new(ScalarExpr::ConstInt(v, U32));
    let tid = || Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0)));
    let row = Box::new(ScalarExpr::Div(tid(), n(4)));
    let lane_in_row = Box::new(ScalarExpr::Sub(
        tid(),
        Box::new(ScalarExpr::Mul(row.clone(), n(4))),
    ));
    // (256 row + 2q) + 65536 (256 row + 2q + 1)
    let low = Box::new(ScalarExpr::Add(
        Box::new(ScalarExpr::Mul(row, n(256))),
        Box::new(ScalarExpr::Mul(lane_in_row, n(2))),
    ));
    ScalarExpr::Add(Box::new(ScalarExpr::Mul(low, n(65537))), n(65536))
}

fn run(k: &KernelFn, threads: u32) -> Result<Vec<u32>, KernelTrap> {
    let buf = TypedBuffer::new(
        U32,
        vec![i64::from(threads)],
        vec![1],
        vec![0; 4 * threads as usize],
    );
    let mut args = [KernelArg::Buffer(buf)];
    run_launch_with_subgroup(k, &mut args, Some(32))?;
    let KernelArg::Buffer(out) = &args[0] else {
        unreachable!("one buffer argument")
    };
    Ok(out
        .bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().expect("four bytes")))
        .collect())
}

#[test]
fn each_lane_receives_its_column_as_two_rows() {
    let k = kernel(source_word(), U32, Scope::Subgroup, 32, 1);
    assert_eq!(check_kernel(&k), Ok(()));
    let got = run(&k, 32).expect("runs");
    let want: Vec<u32> = (0..32u32)
        .map(|l| {
            let (col, row) = (l / 4, 2 * (l % 4));
            (256 * row + col) | (256 * (row + 1) + col) << 16
        })
        .collect();
    assert_eq!(got, want);
    assert_eq!(got[1], 0x0300_0200, "lane 1: rows 2 and 3 of column 0");
}

#[test]
fn two_transposes_give_the_source_back() {
    let once = run(&kernel(source_word(), U32, Scope::Subgroup, 32, 0), 32).expect("runs");
    let twice = run(&kernel(source_word(), U32, Scope::Subgroup, 32, 2), 32).expect("runs");
    assert_eq!(twice, once);
    assert_eq!(once[5], 0x0103_0102, "lane 5: row 1, columns 2 and 3");
}

#[test]
fn it_needs_a_warp_of_32_lanes_and_a_u32_over_a_subgroup() {
    let short = kernel(source_word(), U32, Scope::Subgroup, 16, 1);
    assert!(matches!(run(&short, 16), Err(KernelTrap::Unsupported(_))));
    let block = kernel(source_word(), U32, Scope::Block, 32, 1);
    let signed = kernel(ScalarExpr::ConstInt(1, I32), I32, Scope::Subgroup, 32, 1);
    for k in [block, signed] {
        assert!(matches!(
            check_kernel(&k),
            Err(KernelError::CollectiveUnsupported { .. })
        ));
    }
}
