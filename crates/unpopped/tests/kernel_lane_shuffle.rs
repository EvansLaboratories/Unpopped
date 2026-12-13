// SPDX-License-Identifier: MIT OR Apache-2.0
//! **One thread reorders and folds the lanes of a vector** (union rows Mojo 53 and 54): `Stmt::LaneShuffle` and
//! `ScalarExpr::fold_lanes`.

use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, run_kernel};
use unpopped_vocab::ElementKind::I32;

fn c(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), I32)
}

fn at(i: usize) -> Place {
    Place::Logical {
        buffer: 0,
        coords: vec![c(i64::try_from(i).expect("small"))],
    }
}

/// Run `body`, then store the `n` locals it leaves to `out[0..n]`.
fn kernel(n: u32, mut body: Vec<Stmt>) -> KernelFn {
    for i in 0..n {
        body.push(Stmt::Store {
            place: at(i as usize),
            value: ScalarExpr::Local(i),
        });
    }
    KernelFn::new(
        "lane_shuffle",
        I32,
        vec![Param::buffer("out", I32, BufferRole::Write, Some(1))],
        vec![LocalDecl::scalar(I32); n as usize],
        Block(body),
    )
}

fn run(n: u32, body: Vec<Stmt>) -> Vec<i32> {
    let out = TypedBuffer::new(I32, vec![i64::from(n)], vec![1], vec![0; n as usize * 4]);
    let mut args = [KernelArg::Buffer(out)];
    run_kernel(&kernel(n, body), &mut args).expect("runs");
    let KernelArg::Buffer(out) = &args[0] else {
        unreachable!("one buffer argument")
    };
    out.bytes
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes(b.try_into().expect("four bytes")))
        .collect()
}

fn shuffle(values: &[i64], lanes: &[u8]) -> Stmt {
    Stmt::LaneShuffle {
        values: values.iter().map(|&v| c(v)).collect(),
        lanes: lanes.to_vec(),
        results: (0..u32::try_from(lanes.len()).expect("small")).collect(),
    }
}

#[test]
fn rotate_and_interleave_are_index_lists() {
    // rotate left by one, then interleave two vectors of two lanes each
    assert_eq!(
        run(4, vec![shuffle(&[10, 11, 12, 13], &[1, 2, 3, 0])]),
        [11, 12, 13, 10]
    );
    assert_eq!(
        run(4, vec![shuffle(&[10, 11, 20, 21], &[0, 2, 1, 3])]),
        [10, 20, 11, 21]
    );
    // a lane may be repeated or left out
    assert_eq!(run(3, vec![shuffle(&[7, 8], &[1, 1, 0])]), [8, 8, 7]);
}

#[test]
fn a_bad_index_count_or_type_is_refused() {
    let refused = |s: Stmt| {
        assert!(matches!(
            check_kernel(&kernel(2, vec![s])),
            Err(KernelError::TypeMismatch { .. })
        ));
    };
    refused(shuffle(&[1, 2], &[0, 2]));
    refused(Stmt::LaneShuffle {
        values: vec![c(1), c(2)],
        lanes: vec![0],
        results: vec![0, 1],
    });
    refused(Stmt::LaneShuffle {
        values: vec![
            c(1),
            ScalarExpr::ConstInt(2, unpopped_vocab::ElementKind::U32),
        ],
        lanes: vec![0, 1],
        results: vec![0, 1],
    });
}

#[test]
fn fold_lanes_folds_left_to_right() {
    let vector = ScalarExpr::Pack(vec![c(20), c(3), c(5), c(1)]);
    let sub = ScalarExpr::fold_lanes(&vector, 4, |a, b| ScalarExpr::Sub(Box::new(a), Box::new(b)));
    let one = ScalarExpr::fold_lanes(&vector, 1, |_, _| c(0));
    let body = vec![
        Stmt::Let {
            local: 0,
            init: sub,
        },
        Stmt::Let {
            local: 1,
            init: one,
        },
    ];
    assert_eq!(run(2, body), [11, 20]);
}
