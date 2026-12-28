// SPDX-License-Identifier: MIT OR Apache-2.0
//! The tangent `unpopped_autodiff::forward` computes through a sort, and through a vote beside it, run by the oracle on a
//! block of four threads. A sort's derivative is the tangents in the sorted order, ties kept in lane order.

use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr as E, SortOrder};
use unpopped::kernel::{
    Block, BufferRole, CollectiveKind, KernelFn, LocalDecl, Param, Place, Stmt, VoteKind,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_autodiff::forward;
use unpopped_vocab::ElementKind as K;

const LANES: usize = 4;
const DIRECTION: [f64; LANES] = [1.0, 10.0, 100.0, 1000.0];

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![E::Exec(ExecId::ThreadIdx(0))],
    }
}

/// Thread `i` sorts `x` and writes the value it receives to `y[i]`, after a vote on whether its value is positive.
fn kernel(order: SortOrder) -> KernelFn {
    let positive = E::Binary(
        BinaryOp::CmpGt,
        Box::new(E::Local(0)),
        Box::new(E::Const(0.0)),
    );
    KernelFn::new(
        "sorted",
        K::F64,
        vec![
            Param::buffer("x", K::F64, BufferRole::Read, Some(1)),
            Param::buffer("y", K::F64, BufferRole::Write, Some(1)),
        ],
        vec![
            LocalDecl::scalar(K::F64),
            LocalDecl::scalar(K::F64),
            LocalDecl::scalar(K::U32),
        ],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: at(0),
            },
            Stmt::Collective {
                kind: CollectiveKind::Vote(VoteKind::Any),
                value: positive,
                result: 2,
                scope: Scope::Block,
            },
            Stmt::Collective {
                kind: CollectiveKind::Sort { order },
                value: E::Local(0),
                result: 1,
                scope: Scope::Block,
            },
            Stmt::Store {
                place: at(1),
                value: E::Local(1),
            },
        ]),
    )
    .with_launch(LaunchShape::new([LANES as u32, 1, 1], [1, 1, 1]))
}

/// `(y, dy)` of the derivative at `x` along [`DIRECTION`].
fn run(order: SortOrder, x: [f64; LANES]) -> (Vec<f64>, Vec<f64>) {
    let d = forward(&kernel(order), &[0, 1]).expect("differentiable");
    let buffer = |v: &[f64]| KernelArg::Buffer(TypedBuffer::from_f64(&[v.len() as i64], v));
    let zero = [0.0; LANES];
    let mut args = [buffer(&x), buffer(&zero), buffer(&DIRECTION), buffer(&zero)];
    run_launch(&d, &mut args).expect("the derivative runs");
    let values = |a: &KernelArg| match a {
        KernelArg::Buffer(b) => b.to_f64_vec(),
        other => panic!("not a buffer: {other:?}"),
    };
    (values(&args[1]), values(&args[3]))
}

#[test]
fn the_tangents_follow_their_values_into_sorted_order() {
    let x = [3.0, -1.0, 2.0, 0.5];
    assert_eq!(
        run(SortOrder::Asc, x),
        (vec![-1.0, 0.5, 2.0, 3.0], vec![10.0, 1000.0, 100.0, 1.0])
    );
    assert_eq!(
        run(SortOrder::Desc, x),
        (vec![3.0, 2.0, 0.5, -1.0], vec![1.0, 100.0, 1000.0, 10.0])
    );
}

/// Equal keys keep lane order in both directions, and `-0.0` equals `0.0`.
#[test]
fn ties_keep_lane_order() {
    let x = [2.0, 0.0, 2.0, -0.0];
    assert_eq!(run(SortOrder::Asc, x).1, vec![10.0, 1000.0, 1.0, 100.0]);
    assert_eq!(run(SortOrder::Desc, x).1, vec![1.0, 100.0, 10.0, 1000.0]);
}

/// `NaN` sorts greatest: last ascending, first descending, two of them in lane order.
#[test]
fn nan_keys_sort_greatest() {
    let x = [f64::NAN, 1.0, f64::NAN, -1.0];
    assert_eq!(run(SortOrder::Asc, x).1, vec![1000.0, 10.0, 1.0, 100.0]);
    assert_eq!(run(SortOrder::Desc, x).1, vec![1.0, 100.0, 10.0, 1000.0]);
}

/// The lane count of a subgroup is not known from the launch, so a subgroup sort is refused by name.
#[test]
fn a_subgroup_sort_is_refused_by_name() {
    let mut k = kernel(SortOrder::Asc);
    let Stmt::Collective { scope, .. } = &mut k.body.0[2] else {
        panic!("the sort");
    };
    *scope = Scope::Subgroup;
    match forward(&k, &[0, 1]) {
        Err(unpopped_autodiff::AutodiffError::Unsupported(what)) => {
            assert!(what.contains("sort") && what.contains("Subgroup"), "{what}");
        }
        other => panic!("not refused: {other:?}"),
    }
}
