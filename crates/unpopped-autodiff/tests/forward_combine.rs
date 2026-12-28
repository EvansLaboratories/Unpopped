// SPDX-License-Identifier: MIT OR Apache-2.0
//! The tangent `unpopped_autodiff::forward_module` computes through `ReduceWith` and `ScanWith` must match a central
//! difference of the original module, both run by the oracle on a block of four threads. The combine function is
//! `a * b + sin b`, neither linear nor commutative, so that the order of the fold shows.

use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{ScalarExpr as E, UnaryOp};
use unpopped::kernel::{
    Block, BufferRole, CollectiveKind, KernelFn, LocalDecl, Module, Param, Place, Stmt,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch_module;
use unpopped_autodiff::{AutodiffError, forward_module};
use unpopped_vocab::ElementKind as K;

const LANES: usize = 4;
const STEP: f64 = 1e-6;
const X: [f64; LANES] = [0.8, 1.7, -0.6, 0.9];
const DIRECTION: [f64; LANES] = [0.7, -1.3, 0.4, 1.1];

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![E::Exec(ExecId::ThreadIdx(0))],
    }
}

fn combine() -> KernelFn {
    let product = E::Mul(Box::new(E::Local(0)), Box::new(E::Local(1)));
    let sine = E::Unary(UnaryOp::Sin, Box::new(E::Local(1)));
    let mut f = KernelFn::new(
        "f",
        K::F64,
        vec![Param::scalar("a", K::F64, 0), Param::scalar("b", K::F64, 1)],
        vec![LocalDecl::scalar(K::F64); 3],
        Block(vec![Stmt::Let {
            local: 2,
            init: E::Add(Box::new(product), Box::new(sine)),
        }]),
    );
    f.result = Some(2);
    f
}

fn module(kind: CollectiveKind, scope: Scope) -> Module {
    let entry = KernelFn::new(
        "folded",
        K::F64,
        vec![
            Param::buffer("x", K::F64, BufferRole::Read, Some(1)),
            Param::buffer("y", K::F64, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(K::F64); 2],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: at(0),
            },
            Stmt::Collective {
                kind,
                value: E::Local(0),
                result: 1,
                scope,
            },
            Stmt::Store {
                place: at(1),
                value: E::Local(1),
            },
        ]),
    )
    .with_launch(LaunchShape::new([LANES as u32, 1, 1], [1, 1, 1]));
    Module::new(vec![entry, combine()])
}

fn run(m: &Module, buffers: &[&[f64]]) -> Vec<Vec<f64>> {
    let mut args: Vec<_> = buffers
        .iter()
        .map(|v| KernelArg::Buffer(TypedBuffer::from_f64(&[v.len() as i64], v)))
        .collect();
    run_launch_module(m, 0, &mut args).expect("runs");
    args.iter()
        .map(|a| match a {
            KernelArg::Buffer(b) => b.to_f64_vec(),
            other => panic!("not a buffer: {other:?}"),
        })
        .collect()
}

fn check(kind: CollectiveKind) {
    let m = module(kind, Scope::Block);
    let d = forward_module(&m, 0, &[0, 1]).expect("differentiable");
    let zero = [0.0; LANES];
    let moved = |s: f64| std::array::from_fn::<f64, LANES, _>(|i| X[i] + s * DIRECTION[i]);
    let value = |x: [f64; LANES]| run(&m, &[&x, &zero])[1].clone();
    let (up, down) = (value(moved(STEP)), value(moved(-STEP)));
    let got = run(&d, &[&X, &zero, &DIRECTION, &zero]);
    assert_eq!(got[1], value(X), "primal");
    for i in 0..LANES {
        let difference = (up[i] - down[i]) / (2.0 * STEP);
        assert!(
            (got[3][i] - difference).abs() <= 1e-5 * difference.abs().max(1.0),
            "lane {i}: tangent {}, difference {difference}",
            got[3][i]
        );
    }
}

#[test]
fn the_tangent_of_a_combining_reduction_matches_a_difference() {
    check(CollectiveKind::ReduceWith { combine: 1 });
}

#[test]
fn the_tangent_of_a_combining_scan_matches_a_difference() {
    check(CollectiveKind::ScanWith { combine: 1 });
}

#[test]
fn a_subgroup_combine_is_refused_by_name() {
    let m = module(CollectiveKind::ReduceWith { combine: 1 }, Scope::Subgroup);
    match forward_module(&m, 0, &[0, 1]) {
        Err(AutodiffError::Unsupported(what)) => {
            assert!(
                what.contains("combining") && what.contains("Subgroup"),
                "{what}"
            );
        }
        other => panic!("not refused: {other:?}"),
    }
}
