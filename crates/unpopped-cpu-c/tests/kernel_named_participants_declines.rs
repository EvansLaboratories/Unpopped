// SPDX-License-Identifier: MIT OR Apache-2.0
//! The synchronizations with named participants, the split cluster barrier and the `Cluster` collective are declined
//! by name by `unpopped-cpu-c`: only an NVIDIA emitter lowers them.

use unpopped::backend::Backend;
use unpopped::exec::{LaunchShape, Scope};
use unpopped::ir::{ReduceOp, ScalarExpr};
use unpopped::kernel::{
    BarrierKind, Block, CollectiveKind, KernelFn, LocalDecl, Stmt, check_kernel,
};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind;

fn u(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, ElementKind::U32)
}

fn declined_naming(body: Vec<Stmt>, name: &str) {
    let k = KernelFn::new(
        "participants",
        ElementKind::F32,
        vec![],
        vec![LocalDecl::scalar(ElementKind::U32)],
        Block(body),
    )
    .with_launch(
        LaunchShape::new([32, 1, 1], [2, 1, 1])
            .with_subgroup(32, 32)
            .with_cluster([2, 1, 1]),
    );
    assert_eq!(
        check_kernel(&k),
        Ok(()),
        "the kernel is valid; only the target declines it"
    );
    let err = CpuC.lower_kernel(&k).expect_err("cpu-c must decline");
    let why = format!("{err:?}");
    assert!(why.contains(name), "{name}: {why}");
}

#[test]
fn a_masked_sync_is_declined_by_name() {
    declined_naming(vec![Stmt::MaskedSync { members: u(3) }], "Stmt::MaskedSync");
}

#[test]
fn a_masked_collective_is_declined_by_name() {
    let sum = Stmt::MaskedCollective {
        kind: CollectiveKind::Reduce(ReduceOp::Sum),
        value: u(1),
        result: 0,
        members: u(3),
    };
    declined_naming(vec![sum], "Stmt::MaskedCollective");
}

#[test]
fn a_split_cluster_barrier_is_declined_by_name() {
    let half = |kind| Stmt::Barrier {
        scope: Scope::Cluster,
        kind,
    };
    declined_naming(
        vec![
            half(BarrierKind::ClusterArrive { relaxed: false }),
            half(BarrierKind::ClusterWait),
        ],
        "ClusterArrive",
    );
}

#[test]
fn a_cluster_collective_is_declined_by_name() {
    let sum = Stmt::Collective {
        kind: CollectiveKind::Reduce(ReduceOp::Sum),
        value: u(1),
        result: 0,
        scope: Scope::Cluster,
    };
    declined_naming(vec![sum], "Cluster collective");
}
