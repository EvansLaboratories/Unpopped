// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`Stmt::ClusterProxyFence`** (`fence.proxy.async::generic.{release,acquire}` at cluster scope; CuTe 53): the
//! checker wants cluster dimensions, and the interpreter refuses the statement by name.

use unpopped::exec::LaunchShape;
use unpopped::kernel::{Block, KernelFn, Module, Stmt, check_module};
use unpopped::oracle::kernel_launch::run_launch_module;
use unpopped_vocab::ElementKind::U32;

fn kernel(acquire: bool, cluster: bool) -> KernelFn {
    let mut launch = LaunchShape::new([2, 1, 1], [32, 1, 1]);
    if cluster {
        launch = launch.with_cluster([2, 1, 1]);
    }
    KernelFn::new(
        "cluster_proxy_fence",
        U32,
        vec![],
        vec![],
        Block(vec![Stmt::ClusterProxyFence { acquire }]),
    )
    .with_launch(launch)
}

#[test]
fn both_sides_pass_the_checker_in_a_cluster_launch_and_round_trip_as_text() {
    for acquire in [false, true] {
        let k = kernel(acquire, true);
        check_module(&Module::new(vec![k.clone()]), 0).expect("a cluster launch admits it");
        let json = serde_json::to_string(&k).expect("serializes");
        let back: KernelFn = serde_json::from_str(&json).expect("deserializes");
        assert_eq!(back.body, k.body);
    }
}

#[test]
fn a_launch_with_no_cluster_dimensions_refuses_it() {
    let m = Module::new(vec![kernel(false, false)]);
    let e = format!("{:?}", check_module(&m, 0).expect_err("no cluster"));
    assert!(e.contains("ClusterProxyFence"), "{e}");
}

#[test]
fn the_interpreter_refuses_it_by_name() {
    let m = Module::new(vec![kernel(false, true)]);
    let e = format!(
        "{:?}",
        run_launch_module(&m, 0, &mut []).expect_err("not modelled")
    );
    assert!(e.contains("ClusterProxyFence"), "{e}");
}
