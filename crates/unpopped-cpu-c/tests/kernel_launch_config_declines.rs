// SPDX-License-Identifier: MIT OR Apache-2.0
//! `unpopped-cpu-c` declines the NVIDIA launch settings by name (union row CuTe 62).

use unpopped::exec::LaunchShape;
use unpopped::kernel::{Block, KernelFn, Module};
use unpopped_cpu_c::lower_module;
use unpopped_vocab::ElementKind::U32;

#[test]
fn a_fallback_cluster_or_a_dependent_launch_is_declined_by_name() {
    let plain = LaunchShape::new([1, 1, 1], [2, 1, 1]);
    for shape in [
        plain
            .with_cluster([2, 1, 1])
            .with_fallback_cluster([1, 1, 1]),
        plain.with_dependent_launch(),
    ] {
        let k = KernelFn::new("main", U32, vec![], vec![], Block(vec![])).with_launch(shape);
        let why = format!(
            "{:?}",
            lower_module(&Module::new(vec![k]), 0).expect_err("cpu-c must decline")
        );
        assert!(why.contains("fallback cluster"), "{why}");
    }
}
