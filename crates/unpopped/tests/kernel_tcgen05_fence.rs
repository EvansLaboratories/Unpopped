// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`Stmt::Tcgen05Fence`** (`tcgen05.fence::before_thread_sync` and `::after_thread_sync`; union rows CUDA 24, CuTe 53):
//! an ordering statement. It changes no state, so a kernel with it computes what the kernel without it computes.

use unpopped::exec::{LaunchShape, Scope};
use unpopped::kernel::{Block, KernelFn, Module, Stmt, check_module};
use unpopped::oracle::kernel_launch::run_launch_module;
use unpopped_vocab::ElementKind::U32;

/// One warp: a barrier, with (maybe) fences either side of it.
fn kernel(fences: bool, launch: Option<LaunchShape>) -> Module {
    let mut body = vec![];
    if fences {
        body.push(Stmt::Tcgen05Fence { after: false });
    }
    body.push(Stmt::barrier(Scope::Block));
    if fences {
        body.push(Stmt::Tcgen05Fence { after: true });
    }
    let k = KernelFn::new("fence", U32, vec![], vec![], Block(body));
    Module::new(vec![match launch {
        Some(l) => k.with_launch(l),
        None => k,
    }])
}

fn warp() -> LaunchShape {
    LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32)
}

#[test]
fn a_fence_changes_nothing() {
    for fences in [false, true] {
        let m = kernel(fences, Some(warp()));
        check_module(&m, 0).expect("a warp launch accepts the fences");
        run_launch_module(&m, 0, &mut []).expect("fences={fences}: ordering only, nothing traps");
    }
}

#[test]
fn a_fence_without_a_launch_or_off_a_warp_is_refused() {
    assert!(check_module(&kernel(true, None), 0).is_err());
    let odd = LaunchShape::new([16, 1, 1], [1, 1, 1]);
    assert!(check_module(&kernel(true, Some(odd)), 0).is_err());
}
