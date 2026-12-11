// SPDX-License-Identifier: MIT OR Apache-2.0
//! The C emitter ignores `Stmt::RegisterBudget`: it changes no value, so the C is the same with and without it.

use unpopped::backend::Backend;
use unpopped::exec::LaunchShape;
use unpopped::kernel::{Block, KernelFn, Stmt, check_kernel};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind;

fn lowered(body: Vec<Stmt>) -> String {
    let k = KernelFn::new("budget", ElementKind::U32, vec![], vec![], Block(body))
        .with_launch(LaunchShape::new([128, 1, 1], [1, 1, 1]).with_subgroup(32, 32));
    assert_eq!(check_kernel(&k), Ok(()));
    format!("{:?}", CpuC.lower_kernel(&k).expect("lowers"))
}

#[test]
fn a_register_budget_adds_nothing_to_the_c() {
    let with = lowered(vec![Stmt::RegisterBudget {
        regs_per_thread: vec![64],
    }]);
    // the baseline holds another statement C ignores, so both have the same (empty) thread loop
    assert_eq!(with, lowered(vec![Stmt::GridDepLaunchDependents]));
}
