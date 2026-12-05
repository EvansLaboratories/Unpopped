// SPDX-License-Identifier: MIT OR Apache-2.0
//! cpu_c declines `Stmt::LaunchGrid` by name (CireSnave 2026-12-02, board 539: only CUDA targets spell a device-side
//! launch). The control is the same module with the launch removed, which lowers.

use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, CallArg, KernelFn, LaunchStream, Module, Param, Stmt, check_module,
};
use unpopped_cpu_c::lower_module;
use unpopped_vocab::ElementKind;

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), ElementKind::U32)
}

fn module(body: Vec<Stmt>) -> Module {
    let data = || Param::buffer("data", ElementKind::U32, BufferRole::ReadWrite, Some(1));
    let child = KernelFn::new(
        "child",
        ElementKind::I32,
        vec![data()],
        vec![],
        Block(vec![]),
    );
    let parent = KernelFn::new(
        "parent",
        ElementKind::I32,
        vec![data()],
        vec![],
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    Module::new(vec![parent, child])
}

#[test]
fn a_launch_grid_is_declined_by_name() {
    let m = module(vec![Stmt::LaunchGrid {
        callee: 1,
        grid: [u(1), u(1), u(1)],
        block: [1, 1, 1],
        stream: LaunchStream::Null,
        args: vec![CallArg::Buffer(0)],
    }]);
    check_module(&m, 0).expect("the module checks");
    let err = lower_module(&m, 0).expect_err("cpu_c declines");
    assert!(format!("{err:?}").contains("LaunchGrid"), "{err:?}");
    assert!(lower_module(&module(vec![]), 0).is_ok(), "control");
}

#[test]
fn a_bounded_recursive_function_is_declined_by_name() {
    let mut m = module(vec![]);
    m.fns[1] = m.fns[1].clone().with_max_depth(2);
    check_module(&m, 0).expect("the module checks");
    let err = lower_module(&m, 0).expect_err("cpu_c declines");
    assert!(format!("{err:?}").contains("max_depth"), "{err:?}");
}
