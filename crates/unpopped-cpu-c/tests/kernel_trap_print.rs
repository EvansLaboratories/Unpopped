// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP U48(c,d) in the serial C: a `Trap` returns status `3`; a `Print` is refused by name.

use unpopped::backend::Backend;
use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, Param, PrintPart, Stmt};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind::F32;

fn kernel(body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "trap_print",
        F32,
        vec![Param::buffer("out", F32, BufferRole::ReadWrite, Some(1))],
        vec![],
        Block(body),
    )
    .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]))
}

#[test]
fn a_trap_lowers_to_status_three() {
    let c = CpuC
        .lower_kernel(&kernel(vec![Stmt::Trap]))
        .expect("a Trap lowers");
    assert!(format!("{c:?}").contains("return 3;"));
}

#[test]
fn a_print_is_refused_by_name() {
    let k = kernel(vec![Stmt::Print {
        parts: vec![PrintPart::Value(ScalarExpr::Const(1.0))],
    }]);
    let e = CpuC.lower_kernel(&k).expect_err("refused");
    assert!(format!("{e:?}").contains("a Print"), "{e:?}");
}
