// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP U48(b) in the serial C: a `Sleep` emits nothing.

use unpopped::backend::Backend;
use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, Param, Place, Stmt};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind::F32;

fn lowered(mut body: Vec<Stmt>) -> String {
    body.push(Stmt::Store {
        place: Place::Logical {
            buffer: 0,
            coords: vec![ScalarExpr::Exec(ExecId::ThreadIdx(0))],
        },
        value: ScalarExpr::Const(7.0),
    });
    let k = KernelFn::new(
        "sleep",
        F32,
        vec![Param::buffer("out", F32, BufferRole::ReadWrite, Some(1))],
        vec![],
        Block(body),
    )
    .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]));
    format!("{:?}", CpuC.lower_kernel(&k).expect("lowers"))
}

#[test]
fn a_sleep_emits_nothing() {
    let nanos = ScalarExpr::Exec(ExecId::ThreadIdx(0));
    assert_eq!(lowered(vec![Stmt::Sleep { nanos }]), lowered(vec![]));
}
