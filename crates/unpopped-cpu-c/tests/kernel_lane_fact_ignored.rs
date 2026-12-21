// SPDX-License-Identifier: MIT OR Apache-2.0
//! A `Stmt::LaneFact` states a fact the oracle checks and an emitter may ignore: cpu_c lowers a kernel that holds one, and
//! the same kernel without the fact lowers too (the control), so the fact changes nothing about the emitted code's body.

use unpopped::backend::Backend;
use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LaneRelation, LocalDecl, Param, Place, Stmt, check_kernel,
};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;

fn kernel(body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "lane_fact",
        U32,
        vec![Param::buffer("b", U32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(U32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

#[test]
fn a_lane_fact_is_ignored_by_the_serial_c() {
    let store = || Stmt::Store {
        place: Place::Logical {
            buffer: 0,
            coords: vec![ScalarExpr::ConstInt(0, U32)],
        },
        value: ScalarExpr::ConstInt(1, U32),
    };
    let fact = Stmt::LaneFact {
        value: ScalarExpr::Exec(ExecId::ThreadIdx(0)),
        group: 4,
        relation: LaneRelation::Contiguous,
    };
    let with = kernel(vec![fact, store()]);
    assert_eq!(check_kernel(&with), Ok(()));
    let a = CpuC.lower_kernel(&with).expect("a lane fact lowers");
    let b = CpuC
        .lower_kernel(&kernel(vec![store()]))
        .expect("the control lowers");
    assert_eq!(format!("{a:?}"), format!("{b:?}"));
}
