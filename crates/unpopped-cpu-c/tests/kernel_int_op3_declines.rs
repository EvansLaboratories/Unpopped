// SPDX-License-Identifier: MIT OR Apache-2.0
//! `ScalarExpr::IntOp3` (`lop3`, `prmt`, funnel shift, `cvt.pack`) is defined by the oracle; cpu_c declines it by name.

use unpopped::backend::Backend;
use unpopped::exec::LaunchShape;
use unpopped::ir::{IntOp3, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, Param, Place, Stmt, check_kernel};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind::U32;

fn kernel(value: ScalarExpr) -> KernelFn {
    KernelFn::new(
        "int_op3",
        U32,
        vec![Param::buffer("out", U32, BufferRole::Write, Some(1))],
        vec![],
        Block(vec![Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![ScalarExpr::ConstInt(0, U32)],
            },
            value,
        }]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

#[test]
fn it_declines_by_name_and_a_constant_in_its_place_lowers() {
    let word = || Box::new(ScalarExpr::ConstInt(5, U32));
    let k = kernel(ScalarExpr::IntOp3(
        IntOp3::Lop3(0x80),
        word(),
        word(),
        word(),
    ));
    assert_eq!(check_kernel(&k), Ok(()));
    let err = CpuC.lower_kernel(&k).expect_err("cpu-c must decline");
    assert!(format!("{err:?}").contains("IntOp3"), "{err:?}");
    assert!(CpuC.lower_kernel(&kernel(*word())).is_ok());
}
