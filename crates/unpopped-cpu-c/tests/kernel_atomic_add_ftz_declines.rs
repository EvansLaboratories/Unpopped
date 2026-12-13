// SPDX-License-Identifier: MIT OR Apache-2.0
//! The CPU C emitter refuses the flush-to-zero atomic add by name.

use unpopped::backend::Backend;
use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{AtomicOp, Block, BufferRole, KernelFn, Param, Place, Stmt};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind::{F32, U32};

#[test]
fn the_flushing_add_is_refused_by_name() {
    let kernel = |op| {
        let place = Place::Logical {
            buffer: 0,
            coords: vec![ScalarExpr::ConstInt(0, U32)],
        };
        KernelFn::new(
            "add_ftz",
            F32,
            vec![Param::buffer("cell", F32, BufferRole::ReadWrite, Some(1))],
            vec![],
            Block(vec![Stmt::atomic_rmw(op, place, ScalarExpr::Const(1.0))]),
        )
        .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
    };
    CpuC.lower_kernel(&kernel(AtomicOp::Add))
        .expect("the plain add lowers");
    let err = CpuC
        .lower_kernel(&kernel(AtomicOp::AddFtz))
        .expect_err("the flush is refused");
    assert!(err.to_string().contains("AddFtz"), "{err}");
}
