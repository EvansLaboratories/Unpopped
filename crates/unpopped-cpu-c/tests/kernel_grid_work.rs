// SPDX-License-Identifier: MIT OR Apache-2.0
//! The C emitter refuses `Stmt::StreamKShare`, `Stmt::WorkRequest` and `Stmt::GridRegisters` by name: only an NVIDIA
//! emitter lowers them.

use unpopped::backend::Backend;
use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, GridRegisterOp, KernelFn, LocalDecl, Stmt, check_kernel};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind;

#[test]
fn each_is_refused_by_name() {
    let u = |v| ScalarExpr::ConstInt(v, ElementKind::U32);
    let statements = [
        (
            Stmt::StreamKShare {
                tiles: u(7),
                iters_per_tile: u(16),
                first: 0,
                count: 1,
            },
            "Stmt::StreamKShare",
        ),
        (
            Stmt::WorkRequest {
                granted: 0,
                block: [1, 2, 3],
            },
            "Stmt::WorkRequest",
        ),
        (
            Stmt::GridRegisters {
                op: GridRegisterOp::Give,
                regs_per_thread: 8,
            },
            "Stmt::GridRegisters",
        ),
    ];
    for (st, name) in statements {
        let k = KernelFn::new(
            "grid_work",
            ElementKind::U32,
            vec![],
            vec![LocalDecl::scalar(ElementKind::U32); 4],
            Block(vec![st]),
        )
        .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]));
        assert_eq!(check_kernel(&k), Ok(()), "{name}");
        let refused = CpuC.lower_kernel(&k).expect_err(name);
        assert!(format!("{refused:?}").contains(name), "{refused:?}");
    }
}
