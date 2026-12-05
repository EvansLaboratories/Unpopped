// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`unpopped-cpu-c` declines a half-precision collective value by name** (ROADMAP U79): the oracle runs it, this emitter
//! has no half arithmetic for the fold. The `F32` kernel of the same shape is the control that it lowers.

use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{ReduceOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, CollectiveKind, KernelFn, LocalDecl, Module, Param, Place, Stmt,
    check_kernel,
};
use unpopped_cpu_c::lower_module;
use unpopped_vocab::ElementKind::{self, Bf16, F16, F32, I32};

fn kernel(ty: ElementKind) -> KernelFn {
    let at = |buffer| Place::Logical {
        buffer,
        coords: vec![ScalarExpr::Exec(ExecId::ThreadIdx(0))],
    };
    let body = vec![
        Stmt::Load {
            local: 0,
            place: at(0),
        },
        Stmt::Collective {
            kind: CollectiveKind::Reduce(ReduceOp::Sum),
            value: ScalarExpr::Local(0),
            result: 1,
            scope: Scope::Subgroup,
        },
        Stmt::Store {
            place: at(1),
            value: ScalarExpr::Local(1),
        },
    ];
    KernelFn::new(
        "half",
        I32,
        vec![
            Param::buffer("in", ty, BufferRole::Read, Some(1)),
            Param::buffer("out", ty, BufferRole::ReadWrite, Some(1)),
        ],
        vec![LocalDecl::scalar(ty); 2],
        Block(body),
    )
    .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]).with_subgroup(4, 4))
}

#[test]
fn a_half_collective_is_declined_and_an_f32_one_lowers() {
    assert!(lower_module(&Module::new(vec![kernel(F32)]), 0).is_ok());
    for ty in [F16, Bf16] {
        let k = kernel(ty);
        assert_eq!(check_kernel(&k), Ok(()));
        let why = format!(
            "{}",
            lower_module(&Module::new(vec![k]), 0).expect_err("declined")
        );
        assert!(why.contains("half-precision collective"), "{why}");
    }
}
