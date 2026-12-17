// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The serial C refuses `tcgen05.fence`, before and after** (union rows CUDA 24, CuTe 53): an ordering statement for tensor
//! memory, which the serial C does not spell. The refusal names tcgen05; the control is the same kernel without the fence, which
//! lowers, so the refusal is the fence's and nothing else's.

use unpopped::backend::Backend;
use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, Param, Place, Stmt};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind;

fn kernel(body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "fence",
        ElementKind::F16,
        vec![Param::buffer(
            "out",
            ElementKind::F16,
            BufferRole::ReadWrite,
            Some(1),
        )],
        vec![],
        Block(body),
    )
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
}

fn store() -> Stmt {
    Stmt::Store {
        place: Place::Logical {
            buffer: 0,
            coords: vec![ScalarExpr::ConstInt(0, ElementKind::I32)],
        },
        value: ScalarExpr::Const(1.5),
    }
}

#[test]
fn a_fence_either_side_of_a_store_is_refused_by_name_and_the_control_lowers() {
    assert!(
        CpuC.lower_kernel(&kernel(vec![store()])).is_ok(),
        "the control lowers"
    );
    for after in [false, true] {
        let k = kernel(vec![Stmt::Tcgen05Fence { after }, store()]);
        let err = CpuC.lower_kernel(&k).expect_err("a fence is refused");
        assert!(
            format!("{err:?}").contains("tcgen05"),
            "after={after}: the refusal names it: {err:?}"
        );
    }
}
