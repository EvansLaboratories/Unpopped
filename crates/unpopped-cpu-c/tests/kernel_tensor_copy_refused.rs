// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The serial C refuses the tensor-map statements by name** (ROADMAP U82): only an NVIDIA emitter lowers them. The
//! control is the same kernel without them, which lowers.

use unpopped::backend::Backend;
use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, Param, Place, Stmt};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind::{U32, U64};

fn kernel(body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "tensor_map",
        U32,
        vec![
            Param::buffer("src", U32, BufferRole::Read, Some(1)),
            Param::buffer("map", U64, BufferRole::Read, Some(1)),
        ],
        vec![],
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

#[test]
fn a_prefetch_is_refused_with_its_name_and_the_control_lowers() {
    let zero = ScalarExpr::ConstInt(0, U32);
    let with = kernel(vec![Stmt::PrefetchTensor {
        src: 0,
        map: Place::Logical {
            buffer: 1,
            coords: vec![zero.clone()],
        },
        coords: vec![zero],
        l2: None,
    }]);
    let err = CpuC.lower_kernel(&with).expect_err("refused");
    assert!(format!("{err:?}").contains("PrefetchTensor"), "{err:?}");
    assert!(
        CpuC.lower_kernel(&kernel(vec![])).is_ok(),
        "the control lowers"
    );
}
