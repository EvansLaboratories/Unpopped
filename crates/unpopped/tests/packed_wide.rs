// SPDX-License-Identifier: MIT OR Apache-2.0
//! A packed value wider than 128 bits: `check_kernel` admits it (an emitter may have the type) and the interpreter refuses
//! it by name.

use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{F64, U32};

fn run(body: Vec<Stmt>) -> String {
    let k = KernelFn::new(
        "wide",
        F64,
        vec![Param::buffer("out", F64, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::packed(F64, 4)],
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    assert_eq!(check_kernel(&k), Ok(()));
    let buffer = TypedBuffer::new(F64, vec![4], vec![1], vec![0; 32]);
    let ran = run_launch(&k, &mut [KernelArg::Buffer(buffer)]);
    format!("{:?}", ran.map(|_| ()))
}

fn refused() -> String {
    let trap = KernelTrap::Unsupported("a packed value wider than 128 bits");
    format!("{trap:?}")
}

fn first() -> Place {
    Place::Logical {
        buffer: 0,
        coords: vec![ScalarExpr::ConstInt(0, U32)],
    }
}

#[test]
fn a_wide_packed_local_is_refused_by_name() {
    let pack = ScalarExpr::Pack((0..4).map(|i| ScalarExpr::Const(i.into())).collect());
    let built = run(vec![Stmt::Let {
        local: 0,
        init: pack,
    }]);
    let loaded = run(vec![Stmt::Load {
        local: 0,
        place: first(),
    }]);
    for said in [built, loaded] {
        assert!(said.contains(&refused()), "{said}");
    }
}
