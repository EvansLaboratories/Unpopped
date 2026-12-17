// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checker names a bare float constant in an integer-compute kernel (`FloatConstInIntegerKernel`) instead of admitting a kernel
//! the oracle cannot run. Controls: the same literal is fine in a float-compute kernel, and `ConstInt` is fine in an integer one.

use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel,
};
use unpopped_vocab::ElementKind::{F32, U32};

fn kernel(compute: unpopped_vocab::ElementKind, value: ScalarExpr) -> KernelFn {
    KernelFn::new(
        "k",
        compute,
        vec![Param::buffer(
            "out",
            compute,
            BufferRole::ReadWrite,
            Some(1),
        )],
        vec![LocalDecl::scalar(compute)],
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
fn a_float_constant_in_an_integer_kernel_is_named() {
    for v in [0.0, 1.0, 0.5, -1.0] {
        assert_eq!(
            check_kernel(&kernel(U32, ScalarExpr::Const(v))),
            Err(KernelError::FloatConstInIntegerKernel),
            "{v}"
        );
    }
    // inside an expression too
    let nested = ScalarExpr::Add(
        Box::new(ScalarExpr::ConstInt(1, U32)),
        Box::new(ScalarExpr::Const(2.0)),
    );
    assert_eq!(
        check_kernel(&kernel(U32, nested)),
        Err(KernelError::FloatConstInIntegerKernel)
    );
}

#[test]
fn the_controls_are_admitted() {
    assert_eq!(
        check_kernel(&kernel(U32, ScalarExpr::ConstInt(7, U32))),
        Ok(())
    );
    assert_eq!(check_kernel(&kernel(F32, ScalarExpr::Const(0.5))), Ok(()));
}
