// SPDX-License-Identifier: MIT OR Apache-2.0
//! A `Store` of any sub-byte element outside a `Private` allocation is refused (ROADMAP U9b): two threads would
//! read-modify-write one byte. `U8` is the control.

use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel,
};
use unpopped_vocab::ElementKind::{self, B1, F4E2M1, F32, I4, U4, U8};

/// A same-type copy of one `ty` element from a `Read` buffer into a `ReadWrite` buffer.
fn copy(ty: ElementKind) -> KernelFn {
    let at = |buffer| Place::Logical {
        buffer,
        coords: vec![ScalarExpr::ConstInt(0, ElementKind::U32)],
    };
    KernelFn::new(
        "subbyte_copy",
        F32,
        vec![
            Param::buffer("in", ty, BufferRole::Read, Some(1)),
            Param::buffer("out", ty, BufferRole::ReadWrite, Some(1)),
        ],
        vec![LocalDecl::scalar(ty)],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: at(0),
            },
            Stmt::Store {
                place: at(1),
                value: ScalarExpr::Local(0),
            },
        ]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

#[test]
fn a_global_store_of_every_sub_byte_element_is_refused() {
    for ty in [I4, U4, F4E2M1, B1] {
        let got = check_kernel(&copy(ty));
        assert!(
            matches!(&got, Err(KernelError::TypeMismatch { what }) if what.starts_with("a Store of a sub-byte element")),
            "{ty:?}: {got:?}"
        );
    }
    assert_eq!(check_kernel(&copy(U8)), Ok(()));
}
