// SPDX-License-Identifier: MIT OR Apache-2.0
//! A local group (ROADMAP U52, `KernelFn::groups`) is vocabulary for an emitter that can reassemble a struct, an optional or an enum.
//! `unpopped-cpu-c` cannot, so it declines a kernel that declares one **by name**, and never drops a member local; the same kernel
//! without the group lowers (the control), since its locals are ordinary scalars.

use unpopped::backend::Backend;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, GroupKind, KernelFn, LocalDecl, LocalGroup, Param, Place, Stmt, check_kernel,
};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind::{F32, U8};

fn kernel() -> KernelFn {
    let at0 = Place::Logical {
        buffer: 0,
        coords: vec![ScalarExpr::ConstInt(0, unpopped_vocab::ElementKind::U32)],
    };
    KernelFn::new(
        "grp",
        F32,
        vec![Param::buffer("x", F32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(U8), LocalDecl::scalar(F32)],
        Block(vec![
            Stmt::Let {
                local: 1,
                init: ScalarExpr::Const(2.0),
            },
            Stmt::Store {
                place: at0,
                value: ScalarExpr::Local(1),
            },
        ]),
    )
}

#[test]
fn a_kernel_with_a_local_group_is_declined_by_name_and_without_it_lowers() {
    assert!(CpuC.lower_kernel(&kernel()).is_ok(), "the control");
    let k = kernel().with_group(LocalGroup::new("o", GroupKind::Optional, vec![0, 1]));
    // local 0 is never given a value in this kernel, which is fine: the group is vocabulary and the check is the shape's
    assert_eq!(check_kernel(&k), Ok(()), "well formed");
    let err = CpuC.lower_kernel(&k).expect_err("a group is declined");
    let text = format!("{err:?}");
    assert!(
        text.contains("local group") && text.contains("U52"),
        "{text}"
    );
}
