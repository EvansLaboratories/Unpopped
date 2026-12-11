// SPDX-License-Identifier: MIT OR Apache-2.0
//! The C emitter refuses a bindless access by name: it has no lowering yet.

use unpopped::backend::Backend;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Stmt, check_kernel};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind;

#[test]
fn a_bindless_load_is_refused_by_name() {
    let zero = ScalarExpr::ConstInt(0, ElementKind::U32);
    let k = KernelFn::new(
        "bindless",
        ElementKind::F32,
        vec![Param::buffer(
            "a",
            ElementKind::F32,
            BufferRole::Read,
            Some(1),
        )],
        vec![LocalDecl::scalar(ElementKind::F32)],
        Block(vec![Stmt::BindlessLoad {
            local: 0,
            table: vec![0],
            handle: zero.clone(),
            coords: vec![zero],
            nonuniform: false,
        }]),
    );
    assert_eq!(check_kernel(&k), Ok(()));
    let refused = CpuC.lower_kernel(&k).expect_err("a bindless load");
    assert!(format!("{refused:?}").contains("bindless"), "{refused:?}");
}
