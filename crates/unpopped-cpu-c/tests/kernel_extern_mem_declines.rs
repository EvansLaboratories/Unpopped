// SPDX-License-Identifier: MIT OR Apache-2.0
//! A `Stmt::ExternCall` with memory operands (ROADMAP U11, Triton 65) is declined by name by `unpopped-cpu-c`: it spells a
//! call of the declaration's reference, and a declaration with memory operands has none.

use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, Effects, ExternDecl, KernelFn, MemAccess, MemOperand, Module, Param, Place,
    Stmt, check_module,
};
use unpopped_cpu_c::lower_module;
use unpopped_vocab::ElementKind::U32;

#[test]
fn a_call_with_memory_operands_is_declined_by_name() {
    let zero = ScalarExpr::ConstInt(0, U32);
    let main = KernelFn::new(
        "main",
        U32,
        vec![Param::buffer("a", U32, BufferRole::ReadWrite, Some(1))],
        vec![],
        Block(vec![Stmt::ExternCall {
            decl: 0,
            args: vec![],
            results: vec![],
            places: vec![Place::Logical {
                buffer: 0,
                coords: vec![zero],
            }],
        }]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
    .with_allocs(vec![AllocDecl::new(
        "s",
        MemorySpace::Shared,
        U32,
        Extent::Static(1),
    )]);
    let mut d = ExternDecl::new("touch", vec![], vec![], Effects::opaque())
        .with_mem(MemOperand::new(U32, MemAccess::ReadWrite));
    d.effects.reads = vec![MemorySpace::Global];
    d.effects.writes = vec![MemorySpace::Global];
    let m = Module::new(vec![main]).with_externs(vec![d]);
    assert_eq!(check_module(&m, 0), Ok(()));
    let err = lower_module(&m, 0).expect_err("cpu-c must decline");
    let why = format!("{err:?}");
    assert!(
        why.contains("ExternCall") && why.contains("memory operands"),
        "{why}"
    );
}
