// SPDX-License-Identifier: MIT OR Apache-2.0
//! CPU C spells a view element as the allocation element it is.

use unpopped::backend::Backend;
use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, KernelFn, LocalDecl, Place, Stmt};
use unpopped::kernel_view::ViewDecl;
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind::I32;
use unpopped_vocab::layout_algebra::{IntTuple, Layout};

#[test]
fn a_view_element_lowers_as_its_allocation_element() {
    let c = |v| ScalarExpr::ConstInt(v, I32);
    let place = |view| Place::View { view, index: c(1) };
    let mut k = KernelFn::new(
        "view",
        I32,
        vec![],
        vec![LocalDecl::scalar(I32)],
        Block(vec![
            Stmt::Store {
                place: place(0),
                value: c(7),
            },
            Stmt::Load {
                local: 0,
                place: place(0),
            },
        ]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
    .with_allocs(vec![AllocDecl::new(
        "tile",
        MemorySpace::Private,
        I32,
        Extent::Static(16),
    )]);
    let layout = Layout::col_major(IntTuple::ints([2, 2])).expect("a layout");
    k.views = vec![ViewDecl::new("sub", 0, layout, c(4))];
    CpuC.lower_kernel(&k).expect("lowers");
    k.views.clear();
    CpuC.lower_kernel(&k).expect_err("no such view");
}
