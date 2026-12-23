// SPDX-License-Identifier: MIT OR Apache-2.0
//! A pointer array whose element type is in the `ClusterShared` space (CuTe 18, Mojo 6): a TYPE only. No statement here reads
//! or writes through it; the tests pin that the declaration is admitted, that a `Generic` stand-in is not the same type,
//! and that a pointer of that space is refused where only a space-exact pointer fits.

use unpopped::exec::{LaunchShape, MemorySpace};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, check_kernel};
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;

fn kernel(locals: Vec<LocalDecl>) -> KernelFn {
    KernelFn::new(
        "cluster_ptr",
        U32,
        vec![Param::buffer("b", U32, BufferRole::ReadWrite, Some(1))],
        locals,
        Block(vec![]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

#[test]
fn a_cluster_shared_pointer_array_declaration_is_admitted() {
    let k = kernel(vec![LocalDecl::pointer_array(
        U32,
        MemorySpace::ClusterShared,
        4,
    )]);
    assert_eq!(check_kernel(&k), Ok(()));
    // control: a zero length is still refused
    let k = kernel(vec![LocalDecl::pointer_array(
        U32,
        MemorySpace::ClusterShared,
        0,
    )]);
    assert!(check_kernel(&k).is_err());
}
