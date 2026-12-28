// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Statements added since the first audit are refused by name on the serial C emitter, on a kernel the checker admits.**
//! Each case is the statement's own fixture (`unpopped::fixtures`), so the refusal is the emitter's and not the
//! checker's: a case first asserts `check_kernel` passes, then that `lower_kernel` refuses, and the message names the
//! statement or, for the tensor-memory forms, the `Tensor` space every one of them needs. `PrefetchBulk` is a hint and
//! lowers (`kernel_prefetch_bulk_ignored.rs` compares the text). A control kernel lowers.

use unpopped::backend::Backend;
use unpopped::exec::{LaunchShape, MemorySpace};
use unpopped::fixtures::fixture;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, check_kernel};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind::U32;

/// The fixture kernel of `stmt`.
fn kernel_of(stmt: &str) -> KernelFn {
    match fixture(stmt) {
        Some(unpopped::fixtures::Fixture::Kernel(k)) => k,
        other => panic!("{stmt}: no kernel fixture: {other:?}"),
    }
}

/// `stmt`'s fixture is admitted by the checker and refused by the emitter with a message holding `what`.
fn refused(stmt: &str, what: &str) {
    let k = kernel_of(stmt);
    assert_eq!(
        check_kernel(&k),
        Ok(()),
        "{stmt}: the fixture is well formed"
    );
    let err = CpuC.lower_kernel(&k).expect_err(stmt);
    let text = format!("{err:?}");
    assert!(
        text.to_lowercase().contains(&what.to_lowercase()),
        "{stmt}: expected a refusal naming {what:?}, got {text}"
    );
    assert!(
        !text.contains("ill-formed"),
        "{stmt}: the checker, not the emitter, refused: {text}"
    );
}

#[test]
fn the_pointer_comparison_the_weak_compare_exchange_and_the_counter_are_refused() {
    // refused for its `Bool` result local, before the statement is reached (the arm for the statement is unreachable in a valid kernel)
    refused("PtrCompare", "Bool");
    refused("AtomicCasWeak", "Bool");
    refused("ReadCounter", "ReadCounter");
}

#[test]
fn the_barrier_drop_and_the_bulk_store_group_are_refused() {
    refused("MbarArriveDrop", "mbarrier");
    refused("BulkWait", "bulk store");
    refused("CopyBulkStore", "bulk store");
}

#[test]
fn every_tensor_memory_form_is_refused_for_its_space() {
    for stmt in [
        "Tcgen05Fence",
        "Tcgen05Ld",
        "Tcgen05St",
        "Tcgen05WaitLd",
        "Tcgen05WaitSt",
        "Tcgen05Alloc",
        "Tcgen05Dealloc",
        "Tcgen05RelinquishPermit",
        "Tcgen05Mma",
        "Tcgen05Commit",
    ] {
        let k = kernel_of(stmt);
        assert_eq!(check_kernel(&k), Ok(()), "{stmt}: well formed");
        let err = format!("{:?}", CpuC.lower_kernel(&k).expect_err(stmt));
        assert!(
            err.contains("Tensor") || err.to_lowercase().contains("tcgen05"),
            "{stmt}: {err}"
        );
        assert!(!err.contains("ill-formed"), "{stmt}: {err}");
    }
}

#[test]
fn a_prefetch_is_ignored_and_lowers() {
    let k = kernel_of("Prefetch");
    assert_eq!(check_kernel(&k), Ok(()));
    assert!(CpuC.lower_kernel(&k).is_ok(), "a hint lowers");
}

#[test]
fn a_bulk_prefetch_is_ignored_and_the_control_lowers() {
    let k = kernel_of("PrefetchBulk");
    assert_eq!(check_kernel(&k), Ok(()));
    assert!(CpuC.lower_kernel(&k).is_ok(), "a hint lowers");
    let control = KernelFn::new(
        "control",
        U32,
        vec![Param::buffer("out", U32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(U32)],
        Block(vec![]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    assert!(CpuC.lower_kernel(&control).is_ok());
}

/// A pointer array in `Shared` memory (pointer group 4a) is admitted by the checker and refused by name here.
#[test]
fn a_shared_pointer_array_is_refused_by_name() {
    let k = KernelFn::new(
        "shared_ptrs",
        U32,
        vec![Param::buffer("x", U32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::pointer_array(U32, MemorySpace::Global, 4)],
        Block(vec![]),
    )
    .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]))
    .with_shared_pointer_array(0);
    assert_eq!(check_kernel(&k), Ok(()), "well formed");
    let err = format!("{:?}", CpuC.lower_kernel(&k).expect_err("refused"));
    assert!(err.contains("shared_pointer_arrays"), "{err}");
}

#[test]
fn a_register_fragment_value_is_refused_by_its_statement() {
    refused("TileMap", "TileMap");
}
