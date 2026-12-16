// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`Stmt::PrefetchBulk`**, the 1-D bulk prefetch into L2 (`cp.async.bulk.prefetch.L2.global`): a hint with no tensor
//! map. The checker admits a readable global place and a size that is a multiple of 16 bytes; the interpreter runs it
//! as nothing, so a kernel with it computes what the kernel without it computes.

use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;

fn at(buffer: u32, i: i64) -> Place {
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::ConstInt(i128::from(i), U32)],
    }
}

fn kernel(role: BufferRole, prefetch: Option<Stmt>) -> KernelFn {
    let mut body = Vec::new();
    body.extend(prefetch);
    body.push(Stmt::Store {
        place: at(1, 0),
        value: ScalarExpr::ConstInt(7, U32),
    });
    KernelFn::new(
        "prefetch_bulk",
        U32,
        vec![
            Param::buffer("src", U32, role, Some(1)),
            Param::buffer("out", U32, BufferRole::ReadWrite, Some(1)),
        ],
        vec![LocalDecl::scalar(U32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn prefetch(src: Place, elems: u32) -> Option<Stmt> {
    Some(Stmt::PrefetchBulk { src, elems })
}

fn run(k: &KernelFn) -> Vec<u32> {
    let buf = || KernelArg::Buffer(TypedBuffer::new(U32, vec![8], vec![1], vec![0; 32]));
    let mut args = [buf(), buf()];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(b) = &args[1] else {
        unreachable!("a buffer")
    };
    b.bytes
        .chunks(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

#[test]
fn a_prefetch_changes_no_value() {
    let with = kernel(BufferRole::Read, prefetch(at(0, 0), 4));
    let without = kernel(BufferRole::Read, None);
    assert_eq!(check_kernel(&with), Ok(()));
    assert_eq!(run(&with), run(&without));
    assert_eq!(run(&with)[0], 7, "the control computes");
}

#[test]
fn a_size_that_is_not_a_multiple_of_16_bytes_is_refused() {
    for elems in [0, 1, 3, 5] {
        let k = kernel(BufferRole::Read, prefetch(at(0, 0), elems));
        assert!(
            matches!(
                check_kernel(&k),
                Err(KernelError::BulkCopyUnsupported { .. })
            ),
            "{elems}"
        );
    }
    for elems in [4, 8] {
        let k = kernel(BufferRole::Read, prefetch(at(0, 0), elems));
        assert_eq!(check_kernel(&k), Ok(()), "{elems}");
    }
}

#[test]
fn a_write_only_source_is_refused() {
    let k = kernel(BufferRole::Write, prefetch(at(0, 0), 4));
    assert_eq!(
        check_kernel(&k),
        Err(KernelError::ReadFromWriteOnly { buffer: 0 })
    );
}

#[test]
fn a_source_that_is_not_a_global_buffer_place_is_refused() {
    let alloc = Place::Alloc {
        alloc: 0,
        index: ScalarExpr::ConstInt(0, U32),
    };
    let k = kernel(BufferRole::Read, prefetch(alloc, 4));
    assert!(check_kernel(&k).is_err());
}

/// The source is refused for being another space, not for the missing allocation of the test above.
#[test]
fn a_shared_source_is_refused_as_not_a_global_buffer() {
    let mut k = kernel(
        BufferRole::Read,
        prefetch(
            Place::Alloc {
                alloc: 0,
                index: ScalarExpr::ConstInt(0, U32),
            },
            4,
        ),
    );
    k.allocs = vec![unpopped::exec::AllocDecl::new(
        "tile",
        unpopped::exec::MemorySpace::Shared,
        U32,
        unpopped::exec::Extent::Static(4),
    )];
    assert!(
        matches!(
            check_kernel(&k),
            Err(KernelError::BulkCopyUnsupported { what }) if what.contains("global buffer")
        ),
        "{:?}",
        check_kernel(&k)
    );
}

/// 16 bytes is four `u32`: two (8 bytes) and six (24 bytes) are whole words and still not a 16-byte multiple.
#[test]
fn eight_and_twenty_four_bytes_are_refused() {
    for elems in [2, 6, 10] {
        let k = kernel(BufferRole::Read, prefetch(at(0, 0), elems));
        assert!(
            matches!(
                check_kernel(&k),
                Err(KernelError::BulkCopyUnsupported { .. })
            ),
            "{elems}"
        );
    }
}

/// The size is a multiple of 16 *bytes* whatever the element width: 16 one-byte, 8 two-byte or 4 four-byte elements make 16
/// bytes (and so do their multiples), while the same counts of another width (8 one-byte, 4 two-byte, 2 four-byte) do not.
#[test]
fn the_size_is_counted_in_bytes_for_every_element_width() {
    let with = |elem: unpopped_vocab::ElementKind, elems: u32| {
        let mut k = kernel(BufferRole::Read, prefetch(at(0, 0), elems));
        k.params[0] = Param::buffer("src", elem, BufferRole::Read, Some(1));
        check_kernel(&k)
    };
    for (elem, ok, bad) in [
        (unpopped_vocab::ElementKind::U8, [16u32, 32], [4u32, 8, 24]),
        (unpopped_vocab::ElementKind::U16, [8, 16], [4, 12, 2]),
        (unpopped_vocab::ElementKind::U32, [4, 8], [1, 2, 6]),
    ] {
        for elems in ok {
            assert_eq!(with(elem, elems), Ok(()), "{elem:?} x {elems}");
        }
        for elems in bad {
            assert!(
                matches!(
                    with(elem, elems),
                    Err(KernelError::BulkCopyUnsupported { .. })
                ),
                "{elem:?} x {elems}"
            );
        }
    }
}

/// The source is a place the checker accepts as any access: a buffer that exists, with one coordinate for a one-dimensional
/// buffer. (Each refusal here is `BadPlace`; the control beside them is the same prefetch of buffer 0 at one coordinate.)
#[test]
fn a_source_place_that_names_no_buffer_or_the_wrong_rank_is_refused() {
    let at_buffer = |buffer: u32, coords: usize| Place::Logical {
        buffer,
        coords: vec![ScalarExpr::ConstInt(0, U32); coords],
    };
    let check = |p: Place| check_kernel(&kernel(BufferRole::Read, prefetch(p, 4)));
    assert_eq!(check(at_buffer(0, 1)), Ok(()));
    assert_eq!(
        check(at_buffer(7, 1)),
        Err(KernelError::BadPlace { buffer: 7 })
    );
    assert_eq!(
        check(at_buffer(0, 2)),
        Err(KernelError::BadPlace { buffer: 0 })
    );
}
