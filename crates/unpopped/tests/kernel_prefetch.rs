// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`Stmt::Prefetch`**, the prefetch of the line holding one element of a global buffer (`prefetch.global.L1`, `.L2`,
//! `.L2::evict_last`, `.L2::evict_normal`; PTX ISA 9.5 9.7.10.16; ROADMAP U101). A hint: the checker admits a readable
//! global buffer element at every level, and the interpreter runs it as nothing, so a kernel with it computes what the
//! kernel without it computes.

use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, PrefetchLevel, Stmt,
    check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;

const LEVELS: [PrefetchLevel; 4] = [
    PrefetchLevel::L1,
    PrefetchLevel::L2,
    PrefetchLevel::L2EvictLast,
    PrefetchLevel::L2EvictNormal,
];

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
        "prefetch",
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

fn prefetch(src: Place, level: PrefetchLevel) -> Option<Stmt> {
    Some(Stmt::Prefetch { src, level })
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
fn a_prefetch_at_every_level_changes_no_value() {
    let without = run(&kernel(BufferRole::Read, None));
    assert_eq!(without[0], 7, "the control computes");
    for level in LEVELS {
        let with = kernel(BufferRole::Read, prefetch(at(0, 3), level));
        assert_eq!(check_kernel(&with), Ok(()), "{level:?}");
        assert_eq!(run(&with), without, "{level:?}");
    }
}

#[test]
fn a_write_only_buffer_cannot_be_prefetched() {
    let k = kernel(BufferRole::Write, prefetch(at(0, 0), PrefetchLevel::L2));
    assert!(matches!(
        check_kernel(&k),
        Err(KernelError::ReadFromWriteOnly { buffer: 0 })
    ));
    // control: the same statement on a readable buffer is admitted
    let ok = kernel(BufferRole::Read, prefetch(at(0, 0), PrefetchLevel::L2));
    assert_eq!(check_kernel(&ok), Ok(()));
}

#[test]
fn a_place_that_is_not_a_buffer_element_is_refused() {
    let k = kernel(
        BufferRole::Read,
        prefetch(
            Place::Alloc {
                alloc: 0,
                index: ScalarExpr::ConstInt(0, U32),
            },
            PrefetchLevel::L1,
        ),
    );
    assert!(check_kernel(&k).is_err());
}
