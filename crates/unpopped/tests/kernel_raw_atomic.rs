// SPDX-License-Identifier: MIT OR Apache-2.0
//! **An atomic through a buffer `Place::Raw`** (ROADMAP U19, "atomic through a pointer"): the interpreter's read-modify-write at a
//! byte offset, aligned and bounds-checked like any raw access, logged as an atomic (so concurrent atomics do not race), at a
//! width the buffer's own element type need not share.

use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    AtomicOp, Block, BufferRole, KernelFn, LocalDecl, MemoryOrder, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;
const U16: ElementKind = ElementKind::U16;

fn raw(off: i64, elem: ElementKind) -> Place {
    Place::Raw {
        buffer: 0,
        byte_offset: ScalarExpr::ConstInt(i128::from(off), ElementKind::I32),
        elem,
    }
}

/// Every thread of `threads` does `old = atomicAdd(raw(off, elem), 1)` and stores `old` to `out[tid]` (buffer 1, U32).
fn counter(threads: u32, off: i64, elem: ElementKind) -> KernelFn {
    let tid = ScalarExpr::Exec(ExecId::ThreadIdx(0));
    let mut k = KernelFn::new(
        "raw_atomic",
        U32,
        vec![
            Param::buffer("counter", U32, BufferRole::ReadWrite, Some(1)),
            Param::buffer("out", U32, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(elem)],
        Block(vec![
            Stmt::AtomicRmw {
                op: AtomicOp::Add,
                place: raw(off, elem),
                value: ScalarExpr::Cast(
                    Box::new(ScalarExpr::ConstInt(1, U32)),
                    unpopped::ir::CastSpec {
                        to: elem,
                        round: unpopped::ir::RoundMode::NearestEven,
                        sat: unpopped::ir::Saturation::Wrap,
                    },
                ),
                old: Some(0),
                order: MemoryOrder::Relaxed,
                scope: Scope::Device,
            },
            Stmt::Store {
                place: Place::Logical {
                    buffer: 1,
                    coords: vec![tid],
                },
                value: ScalarExpr::Cast(
                    Box::new(ScalarExpr::Local(0)),
                    unpopped::ir::CastSpec {
                        to: U32,
                        round: unpopped::ir::RoundMode::NearestEven,
                        sat: unpopped::ir::Saturation::Wrap,
                    },
                ),
            },
        ]),
    );
    k.launch = Some(LaunchShape::new([threads, 1, 1], [1, 1, 1]));
    k
}

fn args(counter_words: &[u32], threads: usize) -> Vec<KernelArg> {
    vec![
        KernelArg::Buffer(TypedBuffer::from_u32(
            &[counter_words.len() as i64],
            counter_words,
        )),
        KernelArg::Buffer(TypedBuffer::from_u32(&[threads as i64], &vec![0; threads])),
    ]
}

fn words(b: &KernelArg) -> Vec<u32> {
    let KernelArg::Buffer(tb) = b else {
        panic!("a buffer")
    };
    tb.bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn eight_threads_through_a_raw_place_hand_out_distinct_old_values() {
    let k = counter(8, 4, U32);
    assert_eq!(check_kernel(&k), Ok(()));
    let mut a = args(&[7, 100, 9, 9], 8);
    run_launch(&k, &mut a).expect("atomics on one word do not race");
    let mut olds = words(&a[1]);
    olds.sort_unstable();
    assert_eq!(
        olds,
        (100..108).collect::<Vec<_>>(),
        "a permutation of the old values"
    );
    // only the word at byte 4 changed
    assert_eq!(words(&a[0]), vec![7, 108, 9, 9]);
}

#[test]
fn a_narrower_access_than_the_buffer_element_touches_only_its_bytes() {
    // U16 add at byte 6: the high half of word 1; the low half and the other words are untouched
    let k = counter(3, 6, U16);
    assert_eq!(check_kernel(&k), Ok(()));
    let mut a = args(&[0, 0x0005_ABCD, 0, 0], 3);
    run_launch(&k, &mut a).expect("runs");
    assert_eq!(words(&a[0]), vec![0, 0x0008_ABCD, 0, 0]);
    let mut olds = words(&a[1]);
    olds.sort_unstable();
    assert_eq!(olds, vec![5, 6, 7]);
}

#[test]
fn a_misaligned_or_out_of_range_raw_atomic_is_a_typed_trap() {
    for off in [2, 6] {
        let mut a = args(&[0; 4], 1);
        assert!(
            matches!(
                run_launch(&counter(1, off, U32), &mut a),
                Err(KernelTrap::MisalignedAccess { .. })
            ),
            "U32 atomic at byte {off}"
        );
    }
    for off in [16, 64, -4] {
        let mut a = args(&[0; 4], 1);
        let r = run_launch(&counter(1, off, U32), &mut a);
        assert!(
            matches!(
                r,
                Err(KernelTrap::OutOfBounds { .. } | KernelTrap::MisalignedAccess { .. })
            ),
            "U32 atomic at byte {off}: {r:?}"
        );
    }
}
