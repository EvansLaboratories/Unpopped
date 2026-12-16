// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`Place::PtrBytes`: a typed read through a byte pointer** (ROADMAP U107). `Load` takes it and reads `elem` at a byte offset of the
//! pointer's own position, as written; a store, a masked access and an atomic through it are refused by name; a misaligned or an
//! out-of-range read is a typed trap. Oracle values with a 2-byte and a 4-byte element.

use unpopped::exec::{LaunchShape, MemorySpace};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, PtrBase, PtrExpr, Stmt,
    check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{F32, I64, U8, U16, U32};

fn c(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, I64)
}

/// `p = &data[start]` (a `U8` pointer), then `body`.
fn kernel(start: i128, mut body: Vec<Stmt>) -> KernelFn {
    let mut stmts = vec![Stmt::SetPtr {
        local: 0,
        value: PtrExpr::Base {
            base: PtrBase::Buffer(1),
            index: c(start),
        },
    }];
    stmts.append(&mut body);
    KernelFn::new(
        "k",
        F32,
        vec![
            Param::buffer("out", F32, BufferRole::Write, Some(1)),
            Param::buffer("data", U8, BufferRole::Read, Some(1)),
        ],
        vec![
            LocalDecl::pointer(U8, MemorySpace::Global),
            LocalDecl::scalar(U32),
            LocalDecl::scalar(U16),
        ],
        Block(stmts),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn read(local: u32, byte_offset: i128, elem: unpopped_vocab::ElementKind) -> Stmt {
    Stmt::Load {
        local,
        place: Place::PtrBytes {
            local: 0,
            byte_offset: c(byte_offset),
            elem,
        },
    }
}

fn run(k: &KernelFn) -> Result<f64, unpopped::oracle::kernel_eval::KernelTrap> {
    let data: Vec<u8> = (0u8..16).collect();
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
        KernelArg::Buffer(TypedBuffer::new(U8, vec![16], vec![1], data)),
    ];
    run_launch(k, &mut args)?;
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    Ok(o.to_f64_vec()[0])
}

fn store_local(local: u32) -> Stmt {
    Stmt::Store {
        place: Place::Logical {
            buffer: 0,
            coords: vec![c(0)],
        },
        value: ScalarExpr::Cast(
            Box::new(ScalarExpr::Local(local)),
            CastSpec {
                to: F32,
                round: RoundMode::NearestEven,
                sat: Saturation::Wrap,
            },
        ),
    }
}

#[test]
fn a_load_reads_the_element_at_the_byte_offset_of_the_pointer() {
    // pointer at byte 4; 4 bytes at byte offset 4 are bytes 8..12: 0x0b0a0908 = 185207048, which an f32 output holds as 185207040
    let k = kernel(4, vec![read(1, 4, U32), store_local(1)]);
    assert_eq!(check_kernel(&k), Ok(()));
    assert_eq!(run(&k).expect("runs"), 185_207_040.0);
    // a 2-byte element, pointer at byte 2: bytes 6..8 are 0x0706
    let k = kernel(2, vec![read(2, 4, U16), store_local(2)]);
    assert_eq!(run(&k).expect("runs"), f64::from(0x0706u16));
}

#[test]
fn a_misaligned_or_out_of_range_read_is_a_trap_never_a_rounded_offset() {
    // control: byte 8 is a multiple of 4
    assert!(run(&kernel(0, vec![read(1, 8, U32), store_local(1)])).is_ok());
    assert!(
        run(&kernel(0, vec![read(1, 6, U32), store_local(1)])).is_err(),
        "misaligned"
    );
    assert!(
        run(&kernel(0, vec![read(1, 16, U32), store_local(1)])).is_err(),
        "past the end"
    );
}

#[test]
fn only_a_load_takes_the_place() {
    let place = || Place::PtrBytes {
        local: 0,
        byte_offset: c(0),
        elem: U32,
    };
    let store = Stmt::Store {
        place: place(),
        value: ScalarExpr::ConstInt(1, U32),
    };
    let masked = Stmt::MaskedLoad {
        local: 1,
        place: place(),
        mask: ScalarExpr::ConstInt(1, U32),
        fill: ScalarExpr::ConstInt(0, U32),
    };
    for (what, st) in [("a store", store), ("a masked load", masked)] {
        let r = check_kernel(&kernel(0, vec![st]));
        assert!(
            matches!(
                r,
                Err(KernelError::Pointer { .. }
                    | KernelError::ReadFromWriteOnly { .. }
                    | KernelError::WriteToReadOnly { .. })
            ),
            "{what}: {r:?}"
        );
    }
}

/// A refusal is the pointer rule that names it, not whichever error the kernel meets first.
fn pointer_refusal(k: &KernelFn) -> &'static str {
    match check_kernel(k) {
        Err(KernelError::Pointer { why, .. }) => why,
        other => panic!("want a pointer refusal, got {other:?}"),
    }
}

#[test]
fn an_element_that_is_not_a_whole_number_of_bytes_is_refused() {
    // the read lands in a local the element fits, so no other rule is in the way
    let mut k = kernel(0, vec![read(1, 0, unpopped_vocab::ElementKind::I4)]);
    k.locals[1] = LocalDecl::scalar(unpopped_vocab::ElementKind::I4);
    assert!(
        pointer_refusal(&k).contains("whole number of bytes"),
        "{k:?}"
    );
    // the control: a whole-byte element through the same kernel shape is admitted
    assert_eq!(
        check_kernel(&kernel(0, vec![read(1, 0, U32), store_local(1)])),
        Ok(())
    );
}

/// The pointer's own position is in elements of its pointee: a `U32` pointer at element 1 is at byte 4, and a 2-byte read 2
/// bytes on is bytes 6..8, where a byte-pointer at the same start would read bytes 3..5.
#[test]
fn a_wider_pointee_scales_the_pointers_own_position() {
    let mut k = kernel(
        1,
        vec![
            Stmt::Load {
                local: 2,
                place: Place::PtrBytes {
                    local: 0,
                    byte_offset: c(2),
                    elem: U16,
                },
            },
            store_local(2),
        ],
    );
    k.locals[0] = LocalDecl::pointer(U32, MemorySpace::Global);
    k.params[1] = Param::buffer("data", U32, BufferRole::Read, Some(1));
    assert_eq!(check_kernel(&k), Ok(()));
    // sixteen bytes 0..16 as four u32 words
    let data: Vec<u8> = (0u8..16).collect();
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
        KernelArg::Buffer(TypedBuffer::new(U32, vec![4], vec![1], data)),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    assert_eq!(o.to_f64_vec()[0], f64::from(0x0706u16));
}

#[test]
fn the_pointer_the_offset_and_the_scope_are_each_checked() {
    let at_zero = |local: u32, byte_offset: ScalarExpr| Stmt::Load {
        local: 1,
        place: Place::PtrBytes {
            local,
            byte_offset,
            elem: U32,
        },
    };
    // the control: a set pointer, an integer offset
    assert_eq!(check_kernel(&kernel(0, vec![at_zero(0, c(0))])), Ok(()));
    // a local that is not a pointer
    assert!(
        pointer_refusal(&kernel(0, vec![at_zero(1, c(0))])).contains("not declared as a pointer")
    );
    // a pointer read before it is declared by its first set
    let mut early = kernel(0, vec![]);
    early.body.0 = vec![at_zero(0, c(0))];
    assert_eq!(
        check_kernel(&early),
        Err(KernelError::UseBeforeLet { local: 0 })
    );
    // an offset that is not an integer
    assert!(
        pointer_refusal(&kernel(0, vec![at_zero(0, ScalarExpr::Const(1.0))])).contains("integer")
    );
}

#[test]
fn a_read_of_a_write_only_buffer_through_the_pointer_is_refused() {
    let mut k = kernel(0, vec![read(1, 0, U32), store_local(1)]);
    k.params[1] = Param::buffer("data", U8, BufferRole::Write, Some(1));
    assert!(
        pointer_refusal(&k).contains("write-only base"),
        "{:?}",
        check_kernel(&k)
    );
    assert!(run(&k).is_err(), "and the launch does not run it");
}
