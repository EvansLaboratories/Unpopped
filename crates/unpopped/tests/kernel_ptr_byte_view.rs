// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`PtrExpr::ByteView`**: a typed view of a byte region held as a pointer value (ROADMAP U19, the `(T*)(bytes + n)` of C). The
//! offset is in bytes and is never rounded or masked: a multiple of the pointee's size is a view, anything else traps when the
//! pointer is set. Expected values are computed from the byte layout, not from the oracle.

use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, PtrBase, PtrExpr, Stmt,
    check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, I64, U8, U32};

fn k(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, I64)
}

fn byte(i: i128, v: i128) -> Stmt {
    Stmt::Store {
        place: Place::Alloc {
            alloc: 0,
            index: k(i),
        },
        value: ScalarExpr::Cast(
            Box::new(ScalarExpr::ConstInt(v, U32)),
            CastSpec {
                to: U8,
                round: RoundMode::NearestEven,
                sat: Saturation::Wrap,
            },
        ),
    }
}

/// One thread, a 16-byte `Shared` allocation holding 0x10, 0x11, ... 0x1F, a `U32` view at `byte_offset`, and `extra` after the
/// view is set; the last statement writes `U32` local 1 to `out[0]`.
fn kernel(
    base_elem: ElementKind,
    space: MemorySpace,
    byte_offset: i128,
    extra: Vec<Stmt>,
) -> KernelFn {
    let mut body: Vec<Stmt> = (0..16).map(|i| byte(i, 0x10 + i)).collect();
    body.push(Stmt::SetPtr {
        local: 0,
        value: PtrExpr::ByteView {
            base: PtrBase::Alloc(0),
            byte_offset: k(byte_offset),
        },
    });
    body.extend(extra);
    body.push(Stmt::Store {
        place: Place::Logical {
            buffer: 0,
            coords: vec![k(0)],
        },
        value: ScalarExpr::Local(1),
    });
    let mut kernel = KernelFn::new(
        "view",
        U32,
        vec![Param::buffer("out", U32, BufferRole::Write, Some(1))],
        vec![
            LocalDecl::pointer(U32, MemorySpace::Shared),
            LocalDecl::scalar(U32),
            LocalDecl::scalar(U8),
        ],
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    kernel.allocs = vec![AllocDecl::new("t", space, base_elem, Extent::Static(16))];
    kernel
}

fn load_at(idx: i128) -> Vec<Stmt> {
    vec![Stmt::Load {
        local: 1,
        place: Place::Ptr {
            local: 0,
            offset: k(idx),
        },
    }]
}

fn run(kernel: &KernelFn) -> Result<u32, KernelTrap> {
    assert_eq!(check_kernel(kernel), Ok(()));
    let mut args = [KernelArg::Buffer(TypedBuffer::new(
        U32,
        vec![1],
        vec![1],
        vec![0; 4],
    ))];
    run_launch(kernel, &mut args)?;
    let KernelArg::Buffer(o) = &args[0] else {
        unreachable!("a buffer")
    };
    Ok(u32::from_le_bytes(o.bytes[..4].try_into().unwrap()))
}

fn word(first: u8) -> u32 {
    u32::from_le_bytes([first, first + 1, first + 2, first + 3])
}

#[test]
fn a_view_reads_whole_elements_at_its_byte_offset() {
    // bytes 4..8 are 0x14..0x17; the element after the view starts at byte 8
    let at = |b, i| run(&kernel(U8, MemorySpace::Shared, b, load_at(i))).unwrap();
    assert_eq!(at(4, 0), word(0x14));
    assert_eq!(at(4, 1), word(0x18));
    assert_eq!(at(0, 3), word(0x1C));
    assert_ne!(at(4, 0), at(8, 0), "a wrong offset or scale shows");
}

#[test]
fn a_store_through_the_view_is_read_back_as_bytes() {
    let store = Stmt::Store {
        place: Place::Ptr {
            local: 0,
            offset: k(1),
        },
        value: ScalarExpr::ConstInt(0x0403_0201, U32),
    };
    // the view starts at byte 4, so element 1 is bytes 8..12: 01 02 03 04 little-endian
    let mut s = vec![store];
    s.push(Stmt::Load {
        local: 2,
        place: Place::Alloc {
            alloc: 0,
            index: k(9),
        },
    });
    s.push(Stmt::Let {
        local: 1,
        init: ScalarExpr::Cast(
            Box::new(ScalarExpr::Local(2)),
            CastSpec {
                to: U32,
                round: RoundMode::NearestEven,
                sat: Saturation::Wrap,
            },
        ),
    });
    assert_eq!(run(&kernel(U8, MemorySpace::Shared, 4, s)).unwrap(), 0x02);
}

#[test]
fn an_offset_that_is_not_a_whole_element_traps_when_the_view_is_made() {
    // the control: 8 is a multiple of 4; 6 and 2 are not, and nothing rounds them
    assert!(run(&kernel(U8, MemorySpace::Shared, 8, load_at(0))).is_ok());
    for bad in [6, 2, 5] {
        let r = run(&kernel(U8, MemorySpace::Shared, bad, load_at(0)));
        assert!(
            matches!(r, Err(KernelTrap::MisalignedAccess { .. })),
            "{bad}: {r:?}"
        );
    }
}

#[test]
fn an_access_past_the_end_traps_where_the_one_before_it_does_not() {
    assert!(run(&kernel(U8, MemorySpace::Shared, 12, load_at(0))).is_ok());
    assert!(run(&kernel(U8, MemorySpace::Shared, 12, load_at(1))).is_err());
}

/// A kernel whose body is the view alone, so the checker's answer is about the view.
fn bare(base_elem: ElementKind, space: MemorySpace) -> KernelFn {
    let mut kernel = kernel(base_elem, space, 4, Vec::new());
    let set = kernel
        .body
        .0
        .iter()
        .find(|s| matches!(s, Stmt::SetPtr { .. }))
        .cloned()
        .unwrap();
    kernel.body = Block(vec![set]);
    kernel
}

#[test]
fn the_checker_names_what_a_view_may_not_be_made_of() {
    let why = |k: &KernelFn| match check_kernel(k) {
        Err(KernelError::Pointer { why, .. }) => why,
        other => panic!("{other:?}"),
    };
    assert_eq!(check_kernel(&bare(U8, MemorySpace::Shared)), Ok(()));
    assert!(why(&bare(U32, MemorySpace::Shared)).contains("not U8 or I8"));
    assert!(why(&bare(U8, MemorySpace::Constant)).contains("constant allocation"));
}
