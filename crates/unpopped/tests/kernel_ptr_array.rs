// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A pointer array the host builds** (ROADMAP U104, `docs/design-u9c-place-ptr.md` section 12): `ParamKind::PtrArray` and
//! `PtrExpr::FromArray`. Every buffer holds distinct values (`a[i] = 10 + i`, `b[i] = 100 + i`), so a wrong element of the
//! array, a wrong buffer or a wrong offset shows in the value read.

use unpopped::exec::{LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, PtrExpr, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;
const F32: ElementKind = ElementKind::F32;
const I32: ElementKind = ElementKind::I32;

fn n(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), I32)
}

fn from_array(array: u32, index: i64) -> Stmt {
    Stmt::SetPtr {
        local: 0,
        value: PtrExpr::FromArray {
            array,
            index: n(index),
        },
    }
}

fn via(offset: i64) -> Place {
    Place::Ptr {
        local: 0,
        offset: n(offset),
    }
}

fn out(i: i64) -> Place {
    Place::Logical {
        buffer: 2,
        coords: vec![n(i)],
    }
}

fn read_to(i: i64, offset: i64) -> Vec<Stmt> {
    vec![
        Stmt::Load {
            local: 1,
            place: via(offset),
        },
        Stmt::Store {
            place: out(i),
            value: ScalarExpr::Local(1),
        },
    ]
}

/// `*out(i) = ptr[offset]` in its own block, so the value local can be declared again by the next read.
fn read_to_one(i: i64, offset: i64) -> Stmt {
    Stmt::If {
        cond: n(1),
        then: Block(read_to(i, offset)),
        els: Block(vec![]),
    }
}

/// Parameters `a` (Read), `b` (Read), `out` (ReadWrite), then the pointer array (index 3).
fn kernel(array: Param, ptr_elem: ElementKind, body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "ptr_array",
        U32,
        vec![
            Param::buffer("a", U32, BufferRole::Read, Some(1)),
            Param::buffer("b", U32, BufferRole::Read, Some(1)),
            Param::buffer("out", U32, BufferRole::ReadWrite, Some(1)),
            array,
        ],
        vec![
            LocalDecl::pointer(ptr_elem, MemorySpace::Global),
            LocalDecl::scalar(U32),
        ],
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn array(role: BufferRole, len: u32) -> Param {
    Param::ptr_array("ptrs", U32, role, len)
}

fn run(k: &KernelFn, ptrs: Vec<(u32, i64)>) -> Result<Vec<u8>, KernelTrap> {
    check_kernel(k).map_err(KernelTrap::Malformed)?;
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_u32(&[4], &[10, 11, 12, 13])),
        KernelArg::Buffer(TypedBuffer::from_u32(&[4], &[100, 101, 102, 103])),
        KernelArg::Buffer(TypedBuffer::from_u32(&[3], &[0, 0, 0])),
        KernelArg::PtrArray(ptrs),
    ];
    run_launch(k, &mut args)?;
    let KernelArg::Buffer(o) = &args[2] else {
        unreachable!("a buffer")
    };
    Ok(o.bytes.clone())
}

fn words(w: [u32; 3]) -> Vec<u8> {
    w.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn each_array_element_reaches_its_own_buffer_and_offset() {
    let mut body = vec![from_array(3, 0)];
    body.push(read_to_one(0, 1)); // b[2 + 1]
    body.push(from_array(3, 1));
    body.push(read_to_one(1, 0)); // a[1]
    body.push(read_to_one(2, 2)); // a[1 + 2]
    let k = kernel(array(BufferRole::Read, 2), U32, body);
    assert_eq!(run(&k, vec![(1, 2), (0, 1)]).unwrap(), words([103, 11, 13]));
}

#[test]
fn an_index_past_the_array_traps() {
    let mut body = vec![from_array(3, 2)];
    body.push(read_to_one(0, 0));
    let k = kernel(array(BufferRole::Read, 2), U32, body);
    assert!(matches!(
        run(&k, vec![(0, 0), (1, 0)]),
        Err(KernelTrap::Unsupported(_))
    ));
}

#[test]
fn a_dereference_past_the_named_buffer_traps() {
    let mut body = vec![from_array(3, 0)];
    body.push(read_to_one(0, 0));
    let k = kernel(array(BufferRole::Read, 1), U32, body);
    assert!(run(&k, vec![(0, 3)]).is_ok());
    assert!(run(&k, vec![(0, 4)]).is_err());
}

#[test]
fn an_element_naming_a_non_buffer_or_a_mismatched_array_is_refused_at_launch() {
    let mut body = vec![from_array(3, 0)];
    body.push(read_to_one(0, 0));
    let k = kernel(array(BufferRole::Read, 1), U32, body);
    // parameter 3 is the array itself
    assert!(matches!(
        run(&k, vec![(3, 0)]),
        Err(KernelTrap::ArgMismatch(_))
    ));
    // wrong length
    assert!(matches!(
        run(&k, vec![(0, 0), (1, 0)]),
        Err(KernelTrap::ArgMismatch(_))
    ));
}

#[test]
fn a_write_array_reaches_only_writable_buffers() {
    let body = vec![
        from_array(3, 0),
        Stmt::Store {
            place: via(1),
            value: ScalarExpr::ConstInt(7, U32),
        },
    ];
    let k = kernel(array(BufferRole::Write, 1), U32, body);
    // `out` (2) is the only writable buffer of that element type
    assert_eq!(run(&k, vec![(2, 0)]).unwrap(), words([0, 7, 0]));
    // naming a Read buffer is refused
    assert!(matches!(
        run(&k, vec![(0, 0)]),
        Err(KernelTrap::ArgMismatch(_))
    ));
}

#[test]
fn a_store_through_a_read_array_is_refused_statically() {
    let body = vec![
        from_array(3, 0),
        Stmt::Store {
            place: via(0),
            value: ScalarExpr::ConstInt(7, U32),
        },
    ];
    let k = kernel(array(BufferRole::Read, 1), U32, body);
    assert!(matches!(
        check_kernel(&k),
        Err(KernelError::Pointer {
            local: 0,
            why: "a Store through a pointer that may name a read-only base"
        })
    ));
}

#[test]
fn a_pointee_of_another_element_type_is_refused() {
    let k = kernel(array(BufferRole::Read, 1), F32, vec![from_array(3, 0)]);
    assert!(matches!(
        check_kernel(&k),
        Err(KernelError::Pointer {
            local: 0,
            why: "an array pointer whose element type is not the pointee"
        })
    ));
}

#[test]
fn a_pointer_array_no_buffer_can_satisfy_is_refused() {
    let k = kernel(
        Param::ptr_array("ptrs", F32, BufferRole::Read, 1),
        F32,
        vec![from_array(3, 0)],
    );
    assert!(matches!(
        check_kernel(&k),
        Err(KernelError::Pointer {
            local: 0,
            why: "a pointer array no buffer parameter can satisfy"
        })
    ));
}

#[test]
fn a_set_from_a_buffer_parameter_is_not_an_array() {
    let k = kernel(array(BufferRole::Read, 1), U32, vec![from_array(0, 0)]);
    assert!(matches!(
        check_kernel(&k),
        Err(KernelError::BadPlace { buffer: 0 })
    ));
}
