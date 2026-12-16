// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A pointer parameter of a launched entry function** (`ParamKind::Pointer`, `docs/design-pointer-group.md` piece 2a): the launch
//! binds it to a named buffer parameter and an element offset ([`KernelArg::Ptr`]). The pointer states its element type, a
//! stated space and what the function does through it; the binding must name a buffer of that element type whose role allows it.
//! Nothing is placed or chosen from the space.

use unpopped::exec::{ExecId, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;
const G: MemorySpace = MemorySpace::Global;

/// Four threads; `p` (pointer, parameter 0) and `x` (ReadWrite buffer, parameter 1) and `r` (Read buffer, parameter 2);
/// thread `t` stores 5 at `p[t]`.
fn entry(space: MemorySpace, role: BufferRole) -> KernelFn {
    let t = ScalarExpr::Exec(ExecId::ThreadIdx(0));
    KernelFn::new(
        "main",
        U32,
        vec![
            Param::pointer("p", (U32, space), role, 0),
            Param::buffer("x", U32, BufferRole::ReadWrite, Some(1)),
            Param::buffer("r", U32, BufferRole::Read, Some(1)),
        ],
        vec![LocalDecl::pointer(U32, space)],
        Block(vec![Stmt::Store {
            place: Place::Ptr {
                local: 0,
                offset: t.clone(),
            },
            value: ScalarExpr::ConstInt(5, U32),
        }]),
    )
    .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]))
}

fn words(vals: &[u32]) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::from_u32(&[vals.len() as i64], vals))
}

fn run(k: &KernelFn, ptr: KernelArg) -> (Result<(), KernelTrap>, Vec<KernelArg>) {
    let mut args = vec![ptr, words(&[0; 6]), words(&[0; 6])];
    (run_launch(k, &mut args), args)
}

#[test]
fn an_entry_pointer_is_bound_to_a_named_buffer_and_offset() {
    let k = entry(G, BufferRole::ReadWrite);
    assert!(check_kernel(&k).is_ok(), "{:?}", check_kernel(&k));
    let (r, args) = run(&k, KernelArg::Ptr(1, 2));
    assert!(r.is_ok(), "{r:?}");
    let KernelArg::Buffer(x) = &args[1] else {
        panic!("buffer")
    };
    assert_eq!(x.to_f64_vec(), [0.0, 0.0, 5.0, 5.0, 5.0, 5.0], "offset 2");
}

#[test]
fn the_binding_must_name_a_buffer_of_the_pointers_element_and_role() {
    let k = entry(G, BufferRole::ReadWrite);
    // the read-only buffer cannot back a writing pointer
    assert!(matches!(
        run(&k, KernelArg::Ptr(2, 0)).0,
        Err(KernelTrap::ArgMismatch(_))
    ));
    // a parameter that is not a buffer
    assert!(matches!(
        run(&k, KernelArg::Ptr(0, 0)).0,
        Err(KernelTrap::ArgMismatch(_))
    ));
    // no such parameter
    assert!(matches!(
        run(&k, KernelArg::Ptr(9, 0)).0,
        Err(KernelTrap::ArgMismatch(_))
    ));
    // a plain integer is not a pointer argument
    assert!(matches!(
        run(&k, KernelArg::Int(0)).0,
        Err(KernelTrap::ArgMismatch(_))
    ));
}

#[test]
fn a_read_pointer_cannot_store() {
    let k = entry(G, BufferRole::Read);
    // `Read` forbids the store inside the kernel
    assert!(check_kernel(&k).is_err());
}

#[test]
fn an_entry_pointer_in_the_generic_space_is_refused() {
    assert!(check_kernel(&entry(MemorySpace::Generic, BufferRole::ReadWrite)).is_err());
}
