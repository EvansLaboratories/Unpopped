// SPDX-License-Identifier: MIT OR Apache-2.0
//! The rules of an entry function's pointer parameter, each on a kernel that is otherwise accepted: the spaces a launch can
//! bind, the element type and the role of the buffer a binding names, the pointer's own local, and a `restrict` buffer named by
//! a pointer or a struct's pointer field.

use unpopped::exec::{LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, StructField, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{F32, U32};

const G: MemorySpace = MemorySpace::Global;

fn word_buffers() -> Vec<Param> {
    vec![
        Param::buffer("rw", U32, BufferRole::ReadWrite, Some(1)),
        Param::buffer("r", U32, BufferRole::Read, Some(1)),
        Param::buffer("w", U32, BufferRole::Write, Some(1)),
        Param::buffer("f", F32, BufferRole::ReadWrite, Some(1)),
    ]
}

/// Parameter 0 is a pointer in `space` used as `role` (a store when it writes, a load otherwise) through local 1, local 0 being
/// an unrelated scalar; parameters 1 to 4 are the buffers `rw`, `r`, `w` (U32) and `f` (F32). One thread.
fn entry(space: MemorySpace, role: BufferRole) -> KernelFn {
    let place = Place::Ptr {
        local: 1,
        offset: ScalarExpr::ConstInt(0, U32),
    };
    let use_it = if role != BufferRole::Read {
        Stmt::Store {
            place,
            value: ScalarExpr::ConstInt(7, U32),
        }
    } else {
        Stmt::Load { local: 0, place }
    };
    let mut params = vec![Param::pointer("p", (U32, space), role, 1)];
    params.extend(word_buffers());
    KernelFn::new(
        "main",
        U32,
        params,
        vec![LocalDecl::scalar(U32), LocalDecl::pointer(U32, space)],
        Block(vec![use_it]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn words(v: &[u32]) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::from_u32(&[v.len() as i64], v))
}

fn args(ptr: KernelArg) -> Vec<KernelArg> {
    vec![
        ptr,
        words(&[0; 2]),
        words(&[0; 2]),
        words(&[0; 2]),
        KernelArg::Buffer(TypedBuffer::from_f32(&[2], &[0.0; 2])),
    ]
}

fn launch(k: &KernelFn, ptr: KernelArg) -> (Result<(), KernelTrap>, Vec<KernelArg>) {
    let mut a = args(ptr);
    (run_launch(k, &mut a), a)
}

#[test]
fn only_global_and_constant_pointers_are_bound_by_a_launch() {
    // controls: each admitted space, used as it can be (a Constant pointer only reads)
    assert_eq!(check_kernel(&entry(G, BufferRole::ReadWrite)), Ok(()));
    assert_eq!(
        check_kernel(&entry(MemorySpace::Constant, BufferRole::Read)),
        Ok(())
    );
    for space in [
        MemorySpace::Shared,
        MemorySpace::Private,
        MemorySpace::ClusterShared,
        MemorySpace::Generic,
    ] {
        let err = check_kernel(&entry(space, BufferRole::Read)).expect_err("refused");
        let text = format!("{err:?}");
        assert!(text.contains("cannot bind"), "{space:?}: {text}");
    }
}

#[test]
fn a_binding_names_a_buffer_of_the_pointers_element_type_and_a_role_that_allows_its_use() {
    let writing = entry(G, BufferRole::ReadWrite);
    let reading = entry(G, BufferRole::Read);
    let mismatch = |r: Result<(), KernelTrap>, what: &str| {
        assert!(
            matches!(r, Err(KernelTrap::ArgMismatch(_))),
            "{what}: {r:?}"
        );
    };
    // controls: the buffers that do back each
    assert!(launch(&writing, KernelArg::Ptr(1, 0)).0.is_ok());
    assert!(
        launch(&reading, KernelArg::Ptr(1, 0)).0.is_ok(),
        "read through a ReadWrite buffer"
    );
    assert!(
        launch(&reading, KernelArg::Ptr(2, 0)).0.is_ok(),
        "read through a Read buffer"
    );
    // the element type is the pointer's
    mismatch(
        launch(&writing, KernelArg::Ptr(4, 0)).0,
        "an F32 buffer for a U32 pointer",
    );
    // a reading pointer needs a buffer that reads
    mismatch(
        launch(&reading, KernelArg::Ptr(3, 0)).0,
        "a Write buffer for a reading pointer",
    );
    // a writing pointer needs a buffer that writes
    mismatch(
        launch(&writing, KernelArg::Ptr(2, 0)).0,
        "a Read buffer for a writing pointer",
    );
}

#[test]
fn the_binding_reaches_the_pointers_own_local() {
    let (r, a) = launch(&entry(G, BufferRole::ReadWrite), KernelArg::Ptr(1, 1));
    assert!(r.is_ok(), "{r:?}");
    let KernelArg::Buffer(rw) = &a[1] else {
        panic!("buffer")
    };
    assert_eq!(
        rw.to_f64_vec(),
        [0.0, 7.0],
        "stored through local 1 at offset 1"
    );
}

fn with_struct_pointer() -> KernelFn {
    KernelFn::new(
        "main",
        U32,
        vec![
            Param::structure(
                "s",
                vec![StructField::pointer(
                    "dst",
                    U32,
                    (G, BufferRole::ReadWrite),
                    0,
                )],
            ),
            Param::buffer("rw", U32, BufferRole::ReadWrite, Some(1)),
        ],
        vec![LocalDecl::pointer(U32, G)],
        Block(vec![Stmt::Store {
            place: Place::Ptr {
                local: 0,
                offset: ScalarExpr::ConstInt(0, U32),
            },
            value: ScalarExpr::ConstInt(7, U32),
        }]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

#[test]
fn a_restrict_buffer_may_not_be_named_by_a_pointer_or_a_structs_pointer_field() {
    let restrict_pointer = entry(G, BufferRole::ReadWrite).with_restrict(1);
    let aliased = launch(&restrict_pointer, KernelArg::Ptr(1, 0)).0;
    assert_eq!(aliased, Err(KernelTrap::RestrictAliased { param: 1 }));
    // control: a restrict buffer that nothing names
    assert!(
        launch(
            &entry(G, BufferRole::ReadWrite).with_restrict(2),
            KernelArg::Ptr(1, 0)
        )
        .0
        .is_ok()
    );

    let k = with_struct_pointer();
    let run = |k: &KernelFn| {
        let mut a = vec![
            KernelArg::Struct(vec![KernelArg::Ptr(1, 0)]),
            words(&[0; 2]),
        ];
        run_launch(k, &mut a)
    };
    assert_eq!(run(&k), Ok(()), "control: no restrict");
    assert_eq!(
        run(&k.with_restrict(1)),
        Err(KernelTrap::RestrictAliased { param: 1 })
    );
}
