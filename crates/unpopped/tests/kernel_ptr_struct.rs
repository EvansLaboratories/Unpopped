// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A by-value struct with pointer fields** (`ParamKind::Struct` with a [`StructField::pointer`] field, filled by a
//! `CallArg::Group`; `docs/design-pointer-group.md` piece 3a). Each pointer field states its element type, the space it is declared
//! in and what the callee does through it; the call checks every pointer field as it checks a pointer parameter. Nothing is rewritten
//! by the check, and the struct is never stored or launched with.

use unpopped::effects::module_effects;
use unpopped::exec::{ExecId, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, CallArg, GroupKind, KernelError, KernelFn, LocalDecl, LocalGroup, Module,
    Param, Place, PtrBase, PtrExpr, Stmt, StructField, check_module,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch_module;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;
const G: MemorySpace = MemorySpace::Global;

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn ptr(local: u32, buffer: u32) -> Stmt {
    Stmt::SetPtr {
        local,
        value: PtrExpr::Base {
            base: PtrBase::Buffer(buffer),
            index: tid(),
        },
    }
}

fn via(local: u32) -> Place {
    Place::Ptr {
        local,
        offset: ScalarExpr::ConstInt(0, ElementKind::I32),
    }
}

fn group() -> LocalGroup {
    LocalGroup::new(
        "s",
        GroupKind::Struct {
            field_names: vec!["dst".into(), "src".into(), "n".into()],
        },
        vec![0, 1, 2],
    )
}

/// The entry: four threads; `x` (ReadWrite) and `r` (Read); local 0 points into `x`, 1 into `r`, 2 is `5`. The group is `(0, 1, 2)`.
fn entry(src_buffer: u32, role_of_x: BufferRole, args: Vec<CallArg>) -> KernelFn {
    let p = LocalDecl::pointer(U32, G);
    let p2 = LocalDecl::scalar(U32);
    KernelFn::new(
        "main",
        U32,
        vec![
            Param::buffer("x", U32, role_of_x, Some(1)),
            Param::buffer("r", U32, BufferRole::Read, Some(1)),
        ],
        vec![p, p, p2],
        Block(vec![
            ptr(0, 0),
            ptr(1, src_buffer),
            Stmt::Let {
                local: 2,
                init: ScalarExpr::ConstInt(5, U32),
            },
            Stmt::Call {
                callee: 1,
                args,
                result: None,
            },
        ]),
    )
    .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]))
    .with_group(group())
}

/// `fill(s)`: `*s.dst = *s.src + s.n`, with the roles given.
fn fill(dst_role: BufferRole, src_role: BufferRole, src_space: MemorySpace) -> KernelFn {
    KernelFn::new(
        "fill",
        U32,
        vec![Param::structure(
            "s",
            vec![
                StructField::pointer("dst", U32, (G, dst_role), 0),
                StructField::pointer("src", U32, (src_space, src_role), 1),
                StructField::new("n", U32, 2),
            ],
        )],
        vec![
            LocalDecl::pointer(U32, G),
            LocalDecl::pointer(U32, src_space),
            LocalDecl::scalar(U32),
            LocalDecl::scalar(U32),
        ],
        Block(vec![
            Stmt::Load {
                local: 3,
                place: via(1),
            },
            Stmt::Store {
                place: via(0),
                value: ScalarExpr::Add(
                    Box::new(ScalarExpr::Local(3)),
                    Box::new(ScalarExpr::Local(2)),
                ),
            },
        ]),
    )
}

fn words(vals: &[u32]) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::from_u32(&[vals.len() as i64], vals))
}

fn module(x_role: BufferRole, callee: KernelFn) -> Module {
    Module::new(vec![entry(1, x_role, vec![CallArg::Group(0)]), callee])
}

#[test]
fn a_callee_reads_and_writes_through_the_pointer_fields() {
    let m = module(
        BufferRole::ReadWrite,
        fill(BufferRole::ReadWrite, BufferRole::Read, G),
    );
    let mut args = vec![words(&[0; 4]), words(&[1, 2, 3, 4])];
    run_launch_module(&m, 0, &mut args).expect("runs");
    let KernelArg::Buffer(x) = &args[0] else {
        unreachable!()
    };
    assert_eq!(x.to_f64_vec(), [6.0, 7.0, 8.0, 9.0], "src + n, per thread");
}

#[test]
fn the_effects_of_a_callee_land_on_what_each_field_names() {
    let m = module(
        BufferRole::ReadWrite,
        fill(BufferRole::ReadWrite, BufferRole::Read, G),
    );
    let e = module_effects(&m, 0).expect("effects");
    let (r, w) = (e.reads.len(), e.writes.len());
    assert_eq!((r, w), (1, 1), "reads {:?} writes {:?}", e.reads, e.writes);
    assert_ne!(e.reads, e.writes, "the field's memories are told apart");
}

#[test]
fn a_field_cannot_be_passed_a_read_only_buffer_the_callee_writes() {
    // the destination field points into `r`, which is read-only
    let m = Module::new(vec![
        {
            let mut k = entry(1, BufferRole::ReadWrite, vec![CallArg::Group(0)]);
            // swap: local 0 (dst) names `r`
            k.body.0[0] = ptr(0, 1);
            k
        },
        fill(BufferRole::ReadWrite, BufferRole::Read, G),
    ]);
    let err = check_module(&m, 0).expect_err("refused");
    assert!(
        matches!(err, KernelError::CallArgMismatch { .. }),
        "{err:?}"
    );
}

#[test]
fn a_field_in_another_space_than_the_pointer_is_refused() {
    let m = module(
        BufferRole::ReadWrite,
        fill(
            BufferRole::ReadWrite,
            BufferRole::Read,
            MemorySpace::Constant,
        ),
    );
    let err = check_module(&m, 0).expect_err("refused");
    assert!(
        matches!(err, KernelError::CallArgMismatch { .. }),
        "{err:?}"
    );
}

#[test]
fn a_generic_pointer_field_is_refused_by_name() {
    let m = module(
        BufferRole::ReadWrite,
        fill(
            BufferRole::ReadWrite,
            BufferRole::Read,
            MemorySpace::Generic,
        ),
    );
    let err = check_module(&m, 0).expect_err("refused");
    // the caller's pointer is Global, so the call is refused for the space before the callee's own declaration is read
    assert!(
        matches!(
            err,
            KernelError::Pointer { .. } | KernelError::CallArgMismatch { .. }
        ),
        "{err:?}"
    );
}

#[test]
fn a_function_nothing_calls_takes_a_stated_space_pointer_field_bound_at_launch() {
    // the launch binds it to a named buffer and offset (`kernel_entry_pointer.rs`); a space no launch can bind is still refused
    let m = Module::new(vec![fill(BufferRole::ReadWrite, BufferRole::Read, G)]);
    check_module(&m, 0).expect("accepted");
}

#[test]
fn scalar_values_do_not_fill_a_struct_with_a_pointer_field() {
    let vals = vec![
        ScalarExpr::ConstInt(0, U32),
        ScalarExpr::ConstInt(0, U32),
        ScalarExpr::ConstInt(0, U32),
    ];
    let m = module(
        BufferRole::ReadWrite,
        fill(BufferRole::ReadWrite, BufferRole::Read, G),
    );
    let mut m2 = m.clone();
    m2.fns[0] = entry(1, BufferRole::ReadWrite, vec![CallArg::Struct(vals)]);
    let err = check_module(&m2, 0).expect_err("refused");
    assert!(
        matches!(err, KernelError::CallArgMismatch { .. }),
        "{err:?}"
    );
}

#[test]
fn a_group_of_pointers_is_only_a_struct() {
    let mut e = entry(1, BufferRole::ReadWrite, vec![CallArg::Group(0)]);
    e.groups[0] = LocalGroup::new("o", GroupKind::Optional, vec![0, 1]);
    let m = Module::new(vec![e, fill(BufferRole::ReadWrite, BufferRole::Read, G)]);
    let err = check_module(&m, 0).expect_err("refused");
    assert!(matches!(err, KernelError::LocalGroup { .. }), "{err:?}");
}

#[test]
fn a_struct_with_a_pointer_field_has_no_launch_layout() {
    let f = fill(BufferRole::ReadWrite, BufferRole::Read, G);
    let err =
        unpopped::kernel_interface::ParamsBlock::of_struct(&f.params[0]).expect_err("no layout");
    assert!(err.to_string().contains("pointer"), "{err}");
}

/// A pointer member of the caller's group for a field the callee declares as a plain value, and a group of pointers that
/// is not a struct, each refused in its own words.
#[test]
fn the_group_rules_name_themselves() {
    let scalar_fields = KernelFn::new(
        "fill",
        U32,
        vec![Param::structure(
            "s",
            vec![
                StructField::new("dst", U32, 0),
                StructField::new("src", U32, 1),
                StructField::new("n", U32, 2),
            ],
        )],
        vec![LocalDecl::scalar(U32); 3],
        Block(vec![]),
    );
    match check_module(&module(BufferRole::ReadWrite, scalar_fields), 0) {
        Err(KernelError::CallArgMismatch { what, .. }) => {
            assert!(what.contains("not a pointer"), "{what:?}");
        }
        other => panic!("expected a mismatch for a pointer member of a value field: {other:?}"),
    }
    let mut e = entry(1, BufferRole::ReadWrite, vec![CallArg::Group(0)]);
    e.groups[0] = LocalGroup::new("o", GroupKind::Optional, vec![0, 1]);
    let m = Module::new(vec![e, fill(BufferRole::ReadWrite, BufferRole::Read, G)]);
    let text = format!("{:?}", check_module(&m, 0).expect_err("refused"));
    assert!(text.contains("not a struct"), "{text}");
}
