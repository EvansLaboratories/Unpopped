// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Pointer locals in the serial C** (ROADMAP U9c slice 4): `unpopped-cpu-c` lowers them to native `T*`, compared with
//! the interpreter. Every base holds distinct values and `a` has a nonzero view origin, so a wrong base, a wrong
//! offset or a forgotten origin shows by value; each seeded mutant of the C must change the output.

#[path = "support/cc.rs"]
mod cc;
#[path = "support/kernel_run.rs"]
mod kernel_run;
#[path = "support/launch_run.rs"]
mod launch_run;

use unpopped::backend::Backend;
use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Param, Place, PtrBase, PtrExpr, Stmt,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;
const I32: ElementKind = ElementKind::I32;

fn n(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), I32)
}

fn base(buffer: u32, index: i64) -> PtrExpr {
    PtrExpr::Base {
        base: PtrBase::Buffer(buffer),
        index: n(index),
    }
}

fn set(local: u32, value: PtrExpr) -> Stmt {
    Stmt::SetPtr { local, value }
}

fn via(local: u32, offset: i64) -> Place {
    Place::Ptr {
        local,
        offset: n(offset),
    }
}

/// `out(i) = *(ptr + offset)`, in its own block so the value local 3 can be declared again.
fn read_to(i: i64, local: u32, offset: i64) -> Stmt {
    Stmt::If {
        cond: n(1),
        then: Block(vec![
            Stmt::Load {
                local: 3,
                place: via(local, offset),
            },
            Stmt::Store {
                place: Place::Logical {
                    buffer: 2,
                    coords: vec![n(i)],
                },
                value: ScalarExpr::Local(3),
            },
        ]),
        els: Block(vec![]),
    }
}

/// Parameters `a`, `b` (Read) and `out` (ReadWrite); pointer locals 0..=2 and 4, and the `u32` value local 3.
fn kernel(space: MemorySpace, body: Vec<Stmt>) -> KernelFn {
    let p = LocalDecl::pointer(U32, space);
    KernelFn::new(
        "ptr",
        U32,
        vec![
            Param::buffer("a", U32, BufferRole::Read, Some(1)),
            Param::buffer("b", U32, BufferRole::Read, Some(1)),
            Param::buffer("out", U32, BufferRole::ReadWrite, Some(1)),
        ],
        vec![p, p, p, LocalDecl::scalar(U32), p],
        Block(body),
    )
}

fn args() -> Vec<KernelArg> {
    let buf = |v: &[u32]| TypedBuffer::from_u32(&[v.len() as i64], v);
    // `a` is a view starting two elements into its storage
    let mut a = buf(&[900, 901, 10, 11, 12, 13]);
    a.shape = vec![4];
    a.base_offset = 2;
    vec![
        KernelArg::Buffer(a),
        KernelArg::Buffer(buf(&[100, 101, 102, 103])),
        KernelArg::Buffer(buf(&[0; 4])),
    ]
}

fn mixed() -> KernelFn {
    let select = |cond: i64| PtrExpr::Select {
        cond: n(cond),
        then: 0,
        els: 1,
    };
    let offset = |from: u32, by: i64| PtrExpr::Offset { from, by: n(by) };
    let body = vec![
        set(0, base(0, 1)),
        set(1, base(1, 2)),
        // out of the base's bounds in between is legal
        set(0, offset(0, 40)),
        set(0, offset(0, -39)),
        set(2, select(1)),
        read_to(0, 2, 1), // a[3] = 13
        set(2, select(0)),
        read_to(1, 2, -1), // b[1] = 101
        read_to(2, 0, -2), // a[0] = 10
        set(4, base(2, 1)),
        // a masked store and a plain one through the writable base
        Stmt::MaskedStore {
            place: via(4, 2),
            value: ScalarExpr::ConstInt(7, U32),
            mask: n(1),
        },
    ];
    kernel(MemorySpace::Global, body)
}

#[test]
fn a_pointer_local_is_a_native_c_pointer() {
    let c = CpuC.lower_kernel(&mixed()).expect("lowers").source;
    assert!(c.contains("unsigned int * l0 = 0;"), "{c}");
}

#[test]
fn pointers_into_buffers_agree_with_the_interpreter() {
    kernel_run::agree("ptr_mixed", &mixed(), args());
}

#[test]
fn seeded_mutants_of_the_pointer_code_change_the_output() {
    let k = mixed();
    let Some(good) = kernel_run::run_c("ptr_control", &k, &args()) else {
        return;
    };
    let mutants = [
        ("origin", "(b0 + b0_base)", "(b0 + 0)"),
        ("wrong_base", "(b1 + b1_base)", "(b0 + b0_base)"),
        ("select_arms", "? l0 : l1", "? l1 : l0"),
        ("offset", "(((int)(40LL)))", "(((int)(41LL)))"),
    ];
    for (tag, from, to) in mutants {
        let bad = kernel_run::run_c_mutated(&format!("ptr_{tag}"), &k, &args(), |src| {
            assert!(src.contains(from), "{tag}: anchor {from} not in\n{src}");
            src.replace(from, to)
        })
        .expect("the control compiled");
        assert_eq!(bad.status, 0, "{tag}");
        assert_ne!(bad.outs, good.outs, "{tag} was not caught");
    }
}

#[test]
fn a_pointer_into_each_threads_private_array_agrees() {
    let id = ScalarExpr::Exec(unpopped::exec::ExecId::ThreadIdx(0));
    let into = |index: ScalarExpr| Place::Alloc { alloc: 0, index };
    let body = vec![
        Stmt::Store {
            place: into(n(2)),
            value: id.clone(),
        },
        set(
            0,
            PtrExpr::Base {
                base: PtrBase::Alloc(0),
                index: n(1),
            },
        ),
        Stmt::Load {
            local: 3,
            place: via(0, 1),
        },
        Stmt::Store {
            place: Place::Logical {
                buffer: 2,
                coords: vec![id],
            },
            value: ScalarExpr::Local(3),
        },
    ];
    let mut k = kernel(MemorySpace::Private, body)
        .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]))
        .with_allocs(vec![AllocDecl::new(
            "t",
            MemorySpace::Private,
            U32,
            Extent::Static(4),
        )]);
    k.locals[1] = LocalDecl::scalar(U32);
    k.locals[2] = LocalDecl::scalar(U32);
    k.locals[4] = LocalDecl::scalar(U32);
    let mut want = args();
    run_launch(&k, &mut want).expect("the interpreter finishes");
    assert_eq!(
        launch_run::written(&k, &want).0[0],
        [0u32, 1, 2, 3]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>()
    );
    launch_run::agree_launch("ptr_private", &k, args());
}

/// ROADMAP U87: thread 0's `Generic` pointer lands in `Shared`, every other thread's in a buffer. `swap` reverses that.
fn generic(swap: bool) -> KernelFn {
    let mut k = kernel(MemorySpace::Generic, generic_body(swap))
        .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]))
        .with_allocs(vec![AllocDecl::new(
            "t",
            MemorySpace::Shared,
            U32,
            Extent::Static(4),
        )]);
    k.locals[0] = LocalDecl::pointer(U32, MemorySpace::Global);
    k.locals[1] = LocalDecl::pointer(U32, MemorySpace::Shared);
    k.locals[4] = LocalDecl::scalar(U32);
    k
}

fn generic_body(swap: bool) -> Vec<Stmt> {
    let id = ScalarExpr::Exec(unpopped::exec::ExecId::ThreadIdx(0));
    let from = |base| PtrExpr::Base { base, index: n(0) };
    let (then, els) = if swap { (1, 0) } else { (0, 1) };
    let out = Place::Logical {
        buffer: 2,
        coords: vec![id.clone()],
    };
    vec![
        Stmt::Store {
            place: Place::Alloc {
                alloc: 0,
                index: id.clone(),
            },
            value: id.clone(),
        },
        Stmt::barrier(unpopped::exec::Scope::Block),
        set(0, from(PtrBase::Buffer(1))),
        set(1, from(PtrBase::Alloc(0))),
        set(
            2,
            PtrExpr::Select {
                cond: id.clone(),
                then,
                els,
            },
        ),
        Stmt::Load {
            local: 3,
            place: Place::Ptr {
                local: 2,
                offset: id,
            },
        },
        Stmt::Store {
            place: out,
            value: ScalarExpr::Local(3),
        },
    ]
}

#[test]
fn a_pointer_decided_at_run_time_agrees_with_the_interpreter() {
    for (tag, swap, expected) in [
        ("ptr_generic", false, [0u32, 101, 102, 103]),
        ("ptr_generic_swapped", true, [100, 1, 2, 3]),
    ] {
        let k = generic(swap);
        let mut want = args();
        run_launch(&k, &mut want).expect("the interpreter finishes");
        let bytes: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(launch_run::written(&k, &want).0[0], bytes, "{tag}");
        launch_run::agree_launch(tag, &k, args());
    }
}
