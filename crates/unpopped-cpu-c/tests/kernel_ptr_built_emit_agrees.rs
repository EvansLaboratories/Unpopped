// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Pointers built inside a kernel, in the serial C** (ROADMAP U104): `unpopped-cpu-c` lowers a pointer array to an
//! array of native `T*` and pointer and integer conversion to native casts, compared with the interpreter. Every
//! element read holds a distinct value and `a` has a nonzero view origin; each seeded mutant of the C must change the
//! output.

#[path = "support/cc.rs"]
mod cc;
#[path = "support/kernel_run.rs"]
mod kernel_run;
#[path = "support/launch_run.rs"]
mod launch_run;

use unpopped::Backend;
use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Param, Place, PtrBase, PtrExpr, Stmt,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;
const I32: ElementKind = ElementKind::I32;
const U64: ElementKind = ElementKind::U64;

fn n(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), I32)
}

fn set(local: u32, value: PtrExpr) -> Stmt {
    Stmt::SetPtr { local, value }
}

fn base(local: u32, base: PtrBase, index: i64) -> Stmt {
    set(
        local,
        PtrExpr::Base {
            base,
            index: n(index),
        },
    )
}

/// `out(i) = *ptr`, in its own block so the value local can be declared again.
fn read_to(i: ScalarExpr, ptr: u32) -> Stmt {
    Stmt::If {
        cond: n(1),
        then: Block(vec![
            Stmt::Load {
                local: 5,
                place: Place::Ptr {
                    local: ptr,
                    offset: n(0),
                },
            },
            Stmt::Store {
                place: Place::Logical {
                    buffer: 2,
                    coords: vec![i],
                },
                value: ScalarExpr::Local(5),
            },
        ]),
        els: Block(vec![]),
    }
}

/// Pointer locals 0..=2, a two-element pointer array 3, a `u64` 4 and a `u32` 5; `a`, `b` (Read), `out`.
fn kernel(space: MemorySpace, to: [ScalarExpr; 2], src: [PtrBase; 2], shift: i64) -> KernelFn {
    let [index, second] = to;
    let p = LocalDecl::pointer(U32, space);
    let element = |i: ScalarExpr| PtrExpr::Element { array: 3, index: i };
    let store = |i: i64, from: u32| Stmt::StorePtr {
        array: 3,
        index: n(i),
        from,
    };
    let body = vec![
        base(0, src[0], 1),
        base(1, src[1], 2),
        store(0, 0),
        store(1, 1),
        set(2, element(n(1))),
        read_to(index, 2),
        set(2, element(n(0))),
        Stmt::PtrToInt { local: 4, from: 2 },
        set(
            2,
            PtrExpr::FromInt {
                value: ScalarExpr::Add(
                    Box::new(ScalarExpr::Local(4)),
                    Box::new(ScalarExpr::ConstInt(i128::from(shift * 4), U64)),
                ),
            },
        ),
        read_to(second, 2),
    ];
    KernelFn::new(
        "built",
        U32,
        vec![
            Param::buffer("a", U32, BufferRole::Read, Some(1)),
            Param::buffer("b", U32, BufferRole::Read, Some(1)),
            Param::buffer("out", U32, BufferRole::ReadWrite, Some(1)),
        ],
        vec![
            p,
            p,
            p,
            LocalDecl::pointer_array(U32, space, 2),
            LocalDecl::scalar(U64),
            LocalDecl::scalar(U32),
        ],
        Block(body),
    )
}

fn args() -> Vec<KernelArg> {
    let buf = |v: &[u32]| TypedBuffer::from_u32(&[v.len() as i64], v);
    // `a` is a view starting two elements into its storage
    let mut a = buf(&[900, 901, 10, 11, 12, 13]);
    a.base_offset = 2;
    a.shape = vec![4];
    vec![
        KernelArg::Buffer(a),
        KernelArg::Buffer(buf(&[100, 101, 102, 103])),
        KernelArg::Buffer(buf(&[0; 8])),
    ]
}

fn serial() -> KernelFn {
    let src = [PtrBase::Buffer(0), PtrBase::Buffer(1)];
    kernel(MemorySpace::Global, [n(0), n(4)], src, 2)
}

/// The array is native pointers, not (buffer, offset) pairs.
#[test]
fn the_c_declares_an_array_of_native_pointers() {
    let g = CpuC.lower_kernel(&serial()).expect("lowers");
    assert!(g.source.contains("unsigned int * l3[2]"), "{}", g.source);
}

#[test]
fn a_pointer_array_and_an_address_agree_with_the_interpreter() {
    kernel_run::agree("built_serial", &serial(), args());
}

#[test]
fn seeded_mutants_of_the_array_and_address_code_change_the_output() {
    let k = serial();
    let Some(good) = kernel_run::run_c("built_control", &k, &args()) else {
        return;
    };
    let mutants = [
        (
            "element",
            "*)l3[(long long)(((int)(1LL)))]",
            "*)l3[(long long)(((int)(0LL)))]",
        ),
        (
            "stored",
            "l3[(long long)(((int)(1LL)))] = l1;",
            "l3[(long long)(((int)(1LL)))] = l0;",
        ),
        (
            "address",
            "(unsigned long long)l2)",
            "(unsigned long long)l1)",
        ),
    ];
    for (tag, from, to) in mutants {
        let bad = kernel_run::run_c_mutated(&format!("built_{tag}"), &k, &args(), |src| {
            assert!(src.contains(from), "{tag}: anchor {from} not in\n{src}");
            src.replacen(from, to, 1)
        })
        .expect("the control compiled");
        assert_eq!(bad.status, 0, "{tag}");
        assert_ne!(bad.outs, good.outs, "{tag} was not caught");
    }
}

#[test]
fn each_threads_array_of_pointers_into_its_private_memory_agrees() {
    let id = ScalarExpr::Exec(unpopped::exec::ExecId::ThreadIdx(0));
    let src = [PtrBase::Alloc(0), PtrBase::Buffer(1)];
    let four = Box::new(ScalarExpr::ConstInt(4, U32));
    let to = [id.clone(), ScalarExpr::Add(Box::new(id.clone()), four)];
    let mut k = kernel(MemorySpace::Generic, to, src, 0)
        .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]))
        .with_allocs(vec![AllocDecl::new(
            "t",
            MemorySpace::Private,
            U32,
            Extent::Static(4),
        )]);
    k.body.0.insert(
        0,
        Stmt::Store {
            place: Place::Alloc {
                alloc: 0,
                index: n(1),
            },
            value: ScalarExpr::Add(Box::new(id), Box::new(ScalarExpr::ConstInt(50, U32))),
        },
    );
    launch_run::agree_launch("built_private", &k, args());
}
