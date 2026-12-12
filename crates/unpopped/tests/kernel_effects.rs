// SPDX-License-Identifier: MIT OR Apache-2.0
//! `effects` and `module_effects` (ROADMAP U2b): each test builds the statements and names the exact
//! sets, so a storage reported on the wrong side, or not at all, fails.

use std::collections::BTreeSet;

use unpopped::effects::{Storage, effects, module_effects};
use unpopped::exec::{ExecId, MemorySpace, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    AtomicOp, BarrierKind, Block, BufferRole, CallArg, Effects, ExternDecl, KernelFn, LocalDecl,
    Module, Param, Place, PtrBase, PtrExpr, Stmt,
};
use unpopped_vocab::ElementKind::U32;

fn cu(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![cu(0)],
    }
}

fn load(local: u32, place: Place) -> Stmt {
    Stmt::Load { local, place }
}

fn store(place: Place) -> Stmt {
    Stmt::Store {
        place,
        value: cu(1),
    }
}

fn func(buffers: usize, body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "f",
        U32,
        (0..buffers)
            .map(|i| Param::buffer(format!("b{i}"), U32, BufferRole::ReadWrite, Some(1)))
            .collect(),
        vec![LocalDecl::scalar(U32); 4],
        Block(body),
    )
}

fn buffers(v: &[u32]) -> BTreeSet<Storage> {
    v.iter().map(|b| Storage::Buffer(*b)).collect()
}

#[test]
fn loads_stores_atomics_and_barriers_land_on_their_own_side() {
    let k = func(
        4,
        vec![
            Stmt::If {
                cond: ScalarExpr::Exec(ExecId::ThreadIdx(0)),
                then: Block(vec![load(0, at(0))]),
                els: Block(vec![store(at(1))]),
            },
            Stmt::While {
                cond: cu(0),
                body: Block(vec![Stmt::atomic_rmw(AtomicOp::Add, at(2), cu(1))]),
            },
            Stmt::Barrier {
                scope: Scope::Block,
                kind: BarrierKind::Full,
            },
            Stmt::barrier(Scope::Block),
        ],
    );
    let e = effects(&k);
    assert_eq!(e.reads, buffers(&[0, 2]));
    assert_eq!(e.writes, buffers(&[1, 2]));
    assert_eq!(e.atomics, buffers(&[2]));
    assert_eq!(e.barriers, vec![Scope::Block]);
    assert!(!e.ordering && !e.volatile);
    assert!(e.collectives.is_empty() && e.calls.is_empty());
}

/// A pointer reaches every base it can be set to, through `Offset` and `Select`, including a set
/// that comes later in the text (a loop carries it back).
#[test]
fn a_pointer_access_reaches_every_base_the_pointer_can_have() {
    let base = |b| PtrExpr::Base {
        base: PtrBase::Buffer(b),
        index: cu(0),
    };
    let set = |local, value| Stmt::SetPtr { local, value };
    let k = func(
        3,
        vec![
            set(0, base(0)),
            set(1, PtrExpr::Offset { from: 0, by: cu(0) }),
            Stmt::While {
                cond: cu(0),
                body: Block(vec![
                    store(Place::Ptr {
                        local: 1,
                        offset: cu(0),
                    }),
                    set(
                        0,
                        PtrExpr::Select {
                            cond: cu(1),
                            then: 2,
                            els: 0,
                        },
                    ),
                    set(2, base(2)),
                ]),
            },
        ],
    );
    let e = effects(&k);
    assert_eq!(e.writes, buffers(&[0, 2]));
    assert!(e.reads.is_empty());
}

/// A pointer read from a kernel's own array may be any pointer stored into it, and one made from an integer may name
/// any memory of its element type (ROADMAP U104).
#[test]
fn a_pointer_from_a_local_array_or_an_integer_reaches_what_it_may_name() {
    let base = |local, b| Stmt::SetPtr {
        local,
        value: PtrExpr::Base {
            base: PtrBase::Buffer(b),
            index: cu(0),
        },
    };
    let through = |local, value| {
        vec![
            Stmt::SetPtr { local, value },
            store(Place::Ptr {
                local,
                offset: cu(0),
            }),
        ]
    };
    let mut body = vec![
        base(0, 2),
        Stmt::StorePtr {
            array: 3,
            index: cu(0),
            from: 0,
        },
    ];
    body.extend(through(
        1,
        PtrExpr::Element {
            array: 3,
            index: cu(0),
        },
    ));
    let mut k = func(3, body);
    k.locals
        .push(LocalDecl::pointer_array(U32, MemorySpace::Global, 1));
    assert_eq!(effects(&k).writes, buffers(&[2]));
    // what an integer may name depends on the pointee, so the local must be declared as a pointer
    k.locals[1] = LocalDecl::pointer(U32, MemorySpace::Global);
    k.body = Block(through(1, PtrExpr::FromInt { value: cu(0) }));
    assert_eq!(effects(&k).writes, buffers(&[0, 1, 2]));
}

/// A pointer read from a host-built array may name any buffer parameter of its element type whose role the array's allows
/// (ROADMAP U107): a write array reaches the writable ones only, a read array every readable one.
#[test]
fn a_pointer_from_a_host_array_reaches_every_buffer_its_array_may_name() {
    let mut k = func(
        3,
        vec![
            Stmt::SetPtr {
                local: 0,
                value: PtrExpr::FromArray {
                    array: 3,
                    index: cu(0),
                },
            },
            store(Place::Ptr {
                local: 0,
                offset: cu(0),
            }),
        ],
    );
    k.params
        .push(Param::ptr_array("p", U32, BufferRole::Write, 2));
    // buffer 1 is read-only, so a write array cannot name it
    k.params[1] = Param::buffer("b1", U32, BufferRole::Read, Some(1));
    assert_eq!(effects(&k).writes, buffers(&[0, 2]));
}

#[test]
fn a_callee_s_accesses_are_mapped_through_the_arguments() {
    // main(x, y, z) calls copy(src = z, dst = x); y is not touched.
    let main = func(
        3,
        vec![Stmt::Call {
            callee: 1,
            args: vec![CallArg::Buffer(2), CallArg::Buffer(0)],
            result: None,
        }],
    );
    let copy = func(2, vec![load(0, at(0)), store(at(1))]);
    let local = effects(&main);
    assert!(local.reads.is_empty() && local.writes.is_empty());
    assert_eq!(local.calls, BTreeSet::from([1]));
    let m = Module::new(vec![main, copy]);
    let e = module_effects(&m, 0).expect("entry");
    assert_eq!(e.reads, buffers(&[2]));
    assert_eq!(e.writes, buffers(&[0]));
    assert!(module_effects(&m, 2).is_none());
}

/// A recursion that rotates its arguments: only a fixed point finds the third buffer.
#[test]
fn a_recursive_launch_reaches_a_fixed_point() {
    let rotate = |stmts: Vec<Stmt>| {
        let mut body = stmts;
        body.push(Stmt::LaunchGrid {
            callee: 0,
            grid: [cu(1), cu(1), cu(1)],
            block: [1, 1, 1],
            stream: unpopped::kernel::LaunchStream::Tail,
            args: vec![CallArg::Buffer(1), CallArg::Buffer(2), CallArg::Buffer(0)],
        });
        func(3, body)
    };
    let m = Module::new(vec![rotate(vec![store(at(0))])]);
    let e = module_effects(&m, 0).expect("entry");
    assert_eq!(e.writes, buffers(&[0, 1, 2]));
    assert_eq!(e.launches, BTreeSet::from([0]));
}

#[test]
fn an_extern_s_declared_sync_and_volatile_come_through_the_module() {
    let k = func(
        1,
        vec![Stmt::ExternCall {
            decl: 0,
            args: vec![],
            results: vec![],
            places: vec![],
        }],
    );
    assert!(effects(&k).barriers.is_empty());
    let decl = ExternDecl::new(
        "s",
        vec![],
        vec![],
        Effects::opaque().with_sync(Scope::Block),
    );
    let m = Module::new(vec![k]).with_externs(vec![decl]);
    let e = module_effects(&m, 0).expect("entry");
    assert!(e.volatile);
    assert_eq!(e.barriers, vec![Scope::Block]);
    assert_eq!(e.externs, BTreeSet::from([0]));
}

/// A pure extern used as a value is a call too, however deep it sits.
#[test]
fn an_extern_pure_inside_an_expression_is_listed() {
    let call = |decl| ScalarExpr::ExternPure {
        decl,
        ty: U32,
        args: vec![],
    };
    let k = func(
        1,
        vec![Stmt::If {
            cond: call(0),
            then: Block(vec![Stmt::Store {
                place: at(0),
                value: ScalarExpr::Pack(vec![ScalarExpr::Pack(vec![call(1)])]),
            }]),
            els: Block(vec![]),
        }],
    );
    assert_eq!(effects(&k).externs, BTreeSet::from([0, 1]));
}
