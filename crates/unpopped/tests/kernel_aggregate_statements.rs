// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Whole-aggregate statements** (union row Slang 36): `Stmt::LetGroup` declares a group from one aggregate value,
//! `Stmt::AssignGroup` replaces it, `Stmt::StoreAggregate` writes an aggregate to a byte buffer and `Stmt::LoadGroup` reads one back
//! into a group. All four are rewritten
//! into scalar statements by `KernelFn::resolve_aggregates`.

use unpopped::effects::effects;
use unpopped::ir::ScalarExpr as E;
use unpopped::kernel::{
    AggregateMember, Block, BufferRole, GroupKind, KernelFn, LocalDecl, LocalGroup, Param, Place,
    Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, run_kernel};
use unpopped_vocab::ElementKind as K;

fn int(v: u32) -> E {
    E::ConstInt(i128::from(v), K::U32)
}

fn pair(a: u32, b: u32) -> E {
    E::Aggregate(vec![int(a), int(b)])
}

/// Two `{ u32, u32 }` members, 8 bytes apart.
fn members() -> Vec<AggregateMember> {
    vec![
        AggregateMember::new(0, K::U32),
        AggregateMember::new(8, K::U32),
    ]
}

fn store(byte_offset: u32, value: E) -> Stmt {
    Stmt::StoreAggregate {
        buffer: 0,
        byte_offset: int(byte_offset),
        members: members(),
        value,
    }
}

/// A kernel over one `u32` buffer with the groups `p` (locals 0, 1) and `q` (locals 2, 3).
fn kernel(body: Vec<Stmt>) -> KernelFn {
    let kind = || GroupKind::Struct {
        field_names: vec!["x".into(), "y".into()],
    };
    KernelFn::new(
        "aggregate_statements",
        K::U32,
        vec![Param::buffer("out", K::U32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(K::U32); 4],
        Block(body),
    )
    .with_group(LocalGroup::new("p", kind(), vec![0, 1]))
    .with_group(LocalGroup::new("q", kind(), vec![2, 3]))
}

fn run(k: &KernelFn) -> Vec<f64> {
    assert_eq!(check_kernel(k), Ok(()));
    let mut args = [KernelArg::Buffer(TypedBuffer::from_u32(&[8], &[0; 8]))];
    run_kernel(k, &mut args).expect("the kernel runs");
    let KernelArg::Buffer(b) = &args[0] else {
        panic!("the argument stays a buffer");
    };
    b.to_f64_vec()
}

#[test]
fn a_group_is_declared_copied_and_stored_whole() {
    let mut k = kernel(Vec::new());
    let p = k.group_value(0).expect("group p");
    let q = k.group_value(1).expect("group q");
    k.body = Block(vec![
        Stmt::LetGroup {
            group: 0,
            value: pair(1, 2),
        },
        Stmt::LetGroup { group: 1, value: p },
        store(0, q),
    ]);
    assert_eq!(run(&k), [1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
}

/// Every field is read before any is written, so a swap swaps.
#[test]
fn an_assignment_reads_all_fields_before_it_writes_one() {
    let swapped = E::Aggregate(vec![E::Local(1), E::Local(0)]);
    let k = kernel(vec![
        Stmt::LetGroup {
            group: 0,
            value: pair(1, 2),
        },
        Stmt::AssignGroup {
            group: 0,
            value: swapped,
        },
        store(0, E::Aggregate(vec![E::Local(0), E::Local(1)])),
    ]);
    assert_eq!(run(&k), [2.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
}

#[test]
fn a_selected_aggregate_is_assigned_and_stored_inside_a_block() {
    let chosen = E::Select(Box::new(int(0)), Box::new(pair(5, 6)), Box::new(pair(7, 8)));
    let k = kernel(vec![
        Stmt::LetGroup {
            group: 0,
            value: pair(1, 2),
        },
        Stmt::If {
            cond: int(1),
            then: Block(vec![
                Stmt::AssignGroup {
                    group: 0,
                    value: chosen.clone(),
                },
                store(16, chosen),
            ]),
            els: Block(Vec::new()),
        },
        store(0, E::Aggregate(vec![E::Local(0), E::Local(1)])),
    ]);
    assert_eq!(run(&k), [7.0, 0.0, 8.0, 0.0, 7.0, 0.0, 8.0, 0.0]);
}

#[test]
fn a_whole_store_is_reported_as_a_write_of_its_buffer() {
    let k = kernel(vec![store(0, pair(1, 2))]);
    assert_eq!(effects(&k).writes.len(), 1);
    assert!(effects(&k).reads.is_empty());
}

#[test]
fn malformed_aggregate_statements_are_refused() {
    let three = E::Aggregate(vec![int(1), int(2), int(3)]);
    let declared = Stmt::LetGroup {
        group: 0,
        value: pair(1, 2),
    };
    let bad = [
        vec![Stmt::LetGroup {
            group: 0,
            value: three.clone(),
        }],
        vec![Stmt::LetGroup {
            group: 9,
            value: pair(1, 2),
        }],
        vec![Stmt::LetGroup {
            group: 0,
            value: int(1),
        }],
        // not declared yet
        vec![Stmt::AssignGroup {
            group: 0,
            value: pair(1, 2),
        }],
        // reads itself before it is declared
        vec![Stmt::LetGroup {
            group: 0,
            value: E::Aggregate(vec![int(1), E::Local(0)]),
        }],
        vec![
            declared,
            Stmt::AssignGroup {
                group: 0,
                value: three.clone(),
            },
        ],
        vec![store(0, three)],
        vec![Stmt::StoreAggregate {
            buffer: 0,
            byte_offset: int(0),
            members: Vec::new(),
            value: E::Aggregate(Vec::new()),
        }],
    ];
    for body in bad {
        let k = kernel(body.clone());
        assert!(check_kernel(&k).is_err(), "accepted {body:?}");
    }
}

/// The rewrite leaves only scalar statements.
#[test]
fn resolving_leaves_the_scalar_statements() {
    let k = kernel(vec![store(0, pair(1, 2))]);
    let r = k.resolve_aggregates();
    assert_eq!(r.body.0.len(), 2);
    assert!(r.body.0.iter().all(|s| matches!(
        s,
        Stmt::Store {
            place: Place::Raw { .. },
            ..
        }
    )));
}

fn load(group: u32, byte_offset: u32) -> Stmt {
    Stmt::LoadGroup {
        group,
        buffer: 0,
        byte_offset: int(byte_offset),
        members: members(),
    }
}

/// What a whole store wrote at byte 4 comes back through a whole load from byte 4: leaf `i` from `byte_offset + offset_i`.
#[test]
fn a_whole_load_reads_what_a_whole_store_wrote() {
    let mut k = kernel(Vec::new());
    let p = k.group_value(0).expect("group p");
    k.body = Block(vec![store(4, pair(5, 6)), load(0, 4), store(16, p)]);
    assert_eq!(run(&k), [0.0, 5.0, 0.0, 6.0, 5.0, 0.0, 6.0, 0.0]);
}

#[test]
fn a_whole_load_is_reported_as_a_read_of_its_buffer() {
    let k = kernel(vec![load(0, 0)]);
    assert_eq!(effects(&k).reads.len(), 1);
    assert!(effects(&k).writes.is_empty());
}

#[test]
fn malformed_whole_loads_are_refused() {
    let bad = [
        // no such group
        load(9, 0),
        // one member for a two-local group
        Stmt::LoadGroup {
            group: 0,
            buffer: 0,
            byte_offset: int(0),
            members: vec![AggregateMember::new(0, K::U32)],
        },
        Stmt::LoadGroup {
            group: 0,
            buffer: 0,
            byte_offset: int(0),
            members: Vec::new(),
        },
    ];
    for st in bad {
        let k = kernel(vec![st.clone()]);
        assert!(
            matches!(
                check_kernel(&k),
                Err(unpopped::kernel::KernelError::AggregateStatement { .. })
            ),
            "accepted or refused for another reason: {st:?}"
        );
    }
}

/// The rewrite is one `Load` of a `Raw` place per member, each declaring its local.
#[test]
fn resolving_a_whole_load_leaves_one_load_per_member() {
    let r = kernel(vec![load(0, 4)]).resolve_aggregates().into_owned();
    assert_eq!(r.body.0.len(), 2);
    for (st, (local, offset)) in r.body.0.iter().zip([(0, 4), (1, 12)]) {
        let Stmt::Load {
            local: l,
            place: Place::Raw { byte_offset, .. },
        } = st
        else {
            panic!("not a raw load: {st:?}");
        };
        assert_eq!(*l, local);
        assert_eq!(
            byte_offset,
            &E::Add(Box::new(int(4)), Box::new(E::ConstInt(offset - 4, K::U32)))
        );
    }
}
