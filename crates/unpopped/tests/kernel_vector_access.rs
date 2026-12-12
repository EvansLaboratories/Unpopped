// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Vector accesses through a packed local** (ROADMAP U15, slice 1): a `Load` into a packed local reads `lanes` consecutive
//! elements as ONE access, a `Store` of a packed value writes them, the first element of either is a multiple of the lane count
//! (as a `uint4` or `float4` access is aligned to its own width), and the lanes keep their order (lane 0 is the lowest address).
//! The program names what is packed; nothing here chooses what to pack (no latency- or isomorphism-driven selection).

use unpopped::exec::{AllocDecl, AllocLayout, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, PtrBase, PtrExpr, Stmt,
    check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const F32: ElementKind = ElementKind::F32;
const U32: ElementKind = ElementKind::U32;

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn at(buffer: u32, i: i64) -> Place {
    Place::Logical {
        buffer,
        coords: vec![u(i)],
    }
}

fn lane(local: u32, i: u8) -> ScalarExpr {
    ScalarExpr::Extract(Box::new(ScalarExpr::Local(local)), i)
}

/// Buffers `in` (read) of `n_in` elements `1.0, 2.0, ...` and `out` (read-write) of 8 zeros; locals 0 and 1 are 4-lane `F32`.
fn kernel(body: Vec<Stmt>) -> KernelFn {
    let mut k = KernelFn::new(
        "vec",
        F32,
        vec![
            Param::buffer("in", F32, BufferRole::Read, Some(1)),
            Param::buffer("out", F32, BufferRole::ReadWrite, Some(1)),
        ],
        vec![
            LocalDecl::packed(F32, 4),
            LocalDecl::packed(F32, 4),
            LocalDecl::scalar(F32),
        ],
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    k.allocs = vec![AllocDecl::new(
        "tile",
        MemorySpace::Shared,
        F32,
        Extent::Static(8),
    )];
    k
}

fn run(k: &KernelFn, n_in: usize) -> Result<Vec<f32>, KernelTrap> {
    assert_eq!(check_kernel(k), Ok(()), "well formed");
    let vals: Vec<f32> = (1..=n_in).map(|i| i as f32).collect();
    let mut args = [
        KernelArg::Buffer(TypedBuffer::from_f32(&[n_in as i64], &vals)),
        KernelArg::Buffer(TypedBuffer::from_f32(&[8], &[0.0; 8])),
    ];
    run_launch(k, &mut args)?;
    let KernelArg::Buffer(b) = &args[1] else {
        unreachable!("a buffer")
    };
    Ok(b.bytes
        .chunks(4)
        .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
        .collect())
}

fn load(local: u32, buffer: u32, i: i64) -> Stmt {
    Stmt::Load {
        local,
        place: at(buffer, i),
    }
}

#[test]
fn a_vector_load_reads_consecutive_elements_in_lane_order() {
    // in = 1..8; load the second four (offset 4): lane 2 is in[6] = 7
    let k = kernel(vec![
        load(0, 0, 4),
        Stmt::Let {
            local: 2,
            init: lane(0, 2),
        },
        Stmt::Store {
            place: at(1, 0),
            value: ScalarExpr::Local(2),
        },
    ]);
    assert_eq!(run(&k, 8).unwrap()[0], 7.0);
}

#[test]
fn a_vector_store_writes_all_the_lanes_in_one_access() {
    let k = kernel(vec![
        load(0, 0, 4),
        Stmt::Store {
            place: at(1, 4),
            value: ScalarExpr::Local(0),
        },
    ]);
    assert_eq!(
        run(&k, 8).unwrap(),
        [0.0, 0.0, 0.0, 0.0, 5.0, 6.0, 7.0, 8.0]
    );
}

#[test]
fn an_access_not_aligned_to_its_width_traps_and_an_aligned_one_does_not() {
    let load_at = |i| kernel(vec![load(0, 0, i)]);
    assert_eq!(
        run(&load_at(2), 8),
        Err(KernelTrap::UnalignedVectorAccess { lanes: 4 })
    );
    assert!(run(&load_at(4), 8).is_ok(), "the control: offset 4");
    let store_at = |i| {
        kernel(vec![
            load(0, 0, 0),
            Stmt::Store {
                place: at(1, i),
                value: ScalarExpr::Local(0),
            },
        ])
    };
    assert_eq!(
        run(&store_at(1), 8),
        Err(KernelTrap::UnalignedVectorAccess { lanes: 4 })
    );
    assert!(run(&store_at(4), 8).is_ok(), "the control: offset 4");
}

#[test]
fn an_access_that_runs_past_the_buffer_traps() {
    // 6 elements: an aligned load at 4 would need elements 4..8
    let k = kernel(vec![load(0, 0, 4)]);
    assert!(matches!(
        run(&k, 6),
        Err(KernelTrap::OutOfBounds { buffer: 0 })
    ));
    assert!(run(&k, 8).is_ok(), "the control: 8 elements");
}

#[test]
fn a_vector_access_through_a_shared_allocation_round_trips() {
    let tile = |i| Place::Alloc {
        alloc: 0,
        index: u(i),
    };
    let k = kernel(vec![
        load(0, 0, 0),
        Stmt::Store {
            place: tile(4),
            value: ScalarExpr::Local(0),
        },
        Stmt::Load {
            local: 1,
            place: tile(4),
        },
        Stmt::Let {
            local: 2,
            init: lane(1, 3),
        },
        Stmt::Store {
            place: at(1, 0),
            value: ScalarExpr::Local(2),
        },
    ]);
    // in = 1..4 at offset 0; stored to tile[4..8], loaded back: lane 3 is in[3] = 4
    assert_eq!(run(&k, 8).unwrap()[0], 4.0);
    // an unaligned allocation load traps as a buffer one does
    let bad_load = kernel(vec![Stmt::Load {
        local: 0,
        place: tile(2),
    }]);
    assert_eq!(
        run(&bad_load, 8),
        Err(KernelTrap::UnalignedVectorAccess { lanes: 4 })
    );
    // an unaligned allocation store traps as a buffer one does
    let bad = kernel(vec![
        load(0, 0, 0),
        Stmt::Store {
            place: tile(2),
            value: ScalarExpr::Local(0),
        },
    ]);
    assert_eq!(
        run(&bad, 8),
        Err(KernelTrap::UnalignedVectorAccess { lanes: 4 })
    );
}

#[test]
fn the_checker_refuses_a_vector_load_of_another_element_type() {
    // a packed U32 local cannot take a vector load from an F32 buffer: the element types differ
    let mut k = kernel(vec![load(0, 0, 0)]);
    k.locals[0] = LocalDecl::packed(U32, 4);
    assert!(matches!(
        check_kernel(&k),
        Err(KernelError::TypeMismatch { .. })
    ));
}

#[test]
fn a_vector_store_through_a_peer_place_is_refused_by_name() {
    // two devices, so a peer place is admitted at all; a vector store has no form through it
    let mut k = kernel(vec![
        load(0, 0, 0),
        Stmt::Store {
            place: Place::Peer {
                buffer: 1,
                device: u(1),
                coords: vec![u(0)],
            },
            value: ScalarExpr::Local(0),
        },
    ]);
    k.launch = Some(LaunchShape::new([1, 1, 1], [1, 1, 1]).with_devices(2));
    let Err(KernelError::TypeMismatch { what }) = check_kernel(&k) else {
        panic!("a vector store through a peer place is refused");
    };
    assert!(what.contains("vector access"), "{what}");
    // the control: the same scalar store through the peer place is admitted
    let mut ok = kernel(vec![
        load(0, 0, 0),
        Stmt::Let {
            local: 2,
            init: lane(0, 0),
        },
        Stmt::Store {
            place: Place::Peer {
                buffer: 1,
                device: u(1),
                coords: vec![u(0)],
            },
            value: ScalarExpr::Local(2),
        },
    ]);
    ok.launch = Some(LaunchShape::new([1, 1, 1], [1, 1, 1]).with_devices(2));
    assert_eq!(check_kernel(&ok), Ok(()));
}

/// A lane-wise operator over packed **locals** is its scalar meaning per lane, stored whole or read one lane.
#[test]
fn a_lane_wise_operator_over_packed_locals_evaluates() {
    let sum = || {
        ScalarExpr::Add(
            Box::new(ScalarExpr::Local(0)),
            Box::new(ScalarExpr::Local(1)),
        )
    };
    let k = kernel(vec![
        load(0, 0, 0),
        load(1, 0, 4),
        Stmt::Store {
            place: at(1, 0),
            value: sum(),
        },
        Stmt::Store {
            place: at(1, 4),
            value: ScalarExpr::Extract(Box::new(sum()), 3),
        },
    ]);
    // in = 1..8: the sums are 6, 8, 10, 12
    assert_eq!(
        run(&k, 8).unwrap(),
        [6.0, 8.0, 10.0, 12.0, 12.0, 0.0, 0.0, 0.0]
    );
}

/// A layout does not keep consecutive logical elements together, so a vector access of a laid-out allocation traps
/// rather than reading other elements.
#[test]
fn a_vector_access_of_a_laid_out_allocation_traps() {
    let mut k = kernel(vec![Stmt::Load {
        local: 0,
        place: Place::Alloc {
            alloc: 0,
            index: u(0),
        },
    }]);
    k.allocs[0].layout = Some("(2,4):(4,1)".parse::<AllocLayout>().expect("a layout"));
    assert!(matches!(run(&k, 8), Err(KernelTrap::Unsupported(w)) if w.contains("laid-out")));
}

fn raw(buffer: u32, byte: i64) -> Place {
    Place::Raw {
        buffer,
        byte_offset: u(byte),
        elem: F32,
    }
}

fn alloc_raw(byte: i64) -> Place {
    Place::AllocRaw {
        alloc: 0,
        byte_offset: u(byte),
        elem: F32,
    }
}

fn load_from(local: u32, place: Place) -> Stmt {
    Stmt::Load { local, place }
}

fn store_to(place: Place, local: u32) -> Stmt {
    Stmt::Store {
        place,
        value: ScalarExpr::Local(local),
    }
}

#[test]
fn a_vector_access_at_a_byte_offset_of_a_buffer_moves_the_same_lanes() {
    // bytes 16..32 of `in` are elements 4..8; written to bytes 16..32 of `out`
    let k = kernel(vec![load_from(0, raw(0, 16)), store_to(raw(1, 16), 0)]);
    assert_eq!(
        run(&k, 8).unwrap(),
        [0.0, 0.0, 0.0, 0.0, 5.0, 6.0, 7.0, 8.0]
    );
}

#[test]
fn a_byte_offset_vector_access_is_aligned_to_the_whole_vector_and_bounded() {
    let load_at = |b| kernel(vec![load_from(0, raw(0, b))]);
    // byte 4 is aligned for one f32 and not for four
    assert_eq!(
        run(&load_at(4), 8),
        Err(KernelTrap::UnalignedVectorAccess { lanes: 4 })
    );
    assert!(run(&load_at(16), 8).is_ok(), "the control: byte 16");
    assert!(matches!(
        run(&load_at(16), 6),
        Err(KernelTrap::OutOfBounds { buffer: 0 })
    ));
    let store_at = |b| kernel(vec![load(0, 0, 0), store_to(raw(1, b), 0)]);
    assert_eq!(
        run(&store_at(8), 8),
        Err(KernelTrap::UnalignedVectorAccess { lanes: 4 })
    );
    // `out` has 32 bytes: a vector at byte 32 is past it
    assert!(matches!(
        run(&store_at(32), 8),
        Err(KernelTrap::OutOfBounds { buffer: 1 })
    ));
}

#[test]
fn a_vector_access_at_a_byte_offset_of_an_allocation_round_trips() {
    let k = kernel(vec![
        load(0, 0, 0),
        store_to(alloc_raw(16), 0),
        load_from(1, alloc_raw(16)),
        store_to(at(1, 0), 1),
    ]);
    assert_eq!(run(&k, 8).unwrap()[..4], [1.0, 2.0, 3.0, 4.0]);
    let at_byte = |b| kernel(vec![load(0, 0, 0), store_to(alloc_raw(b), 0)]);
    assert_eq!(
        run(&at_byte(8), 8),
        Err(KernelTrap::UnalignedVectorAccess { lanes: 4 })
    );
    assert_eq!(
        run(&at_byte(32), 8),
        Err(KernelTrap::AllocOutOfBounds { alloc: 0 })
    );
    // two elements stored, four loaded: the other two were never written
    let half = kernel(vec![
        Stmt::Store {
            place: alloc_raw(0),
            value: ScalarExpr::Const(1.0),
        },
        Stmt::Store {
            place: alloc_raw(4),
            value: ScalarExpr::Const(2.0),
        },
        load_from(1, alloc_raw(0)),
    ]);
    assert_eq!(
        run(&half, 8),
        Err(KernelTrap::UninitializedShared { alloc: 0 })
    );
}

#[test]
fn a_vector_access_through_a_pointer_reads_and_writes_its_pointee() {
    let via = |base, start: i64, space| {
        let mut k = kernel(vec![
            Stmt::SetPtr {
                local: 3,
                value: PtrExpr::Base {
                    base,
                    index: u(start),
                },
            },
            load_from(
                0,
                Place::Ptr {
                    local: 3,
                    offset: u(0),
                },
            ),
            store_to(at(1, 0), 0),
        ]);
        k.locals.push(LocalDecl::pointer(F32, space));
        k
    };
    let buffer = |i| via(PtrBase::Buffer(0), i, MemorySpace::Global);
    assert_eq!(run(&buffer(4), 8).unwrap()[..4], [5.0, 6.0, 7.0, 8.0]);
    assert_eq!(
        run(&buffer(2), 8),
        Err(KernelTrap::UnalignedVectorAccess { lanes: 4 })
    );
    // a pointer into the shared tile: stored through the pointer, read back by element
    let mut k = kernel(vec![
        load(0, 0, 0),
        Stmt::SetPtr {
            local: 3,
            value: PtrExpr::Base {
                base: PtrBase::Alloc(0),
                index: u(4),
            },
        },
        store_to(
            Place::Ptr {
                local: 3,
                offset: u(0),
            },
            0,
        ),
        load_from(
            1,
            Place::Alloc {
                alloc: 0,
                index: u(4),
            },
        ),
        store_to(at(1, 4), 1),
    ]);
    k.locals.push(LocalDecl::pointer(F32, MemorySpace::Shared));
    assert_eq!(run(&k, 8).unwrap()[4..], [1.0, 2.0, 3.0, 4.0]);
}
