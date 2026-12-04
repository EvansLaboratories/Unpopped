// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Vector accesses through a packed local** (ROADMAP U15, slice 1): a `Load` into a packed local reads `lanes` consecutive
//! elements as ONE access, a `Store` of a packed value writes them, the first element of either is a multiple of the lane count
//! (as a `uint4` or `float4` access is aligned to its own width), and the lanes keep their order (lane 0 is the lowest address).
//! The program names what is packed; nothing here chooses what to pack (no latency- or isomorphism-driven selection).

use unpopped::exec::{AllocDecl, AllocLayout, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel,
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
