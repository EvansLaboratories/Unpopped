// SPDX-License-Identifier: MIT OR Apache-2.0
//! **An aggregate in memory** (union row Slang 36): a struct `{ u32 tag; u64 big; u32 tail; }` written to and read from a byte
//! buffer, field by field, at the `std430` offsets `block_layout::member_offsets` derives. It takes no new node: the field is
//! `ScalarExpr::Field` of a selected `ScalarExpr::Aggregate` and the access is `Place::Raw`.

use unpopped::artifact::LayoutRule::Std430;
use unpopped::block_layout::{BlockType, member_offsets};
use unpopped::ir::ScalarExpr as E;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, run_kernel};
use unpopped_vocab::ElementKind as K;

const FIELDS: [K; 3] = [K::U32, K::U64, K::U32];
/// The struct's size rounded up to its 8-byte alignment (worked by hand: 16 + 4, rounded to 24).
const STRIDE: u32 = 24;

fn int(v: u64, ty: K) -> E {
    E::ConstInt(i128::from(v), ty)
}

fn offsets() -> Vec<u32> {
    let members: Vec<BlockType> = FIELDS.into_iter().map(BlockType::Scalar).collect();
    member_offsets(Std430, &members).expect("three scalars have a layout")
}

/// The struct value `{ n + 1, (n + 2) << 32 | (n + 3), n + 4 }`.
fn value(n: u64) -> E {
    E::Aggregate(vec![
        int(n + 1, K::U32),
        int(((n + 2) << 32) | (n + 3), K::U64),
        int(n + 4, K::U32),
    ])
}

/// Field `i` of struct number `index` in buffer `buffer`.
fn member(buffer: u32, index: u32, i: usize) -> Place {
    Place::Raw {
        buffer,
        byte_offset: int(u64::from(index * STRIDE + offsets()[i]), K::U32),
        elem: FIELDS[i],
    }
}

/// Stores two structs, the second chosen by a select of two aggregates, then copies struct 1 into `copy` through locals.
fn kernel() -> KernelFn {
    let chosen = E::Select(
        Box::new(int(1, K::I32)),
        Box::new(value(20)),
        Box::new(value(90)),
    );
    let mut body = Vec::new();
    for (index, aggregate) in [value(10), chosen].into_iter().enumerate() {
        for i in 0..FIELDS.len() {
            body.push(Stmt::Store {
                place: member(0, index as u32, i),
                value: E::Field(Box::new(aggregate.clone()), i as u32),
            });
        }
    }
    for i in 0..FIELDS.len() {
        body.push(Stmt::Load {
            local: i as u32,
            place: member(0, 1, i),
        });
        body.push(Stmt::Store {
            place: member(1, 0, i),
            value: E::Local(i as u32),
        });
    }
    KernelFn::new(
        "aggregate_in_memory",
        K::U32,
        vec![
            Param::buffer("structs", K::U32, BufferRole::ReadWrite, Some(1)),
            Param::buffer("copy", K::U32, BufferRole::Write, Some(1)),
        ],
        FIELDS.into_iter().map(LocalDecl::scalar).collect(),
        Block(body),
    )
}

fn words(arg: &KernelArg) -> Vec<f64> {
    let KernelArg::Buffer(b) = arg else {
        panic!("the argument stays a buffer");
    };
    b.to_f64_vec()
}

#[test]
fn std430_places_the_u64_member_on_its_own_alignment() {
    assert_eq!(offsets(), vec![0, 8, 16]);
}

#[test]
fn structs_are_stored_and_loaded_at_their_member_offsets() {
    let k = kernel();
    assert_eq!(check_kernel(&k), Ok(()));
    let mut args = [
        KernelArg::Buffer(TypedBuffer::from_u32(&[12], &[0; 12])),
        KernelArg::Buffer(TypedBuffer::from_u32(&[6], &[0; 6])),
    ];
    run_kernel(&k, &mut args).expect("the kernel runs");
    // words: tag, padding, big low, big high, tail, padding
    let first = [11.0, 0.0, 13.0, 12.0, 14.0, 0.0];
    let second = [21.0, 0.0, 23.0, 22.0, 24.0, 0.0];
    assert_eq!(words(&args[0]), [first, second].concat());
    assert_eq!(words(&args[1]), second.to_vec());
}
