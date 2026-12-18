// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A broadcast's lane operand wraps by a Euclidean remainder** (U112: `readlane` is a `Broadcast`): lane `-3` of 32 is
//! lane 29, lane `35` is lane 3 and lane `-35` is lane 29, so every lane reads that one. A truncating remainder or an absolute
//! value reads another lane for a negative operand.

use unpopped::exec::{LaunchShape, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, CollectiveKind, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch_with_subgroup;
use unpopped_vocab::ElementKind;

const I32: ElementKind = ElementKind::I32;

fn int(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, I32)
}

/// Every lane stores what `Broadcast { lane: from }` gives it, over 32 lanes whose value is `100 + lane`.
fn read(from: i128) -> Vec<i32> {
    let lane = ScalarExpr::Cast(
        Box::new(ScalarExpr::Exec(unpopped::exec::ExecId::LaneId)),
        unpopped::ir::CastSpec {
            to: I32,
            round: unpopped::ir::RoundMode::NearestEven,
            sat: unpopped::ir::Saturation::Wrap,
        },
    );
    let body = vec![
        Stmt::Let {
            local: 0,
            init: ScalarExpr::Add(Box::new(lane.clone()), Box::new(int(100))),
        },
        Stmt::Collective {
            kind: CollectiveKind::Broadcast { lane: int(from) },
            value: ScalarExpr::Local(0),
            result: 1,
            scope: Scope::Subgroup,
        },
        Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![lane],
            },
            value: ScalarExpr::Local(1),
        },
    ];
    let k = KernelFn::new(
        "wrap",
        I32,
        vec![Param::buffer("out", I32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(I32); 2],
        Block(body),
    )
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(1, 64));
    assert_eq!(check_kernel(&k), Ok(()), "well formed");
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_i32(&[32], &[0; 32]))];
    run_launch_with_subgroup(&k, &mut args, Some(32)).expect("runs");
    let KernelArg::Buffer(b) = &args[0] else {
        unreachable!()
    };
    b.bytes
        .chunks(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn a_broadcast_lane_outside_the_subgroup_wraps_by_a_euclidean_remainder() {
    for (from, lane) in [
        (5, 5),
        (35, 3),
        (32, 0),
        (-3, 29),
        (-35, 29),
        (-32, 0),
        (-1, 31),
    ] {
        assert_eq!(read(from), vec![100 + lane; 32], "lane {from}");
    }
}
