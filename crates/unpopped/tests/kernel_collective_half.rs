// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`F16` and `Bf16` collective values** (ROADMAP U79). A fold is the lane-order left fold, rounded to the value type at
//! each step; a shuffle or broadcast moves the value. Vote and `MatchAny` do not take them. The expected sums are worked
//! by hand: at 1.0 the spacing of `F16` is 2^-10 and of `Bf16` 2^-7, so adding half a spacing to 1.0 ties to even (1.0) at
//! every step, while a fold rounded only at the end would move.

use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{ReduceOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, CollectiveKind, KernelFn, LocalDecl, Module, Param, Place, ShuffleMode,
    Stmt, VoteKind, check_kernel, check_module,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::{run_launch_module, run_launch_with_subgroup};
use unpopped_vocab::ElementKind::{self, Bf16, F16, I32};

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::Exec(ExecId::ThreadIdx(0))],
    }
}

fn kernel(ty: ElementKind, kind: CollectiveKind, result: ElementKind) -> KernelFn {
    let body = vec![
        Stmt::Load {
            local: 0,
            place: at(0),
        },
        Stmt::Collective {
            kind,
            value: ScalarExpr::Local(0),
            result: 1,
            scope: Scope::Subgroup,
        },
        Stmt::Store {
            place: at(1),
            value: ScalarExpr::Local(1),
        },
    ];
    KernelFn::new(
        "half",
        I32,
        vec![
            Param::buffer("in", ty, BufferRole::Read, Some(1)),
            Param::buffer("out", result, BufferRole::ReadWrite, Some(1)),
        ],
        vec![LocalDecl::scalar(ty), LocalDecl::scalar(result)],
        Block(body),
    )
    .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]).with_subgroup(4, 4))
}

fn run(ty: ElementKind, kind: CollectiveKind, input: [u16; 4]) -> Vec<u16> {
    let k = kernel(ty, kind, ty);
    assert_eq!(check_kernel(&k), Ok(()));
    let bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
    let buf = |b: Vec<u8>| KernelArg::Buffer(TypedBuffer::new(ty, vec![4], vec![1], b));
    let mut args = vec![buf(bytes), buf(vec![0; 8])];
    run_launch_with_subgroup(&k, &mut args, Some(4)).expect("runs");
    let KernelArg::Buffer(out) = &args[1] else {
        unreachable!("out is a buffer")
    };
    out.raw_bytes()
        .chunks(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

/// `(type, 1.0, half the spacing at 1.0, 2.0)` as bit patterns.
const CASES: [(ElementKind, u16, u16, u16); 2] = [
    (F16, 0x3C00, 0x1000, 0x4000),
    (Bf16, 0x3F80, 0x3B80, 0x4000),
];

#[test]
fn a_half_fold_rounds_to_its_type_at_every_step() {
    for (ty, one, tiny, two) in CASES {
        let input = [one, tiny, tiny, tiny];
        let sum = run(ty, CollectiveKind::Reduce(ReduceOp::Sum), input);
        assert_eq!(sum, [one; 4], "{ty:?}");
        let max = run(
            ty,
            CollectiveKind::Reduce(ReduceOp::Max),
            [tiny, two, one, tiny],
        );
        assert_eq!(max, [two; 4], "{ty:?}");
        let scan = run(
            ty,
            CollectiveKind::Scan {
                op: ReduceOp::Sum,
                exclusive: true,
            },
            [one, one, tiny, tiny],
        );
        assert_eq!(scan, [0, one, two, two], "{ty:?}");
    }
}

#[test]
fn a_half_value_moves_through_shuffle_and_broadcast() {
    for (ty, one, tiny, two) in CASES {
        let input = [one, tiny, two, 0];
        let swapped = run(
            ty,
            CollectiveKind::Shuffle {
                mode: ShuffleMode::Xor,
                operand: ScalarExpr::ConstInt(1, I32),
            },
            input,
        );
        assert_eq!(swapped, [tiny, one, 0, two], "{ty:?}");
        let all = run(
            ty,
            CollectiveKind::Broadcast {
                lane: ScalarExpr::ConstInt(2, I32),
            },
            input,
        );
        assert_eq!(all, [two; 4], "{ty:?}");
    }
}

#[test]
fn vote_and_match_do_not_take_a_half_value() {
    for ty in [F16, Bf16] {
        for kind in [
            CollectiveKind::Vote(VoteKind::All),
            CollectiveKind::MatchAny,
        ] {
            let k = kernel(ty, kind.clone(), ElementKind::U32);
            assert!(check_kernel(&k).is_err(), "{ty:?} {kind:?}");
        }
    }
}

#[test]
fn a_half_combine_function_folds_in_lane_order() {
    for (ty, one, tiny, two) in CASES {
        // (a, b) -> a + b in the value type: the same per-step rounding as the built-in sum
        let mut add = KernelFn::new(
            "add",
            ty,
            vec![Param::scalar("a", ty, 0), Param::scalar("b", ty, 1)],
            vec![LocalDecl::scalar(ty); 3],
            Block(vec![Stmt::Let {
                local: 2,
                init: ScalarExpr::Add(
                    Box::new(ScalarExpr::Local(0)),
                    Box::new(ScalarExpr::Local(1)),
                ),
            }]),
        );
        add.result = Some(2);
        let entry = kernel(ty, CollectiveKind::ReduceWith { combine: 1 }, ty);
        let m = Module::new(vec![entry, add]);
        assert_eq!(check_module(&m, 0), Ok(()), "{ty:?}");
        for (input, want) in [([one, tiny, tiny, tiny], one), ([one, one, 0, 0], two)] {
            let bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
            let buf = |b: Vec<u8>| KernelArg::Buffer(TypedBuffer::new(ty, vec![4], vec![1], b));
            let mut args = vec![buf(bytes), buf(vec![0; 8])];
            run_launch_module(&m, 0, &mut args).expect("runs");
            let KernelArg::Buffer(out) = &args[1] else {
                unreachable!("out is a buffer")
            };
            let got: Vec<u16> = out
                .raw_bytes()
                .chunks(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            assert_eq!(got, [want; 4], "{ty:?}");
        }
    }
}
