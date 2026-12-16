// SPDX-License-Identifier: MIT OR Apache-2.0
//! **U112**: the AMD cross-lane permutes of `docs/amd-lane-permutes.md`, each written with statements the IR already has
//! (`Shuffle`, `Broadcast`, `Select`) and run on the interpreter. The expected arrays are written from the row and half
//! descriptions, not by repeating the formulas. This shows what the IR computes for each formula, not that a device
//! intrinsic does the same: nothing here was run on AMD hardware.

use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, CollectiveKind, KernelFn, LocalDecl, Param, Place, ShuffleMode, Stmt,
    check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch_with_subgroup;
use unpopped_vocab::ElementKind;

const I32: ElementKind = ElementKind::I32;
const U64: ElementKind = ElementKind::U64;
/// Lane-select nibble `j` is `(j + 1) % 16`: each row rotates by one, so direction and row are both visible.
const ROTATE: i128 = 0x0FED_CBA9_8765_4321;

// locals: the two inputs, then up to two shuffled values
const A: u32 = 0;
const B: u32 = 1;
const X: u32 = 2;
const Y: u32 = 3;

fn int(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, I32)
}

fn cast(e: ScalarExpr, to: ElementKind) -> ScalarExpr {
    let spec = CastSpec {
        to,
        round: RoundMode::NearestEven,
        sat: Saturation::Wrap,
    };
    ScalarExpr::Cast(Box::new(e), spec)
}

fn bin(op: BinaryOp, a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Binary(op, Box::new(a), Box::new(b))
}

fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}

fn local(l: u32) -> ScalarExpr {
    ScalarExpr::Local(l)
}

fn lane() -> ScalarExpr {
    cast(ScalarExpr::Exec(ExecId::LaneId), I32)
}

fn select(c: ScalarExpr, t: ScalarExpr, e: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Select(Box::new(c), Box::new(t), Box::new(e))
}

/// The lane's place in its row of 16.
fn j() -> ScalarExpr {
    bin(BinaryOp::BitAnd, lane(), int(15))
}

/// The source lane of `permlane16` (`flip == 0`) or `permlanex16` (`flip == 16`).
fn row_source(flip: i128) -> ScalarExpr {
    let row = ScalarExpr::Sub(Box::new(lane()), Box::new(j()));
    let shift = cast(ScalarExpr::Mul(Box::new(j()), Box::new(int(4))), U64);
    let nibble = cast(
        bin(
            BinaryOp::BitAnd,
            bin(BinaryOp::Shr, ScalarExpr::ConstInt(ROTATE, U64), shift),
            ScalarExpr::ConstInt(15, U64),
        ),
        I32,
    );
    add(bin(BinaryOp::BitXor, row, int(flip)), nibble)
}

fn shuffle(mode: ShuffleMode, operand: ScalarExpr, value: u32, result: u32) -> Stmt {
    Stmt::Collective {
        kind: CollectiveKind::Shuffle { mode, operand },
        value: local(value),
        result,
        scope: Scope::Subgroup,
    }
}

/// One subgroup of `n` lanes: `a = 100 + lane`, `b = 200 + lane`, `ops`, then `first` and `second` of each lane.
/// Returns the two result rows.
fn run(n: u32, ops: Vec<Stmt>, first: ScalarExpr, second: ScalarExpr) -> (Vec<i32>, Vec<i32>) {
    let store = |at: ScalarExpr, value: ScalarExpr| Stmt::Store {
        place: Place::Logical {
            buffer: 0,
            coords: vec![at],
        },
        value,
    };
    let mut body = vec![
        Stmt::Let {
            local: A,
            init: add(lane(), int(100)),
        },
        Stmt::Let {
            local: B,
            init: add(lane(), int(200)),
        },
    ];
    body.extend(ops);
    body.push(store(lane(), first));
    body.push(store(add(lane(), int(i128::from(n))), second));
    let k = KernelFn::new(
        "lane_map",
        I32,
        vec![Param::buffer("out", I32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(I32); 4],
        Block(body),
    )
    .with_launch(LaunchShape::new([n, 1, 1], [1, 1, 1]).with_subgroup(1, 64));
    assert_eq!(check_kernel(&k), Ok(()), "well formed");
    let len = 2 * n as usize;
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_i32(
        &[i64::from(2 * n)],
        &vec![0; len],
    ))];
    run_launch_with_subgroup(&k, &mut args, Some(n)).expect("runs");
    let KernelArg::Buffer(b) = &args[0] else {
        unreachable!()
    };
    let out: Vec<i32> = b
        .bytes
        .chunks(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    (out[..n as usize].to_vec(), out[n as usize..].to_vec())
}

fn a(n: u32) -> Vec<i32> {
    (0..n as i32).map(|i| 100 + i).collect()
}

fn b(n: u32) -> Vec<i32> {
    (0..n as i32).map(|i| 200 + i).collect()
}

/// `values` in rows of 16, each row rotated left by one.
fn rotated(values: &[i32]) -> Vec<i32> {
    values
        .chunks(16)
        .flat_map(|row| {
            let mut r = row.to_vec();
            r.rotate_left(1);
            r
        })
        .collect()
}

/// `values` with the rows of 16 of each pair exchanged.
fn rows_exchanged(values: &[i32]) -> Vec<i32> {
    values
        .chunks(32)
        .flat_map(|pair| [&pair[16..], &pair[..16]].concat())
        .collect()
}

#[test]
fn the_single_lane_reads_and_the_single_lane_write() {
    let broadcast = |from: i128, result: u32| Stmt::Collective {
        kind: CollectiveKind::Broadcast { lane: int(from) },
        value: local(A),
        result,
        scope: Scope::Subgroup,
    };
    for n in [32, 64] {
        // readfirstlane (every lane active) and readlane
        let ops = vec![broadcast(0, X), broadcast(5, Y)];
        let (first, fifth) = run(n, ops, local(X), local(Y));
        assert_eq!(first, vec![100; n as usize]);
        assert_eq!(fifth, vec![105; n as usize]);
        // writelane: lane 3 takes the written value, every other lane keeps its own
        let written = select(bin(BinaryOp::CmpEq, lane(), int(3)), int(7), local(A));
        let (got, _) = run(n, vec![], written, local(A));
        let mut want = a(n);
        want[3] = 7;
        assert_eq!(got, want);
    }
}

#[test]
fn the_selects_within_a_row_of_16() {
    for n in [32, 64] {
        let ops = vec![
            shuffle(ShuffleMode::Idx, row_source(0), A, X),
            shuffle(ShuffleMode::Idx, row_source(16), A, Y),
        ];
        let (same_row, other_row) = run(n, ops, local(X), local(Y));
        assert_eq!(same_row, rotated(&a(n)), "permlane16, {n} lanes");
        assert_eq!(
            other_row,
            rotated(&rows_exchanged(&a(n))),
            "permlanex16, {n} lanes"
        );
    }
}

/// The pairing the table in `docs/amd-lane-permutes.md` assumes, spelled per row on 64 lanes with no formula: row 0 reads
/// row 1, row 1 reads row 0, row 2 reads row 3 and row 3 reads row 2, each shifted by the rotate-by-one select. This pins
/// the table's own inference (the source names no pairing); it cannot show what a device does.
#[test]
fn permlanex16_on_64_lanes_pairs_row_0_with_1_and_2_with_3() {
    let ops = vec![shuffle(ShuffleMode::Idx, row_source(16), A, X)];
    let (got, _) = run(64, ops, local(X), local(X));
    let row = |r: usize| -> Vec<i32> { (0..16).map(|j| 100 + (16 * r + j) as i32).collect() };
    let shifted = |r: usize| -> Vec<i32> {
        let mut v = row(r);
        v.rotate_left(1);
        v
    };
    let want: Vec<i32> = [1, 0, 3, 2].into_iter().flat_map(shifted).collect();
    assert_eq!(got, want);
    // the first lanes spelled out: lane 0 reads lane 17, lane 15 reads lane 16, lane 16 reads lane 1, lane 48 reads lane 33
    assert_eq!([got[0], got[15], got[16], got[48]], [117, 116, 101, 133]);
}

/// With 16 lanes there is no other row, and `Idx` wraps the index back into the same one.
#[test]
fn permlanex16_needs_two_rows() {
    let ops = vec![shuffle(ShuffleMode::Idx, row_source(16), A, X)];
    let (got, _) = run(16, ops, local(X), local(X));
    assert_eq!(got, rotated(&a(16)));
}

#[test]
fn permlane64_exchanges_the_halves_of_a_64_lane_wave_and_nothing_in_a_32_lane_one() {
    for n in [32, 64] {
        let ops = vec![shuffle(ShuffleMode::Xor, int(32), A, X)];
        let (got, _) = run(n, ops, local(X), local(X));
        let mut want = a(n);
        if n == 64 {
            want.rotate_left(32);
        }
        assert_eq!(got, want, "{n} lanes");
    }
}

/// Odd rows of the first operand trade places with even rows of the second.
#[test]
fn permlane16_swap() {
    for n in [32, 64] {
        let odd = bin(
            BinaryOp::CmpNe,
            bin(BinaryOp::BitAnd, lane(), int(16)),
            int(0),
        );
        let ops = vec![
            shuffle(ShuffleMode::Xor, int(16), B, X),
            shuffle(ShuffleMode::Xor, int(16), A, Y),
        ];
        let (first, second) = run(
            n,
            ops,
            select(odd.clone(), local(X), local(A)),
            select(odd, local(B), local(Y)),
        );
        let (mut wa, mut wb) = (a(n), b(n));
        for pair in (0..n as usize).step_by(32) {
            for i in 0..16 {
                std::mem::swap(&mut wa[pair + 16 + i], &mut wb[pair + i]);
            }
        }
        assert_eq!((first, second), (wa, wb), "{n} lanes");
    }
}

/// Rows 2 and 3 of the first operand trade places with rows 0 and 1 of the second.
#[test]
fn permlane32_swap() {
    let high = bin(BinaryOp::CmpGe, lane(), int(32));
    let ops = vec![
        shuffle(ShuffleMode::Xor, int(32), B, X),
        shuffle(ShuffleMode::Xor, int(32), A, Y),
    ];
    let (first, second) = run(
        64,
        ops,
        select(high.clone(), local(X), local(A)),
        select(high, local(B), local(Y)),
    );
    let (mut wa, mut wb) = (a(64), b(64));
    wa[32..].swap_with_slice(&mut wb[..32]);
    assert_eq!((first, second), (wa, wb));
}
