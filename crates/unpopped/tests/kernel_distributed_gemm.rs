// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A GEMM across devices** (union row CUTLASS 29): the contraction is split over three devices. Each computes its
//! partial product, writes it into device 0's partial buffer through `Place::Peer`, and after a `System` barrier device
//! 0 sums the three. The hand GEMM is the reference; wrong kernels fail by value or trap. Each device launches either one
//! block over the whole output or one block per `TILE`x`TILE` output tile.

use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    BarrierKind, Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch_devices;
use unpopped_vocab::ElementKind::I32;

const D: i64 = 3;
const M: i64 = 2;
const N: i64 = 3;
/// The contracted extent of one device's slice.
const SLICE: i64 = 2;
const K: i64 = D * SLICE;
/// The side of one block's output tile; `N` is not a multiple of it.
const TILE: i64 = 2;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Blocks {
    /// One block, one thread per output element.
    Whole,
    /// One block per output tile.
    PerTile,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    None,
    /// Every device contracts the first slice.
    EveryDeviceTakesSliceZero,
    /// The root sums its own partial only.
    RootIgnoresPeers,
    /// No barrier between the peers' writes and the root's reads.
    NoBarrier,
    /// A block reads the operands of the first tile.
    FirstTileOperands,
}

fn c(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), I32)
}

fn exec(id: ExecId) -> ScalarExpr {
    ScalarExpr::Cast(
        Box::new(ScalarExpr::Exec(id)),
        CastSpec {
            to: I32,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    )
}

fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}

fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Mul(Box::new(a), Box::new(b))
}

fn at(buffer: u32, i: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![i],
    }
}

/// Add the product of the device's `j`th contracted index to local 2.
fn contract(j: i64, fault: Fault, read: &ScalarExpr) -> Vec<Stmt> {
    let e = || read.clone();
    let row = || ScalarExpr::Div(Box::new(e()), Box::new(c(N)));
    let col = || ScalarExpr::Sub(Box::new(e()), Box::new(mul(row(), c(N))));
    let mut body = Vec::new();
    let first = if fault == Fault::EveryDeviceTakesSliceZero {
        c(0)
    } else {
        mul(ScalarExpr::Local(1), c(SLICE))
    };
    let k = add(first, c(j));
    let l = 3 + 2 * u32::try_from(j).unwrap();
    body.push(Stmt::Load {
        local: l,
        place: at(0, add(mul(row(), c(K)), k.clone())),
    });
    body.push(Stmt::Load {
        local: l + 1,
        place: at(1, add(mul(k, c(N)), col())),
    });
    body.push(Stmt::Assign {
        local: 2,
        value: add(
            ScalarExpr::Local(2),
            mul(ScalarExpr::Local(l), ScalarExpr::Local(l + 1)),
        ),
    });
    body
}

/// The output element of this thread and whether it has one.
fn position(blocks: Blocks) -> (ScalarExpr, Option<ScalarExpr>) {
    if blocks == Blocks::Whole {
        return (exec(ExecId::ThreadIdx(0)), None);
    }
    let global = |axis| {
        add(
            mul(exec(ExecId::BlockIdx(axis)), c(TILE)),
            exec(ExecId::ThreadIdx(axis)),
        )
    };
    let inside = less(global(0), N);
    (add(mul(global(1), c(N)), global(0)), Some(inside))
}

fn less(a: ScalarExpr, end: i64) -> ScalarExpr {
    ScalarExpr::Binary(BinaryOp::CmpLt, Box::new(a), Box::new(c(end)))
}

/// `body` run only by a thread that has an output element.
fn guarded(inside: Option<ScalarExpr>, body: Vec<Stmt>) -> Vec<Stmt> {
    match inside {
        None => body,
        Some(cond) => vec![Stmt::If {
            cond,
            then: Block(body),
            els: Block(vec![]),
        }],
    }
}

/// Locals: 0 the element, 1 the rank, 2 the sum, then two per contracted index, then the root's three partials.
fn partial(fault: Fault, blocks: Blocks) -> Vec<Stmt> {
    let e = || ScalarExpr::Local(0);
    let (element, inside) = position(blocks);
    let read = if fault == Fault::FirstTileOperands {
        exec(ExecId::ThreadIdx(0))
    } else {
        e()
    };
    let mut body = vec![
        Stmt::Let {
            local: 0,
            init: element,
        },
        Stmt::Let {
            local: 1,
            init: exec(ExecId::DeviceRank),
        },
        Stmt::Let {
            local: 2,
            init: c(0),
        },
    ];
    let mut sum: Vec<Stmt> = (0..SLICE).flat_map(|j| contract(j, fault, &read)).collect();
    sum.push(Stmt::Store {
        place: Place::Peer {
            buffer: 2,
            device: c(0),
            coords: vec![add(mul(ScalarExpr::Local(1), c(M * N)), e())],
        },
        value: ScalarExpr::Local(2),
    });
    body.extend(guarded(inside, sum));
    body
}

fn reduce(fault: Fault) -> Stmt {
    let first = 3 + 2 * u32::try_from(SLICE).unwrap();
    let parts = if fault == Fault::RootIgnoresPeers {
        1
    } else {
        D
    };
    let mut then = Vec::new();
    let mut sum = c(0);
    for (d, l) in (0..parts).zip(first..) {
        then.push(Stmt::Load {
            local: l,
            place: at(2, add(c(d * M * N), ScalarExpr::Local(0))),
        });
        sum = add(sum, ScalarExpr::Local(l));
    }
    then.push(Stmt::Store {
        place: at(3, ScalarExpr::Local(0)),
        value: sum,
    });
    Stmt::If {
        cond: less(ScalarExpr::Local(1), 1),
        then: Block(then),
        els: Block(vec![]),
    }
}

fn launch(blocks: Blocks) -> LaunchShape {
    let size = |v: i64| u32::try_from(v).unwrap();
    match blocks {
        Blocks::Whole => LaunchShape::new([size(M * N), 1, 1], [1, 1, 1]),
        Blocks::PerTile => LaunchShape::new(
            [size(TILE), size(TILE), 1],
            [
                size(N).div_ceil(size(TILE)),
                size(M).div_ceil(size(TILE)),
                1,
            ],
        ),
    }
}

fn gemm(fault: Fault, blocks: Blocks) -> KernelFn {
    let mut body = partial(fault, blocks);
    if fault != Fault::NoBarrier {
        body.push(Stmt::Barrier {
            scope: Scope::System,
            kind: BarrierKind::Full,
        });
    }
    body.extend(guarded(position(blocks).1, vec![reduce(fault)]));
    let buffer = |name, role| Param::buffer(name, I32, role, Some(1));
    let locals = 3 + 2 * SLICE + D;
    KernelFn::new(
        "distributed_gemm",
        I32,
        vec![
            buffer("a", BufferRole::Read),
            buffer("b", BufferRole::Read),
            buffer("parts", BufferRole::ReadWrite),
            buffer("out", BufferRole::ReadWrite),
        ],
        (0..locals).map(|_| LocalDecl::scalar(I32)).collect(),
        Block(body),
    )
    .with_launch(launch(blocks).with_devices(u32::try_from(D).unwrap()))
}

fn operands() -> (Vec<i32>, Vec<i32>) {
    let a = (0..M * K).map(|i| (i * 7 % 13) as i32 - 6).collect();
    let b = (0..K * N).map(|i| (i * 5 % 11) as i32 - 4).collect();
    (a, b)
}

fn reference() -> Vec<f64> {
    let (a, b) = operands();
    (0..M * N)
        .map(|e| {
            let (row, col) = (e / N, e % N);
            let sum: i32 = (0..K)
                .map(|k| a[(row * K + k) as usize] * b[(k * N + col) as usize])
                .sum();
            f64::from(sum)
        })
        .collect()
}

/// The root's `out`.
fn run(fault: Fault, blocks: Blocks) -> Result<Vec<f64>, KernelTrap> {
    let k = gemm(fault, blocks);
    assert_eq!(check_kernel(&k), Ok(()), "{fault:?} {blocks:?}");
    let (a, b) = operands();
    let buffer = |v: &[i32]| KernelArg::Buffer(TypedBuffer::from_i32(&[v.len() as i64], v));
    let mut devices: Vec<Vec<KernelArg>> = (0..D)
        .map(|_| {
            vec![
                buffer(&a),
                buffer(&b),
                buffer(&[0; (D * M * N) as usize]),
                buffer(&[0; (M * N) as usize]),
            ]
        })
        .collect();
    run_launch_devices(&k, &mut devices)?;
    let KernelArg::Buffer(out) = &devices[0][3] else {
        unreachable!("a buffer")
    };
    Ok(out.to_f64_vec())
}

#[test]
fn three_devices_give_the_gemm() {
    for blocks in [Blocks::Whole, Blocks::PerTile] {
        assert_eq!(run(Fault::None, blocks), Ok(reference()), "{blocks:?}");
    }
}

#[test]
fn a_wrong_distribution_gives_a_wrong_product() {
    for blocks in [Blocks::Whole, Blocks::PerTile] {
        for fault in [Fault::EveryDeviceTakesSliceZero, Fault::RootIgnoresPeers] {
            let got = run(fault, blocks).expect("runs");
            assert_ne!(got, reference(), "{fault:?} {blocks:?}");
        }
    }
}

#[test]
fn a_block_that_reads_the_first_tile_gives_a_wrong_product() {
    let got = run(Fault::FirstTileOperands, Blocks::PerTile).expect("runs");
    assert_ne!(got, reference());
}

#[test]
fn without_the_system_barrier_the_launch_traps() {
    for blocks in [Blocks::Whole, Blocks::PerTile] {
        assert!(run(Fault::NoBarrier, blocks).is_err(), "{blocks:?}");
    }
}
