// SPDX-License-Identifier: MIT OR Apache-2.0
//! A tile held by the whole workgroup (`MemorySpace::WorkgroupTile`, Slang row 25), over the same tile statements as a
//! subgroup's `MemorySpace::Tile`; and the rule both share, that every holder of a tile passes the same operands and is
//! still there to reach the statement.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    BarrierKind, Block, BufferRole, CallArg, KernelError, KernelFn, LocalDecl, Module, Param,
    Place, Stmt, check_kernel, check_module,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{F32, U32};

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn exec(id: ExecId) -> ScalarExpr {
    ScalarExpr::Exec(id)
}

fn bin(op: BinaryOp, a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Binary(op, Box::new(a), Box::new(b))
}

fn at(buffer: u32, i: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![i],
    }
}

fn shared(i: ScalarExpr) -> Place {
    Place::Alloc { alloc: 0, index: i }
}

fn wg(name: &str) -> AllocDecl {
    AllocDecl::workgroup_tile(name, F32, 2, 2)
}

fn sg(name: &str) -> AllocDecl {
    AllocDecl::tile(name, F32, 2, 2)
}

/// 64 threads in two subgroups of 32. Each copies one input to `Shared`, then a block barrier, then `body`.
fn kernel(tiles: Vec<AllocDecl>, body: Vec<Stmt>) -> KernelFn {
    let tid = || exec(ExecId::ThreadIdx(0));
    let mut stmts = vec![
        Stmt::Load {
            local: 0,
            place: at(0, tid()),
        },
        Stmt::Store {
            place: shared(tid()),
            value: ScalarExpr::Local(0),
        },
        Stmt::Barrier {
            scope: Scope::Block,
            kind: BarrierKind::Full,
        },
    ];
    stmts.extend(body);
    let mut allocs = vec![AllocDecl::new(
        "s",
        MemorySpace::Shared,
        F32,
        Extent::Static(64),
    )];
    allocs.extend(tiles);
    KernelFn::new(
        "wgtile",
        F32,
        vec![
            Param::buffer("in", F32, BufferRole::Read, Some(1)),
            Param::buffer("out", F32, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(F32)],
        Block(stmts),
    )
    .with_launch(LaunchShape::new([64, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
    .with_allocs(allocs)
}

fn load_at(d: u32, row: ScalarExpr) -> Stmt {
    Stmt::TileLoad {
        d,
        src: shared(u(0)),
        elements_per_row: u(8),
        origin: [row, u(0)],
        transpose: false,
    }
}

fn store(a: u32) -> Stmt {
    Stmt::TileStore {
        a,
        dst: at(1, u(0)),
        elements_per_row: u(2),
        origin: [u(0), u(0)],
        transpose: false,
    }
}

fn run(k: &KernelFn) -> Result<Vec<f32>, KernelTrap> {
    assert_eq!(check_kernel(k), Ok(()), "well formed");
    let input: Vec<u8> = (0..64u32).flat_map(|i| (i as f32).to_le_bytes()).collect();
    let buf =
        |bytes: Vec<u8>, n: i64| KernelArg::Buffer(TypedBuffer::new(F32, vec![n], vec![1], bytes));
    let mut args = vec![buf(input, 64), buf(vec![0u8; 16], 4)];
    run_launch(k, &mut args)?;
    let KernelArg::Buffer(out) = &args[1] else {
        unreachable!()
    };
    Ok(out
        .bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn refused(k: &KernelFn) -> &'static str {
    match check_kernel(k) {
        Err(KernelError::Tile { why, .. }) => why,
        other => panic!("expected a Tile refusal, got {other:?}"),
    }
}

/// `d = a a + c` over the tiles at allocations 1 (a), 2 (c), then store `c`.
fn product(row: ScalarExpr) -> Vec<Stmt> {
    vec![
        load_at(1, row),
        Stmt::TileFill {
            d: 2,
            value: ScalarExpr::Const(2.0),
        },
        Stmt::TileMma {
            d: 2,
            a: 1,
            b: 1,
            c: 2,
        },
        store(2),
    ]
}

#[test]
fn a_workgroup_tile_is_one_value_stored_once_by_the_block() {
    // A = [[0, 1], [8, 9]]; A A + 2 = [[10, 11], [74, 91]]
    let k = kernel(vec![wg("a"), wg("c")], product(u(0)));
    assert_eq!(run(&k), Ok(vec![10.0, 11.0, 74.0, 91.0]));
}

#[test]
fn two_subgroup_tiles_storing_to_one_place_race() {
    // the control of the test above: here each subgroup holds its own tile, so there are two writers
    let k = kernel(vec![sg("a"), sg("c")], product(u(0)));
    assert_eq!(run(&k), Err(KernelTrap::DataRace));
}

#[test]
fn the_tiles_of_one_statement_have_one_holder() {
    let k = kernel(vec![wg("a"), sg("c")], product(u(0)));
    assert!(refused(&k).contains("different holders"));
}

#[test]
fn no_ordinary_access_reaches_a_workgroup_tile() {
    let k = kernel(
        vec![wg("a")],
        vec![Stmt::Store {
            place: Place::Alloc {
                alloc: 1,
                index: u(0),
            },
            value: ScalarExpr::Const(1.0),
        }],
    );
    assert!(refused(&k).contains("ordinary access"));
}

#[test]
fn an_operand_the_holders_disagree_on_is_refused() {
    // the subgroup number is the same for every lane of a subgroup, but not for every thread of the block
    let row = || exec(ExecId::SubgroupId);
    let per_subgroup = kernel(vec![sg("a")], vec![load_at(1, row())]);
    assert_eq!(check_kernel(&per_subgroup), Ok(()), "the control");
    let per_block = kernel(vec![wg("a")], vec![load_at(1, row())]);
    assert!(refused(&per_block).contains("differ between its holders"));
    // a thread index differs between the lanes of a subgroup
    let tid = exec(ExecId::ThreadIdx(0));
    let per_lane = kernel(vec![sg("a")], vec![load_at(1, tid)]);
    assert!(refused(&per_lane).contains("differ between its holders"));
    let fill = kernel(
        vec![sg("a")],
        vec![Stmt::TileFill {
            d: 1,
            // the input element this thread loaded
            value: ScalarExpr::Local(0),
        }],
    );
    assert!(refused(&fill).contains("differ between its holders"));
}

/// `if (cond) return;` then a fill and a store.
fn return_then_store(tile: AllocDecl, cond: ScalarExpr) -> KernelFn {
    kernel(
        vec![tile],
        vec![
            Stmt::If {
                cond,
                then: Block(vec![Stmt::Return]),
                els: Block(vec![]),
            },
            Stmt::TileFill {
                d: 1,
                value: ScalarExpr::Const(1.0),
            },
            store(1),
        ],
    )
}

#[test]
fn a_tile_statement_after_some_holders_returned_is_refused() {
    let first_subgroup = || bin(BinaryOp::CmpEq, exec(ExecId::SubgroupId), u(0));
    let first_lane = bin(BinaryOp::CmpEq, exec(ExecId::LaneId), u(0));
    // a whole subgroup leaving takes no lane from another subgroup's tile
    let control = return_then_store(sg("a"), first_subgroup());
    assert_eq!(check_kernel(&control), Ok(()), "the control");
    // but it does take threads, the storing one among them, from the block's
    let k = return_then_store(wg("a"), first_subgroup());
    assert!(refused(&k).contains("after a Return"));
    let k = return_then_store(sg("a"), first_lane);
    assert!(refused(&k).contains("after a Return"));
}

/// A callee reads its buffer parameter with ordinary loads, which no tile allows.
#[test]
fn a_tile_is_not_passed_to_a_callee() {
    let callee = KernelFn::new(
        "peek",
        F32,
        vec![Param::buffer("b", F32, BufferRole::Read, Some(1))],
        vec![LocalDecl::scalar(F32)],
        Block(vec![Stmt::Load {
            local: 0,
            place: at(0, u(0)),
        }]),
    );
    let pass = |alloc: u32| {
        let entry = kernel(
            vec![
                sg("a"),
                wg("b"),
                AllocDecl::new("t", MemorySpace::Tensor, F32, Extent::Static(128)),
            ],
            vec![Stmt::Call {
                callee: 1,
                args: vec![CallArg::Alloc(alloc)],
                result: None,
            }],
        );
        check_module(&Module::new(vec![entry, callee.clone()]), 0)
    };
    assert_eq!(pass(0), Ok(()), "the control: a Shared allocation");
    for (alloc, why) in [
        (1, "a tile passed to a callee"),
        (2, "a tile passed to a callee"),
        (3, "tensor memory passed to a callee"),
    ] {
        let got = format!("{:?}", pass(alloc));
        assert!(got.contains(why), "{got}");
    }
}
