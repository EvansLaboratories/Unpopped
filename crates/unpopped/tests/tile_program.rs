// SPDX-License-Identifier: MIT OR Apache-2.0
//! A block-level program lowered to the thread layer (ROADMAP U65 option B, slice 1): the lowered kernel on the launch oracle
//! must equal the array interpreter, bit for bit, on every case; and each decline and each refusal is named, with an accepted
//! control beside it.

use unpopped::kernel::BufferRole;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped::tile_program::TileExpr as X;
use unpopped::tile_program::{
    TileArg, TileError, TileParam, TileProgram, TileStmt, check_tile_program, interpret,
    lower_block_spmd,
};
use unpopped_vocab::ElementKind::F32;

fn buf(name: &str, role: BufferRole) -> TileParam {
    TileParam::Buffer {
        name: name.into(),
        role,
    }
}

fn b(e: X) -> Box<X> {
    Box::new(e)
}

fn f32_buffer(v: &[f32]) -> KernelArg {
    let bytes = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    KernelArg::Buffer(TypedBuffer::new(F32, vec![v.len() as i64], vec![1], bytes))
}

fn read_f32(a: &KernelArg) -> Vec<f32> {
    let KernelArg::Buffer(t) = a else {
        panic!("not a buffer")
    };
    t.bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Run `p` both ways over `grid` blocks and return `(interpreter buffers, lowered-kernel buffers)`; every `f32` buffer argument
/// is given as data, every scalar as `Some`.
fn both(
    p: &TileProgram,
    grid: u32,
    data: &[Option<Vec<f32>>],
    scalars: &[u32],
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut sc = scalars.iter();
    let mut targs = Vec::new();
    let mut kargs = Vec::new();
    for d in data {
        match d {
            Some(v) => {
                targs.push(TileArg::Buffer(v.clone()));
                kargs.push(f32_buffer(v));
            }
            None => {
                let s = *sc.next().expect("a scalar per None");
                targs.push(TileArg::Scalar(s));
                kargs.push(KernelArg::Int(i128::from(s)));
            }
        }
    }
    interpret(p, grid, &mut targs).unwrap_or_else(|e| panic!("interpret: {e:?}"));
    let k = lower_block_spmd(p, grid).unwrap_or_else(|e| panic!("lower: {e:?}"));
    run_launch(&k, &mut kargs).unwrap_or_else(|e| panic!("launch: {e:?}"));
    let from_t = targs
        .iter()
        .filter_map(|a| match a {
            TileArg::Buffer(v) => Some(v.clone()),
            TileArg::Scalar(_) => None,
        })
        .collect();
    let from_k = kargs
        .iter()
        .filter(|a| matches!(a, KernelArg::Buffer(_)))
        .map(read_f32)
        .collect();
    (from_t, from_k)
}

fn bits(v: &[Vec<f32>]) -> Vec<Vec<u32>> {
    v.iter()
        .map(|r| r.iter().map(|x| x.to_bits()).collect())
        .collect()
}

/// `out[pid*T + i] = where(offs < n, x[offs] * 2 + 1, -1)`: element-wise, `where`, a masked load and a masked store, with `n` not a
/// multiple of the tile so the last block is partly masked.
fn axpb(block: u32, tile: u32) -> TileProgram {
    let mut p = TileProgram::new(
        "axpb",
        vec![
            buf("x", BufferRole::Read),
            buf("out", BufferRole::Write),
            TileParam::Scalar { name: "n".into() },
        ],
        block,
        tile,
    );
    let offs = X::Add(b(X::Mul(b(X::ProgramId), b(X::ConstU(tile)))), b(X::Arange));
    let live = X::Lt(b(X::Var(0)), b(X::Scalar(2)));
    p.body = vec![
        TileStmt::Let(0, offs),
        TileStmt::Let(1, live),
        TileStmt::Let(
            2,
            X::Load {
                buffer: 0,
                offsets: b(X::Var(0)),
                mask: Some(b(X::Var(1))),
                other: 0.0,
            },
        ),
        TileStmt::Let(
            3,
            X::Where(
                b(X::Lt(b(X::Var(2)), b(X::ConstF(0.0)))),
                b(X::ConstF(-1.0)),
                b(X::Add(
                    b(X::Mul(b(X::Var(2)), b(X::ConstF(2.0)))),
                    b(X::ConstF(1.0)),
                )),
            ),
        ),
        TileStmt::Store {
            buffer: 1,
            offsets: X::Var(0),
            value: X::Var(3),
            mask: Some(X::Var(1)),
        },
    ];
    p
}

#[test]
fn element_wise_where_and_a_masked_load_store_equal_the_interpreter() {
    for (block, tile) in [(4, 4), (4, 12), (8, 8), (8, 32), (1, 5)] {
        let p = axpb(block, tile);
        assert_eq!(check_tile_program(&p), Ok(()), "{block}x{tile}");
        let n = tile as usize * 3 - 2; // the last block is partly masked
        let x: Vec<f32> = (0..n).map(|i| (i as f32 - 7.0) * 0.5).collect();
        let out = vec![1234.5f32; n + 2]; // the two words past `n` must stay 1234.5
        let (t, k) = both(&p, 3, &[Some(x), Some(out), None], &[n as u32]);
        assert_eq!(bits(&t), bits(&k), "{block}x{tile}");
        assert!(
            t[1][..n].iter().all(|v| *v != 1234.5),
            "every live element written"
        );
        assert_eq!(
            &t[1][n..],
            &[1234.5, 1234.5],
            "masked-off elements untouched"
        );
    }
}

/// `out[pid] = sum(x[pid*T + arange])` broadcast back and stored by element 0 only (a mask on `arange < 1`).
fn block_sum(block: u32, tile: u32) -> TileProgram {
    block_reduce(block, tile, X::Sum)
}

/// As `block_sum`, with the whole-tile reduction `red` (`X::Sum`, `X::Max`, `X::Min`, `X::Prod`).
fn block_reduce(block: u32, tile: u32, red: fn(Box<X>) -> X) -> TileProgram {
    let mut p = TileProgram::new(
        "bsum",
        vec![buf("x", BufferRole::Read), buf("out", BufferRole::Write)],
        block,
        tile,
    );
    let offs = X::Add(b(X::Mul(b(X::ProgramId), b(X::ConstU(tile)))), b(X::Arange));
    p.body = vec![
        TileStmt::Let(
            0,
            X::Load {
                buffer: 0,
                offsets: b(offs),
                mask: None,
                other: 0.0,
            },
        ),
        TileStmt::Let(1, red(b(X::Var(0)))),
        TileStmt::Store {
            buffer: 1,
            offsets: X::ProgramId,
            value: X::Var(1),
            mask: Some(X::Lt(b(X::Arange), b(X::ConstU(1)))),
        },
    ];
    p
}

#[test]
fn a_sum_follows_the_stated_tree_order_and_equals_the_interpreter() {
    // magnitudes chosen so the order of additions changes the f32 result
    let mk = |tile: usize| -> Vec<f32> {
        (0..tile * 2)
            .map(|i| match i % 5 {
                0 => 1.0e8,
                1 => 1.0,
                2 => -1.0e8,
                3 => 0.1,
                _ => 3.25,
            })
            .collect()
    };
    let mut saw_order_matters = false;
    for (block, tile) in [(2u32, 2u32), (4, 4), (4, 16), (8, 24), (16, 16), (1, 7)] {
        let p = block_sum(block, tile);
        assert_eq!(check_tile_program(&p), Ok(()), "{block}x{tile}");
        let x = mk(tile as usize);
        let (t, k) = both(&p, 2, &[Some(x.clone()), Some(vec![0.0; 2])], &[]);
        assert_eq!(
            bits(&t),
            bits(&k),
            "{block}x{tile}: lowered kernel vs interpreter"
        );
        let naive: f32 = x[..tile as usize].iter().sum();
        saw_order_matters |= naive.to_bits() != t[1][0].to_bits();
    }
    assert!(
        saw_order_matters,
        "control: the data must make the stated order differ from a left-to-right sum, or this test could not tell"
    );
}

#[test]
fn dot_and_trans_decline_by_name_and_a_malformed_program_is_refused_by_rule() {
    let mut p = axpb(4, 4);
    p.body
        .push(TileStmt::Let(9, X::Dot(b(X::Var(2)), b(X::Var(2)))));
    assert!(matches!(check_tile_program(&p), Err(TileError::Declined(m)) if m.starts_with("dot")));
    assert!(matches!(lower_block_spmd(&p, 1), Err(TileError::Declined(m)) if m.starts_with("dot")));
    let mut p = axpb(4, 4);
    p.body.push(TileStmt::Let(9, X::Trans(b(X::Var(2)))));
    assert!(
        matches!(check_tile_program(&p), Err(TileError::Declined(m)) if m.starts_with("trans"))
    );

    // accepted control for each refusal below: the unmodified program checks
    assert_eq!(check_tile_program(&axpb(4, 4)), Ok(()));
    let bad = |edit: &dyn Fn(&mut TileProgram), want: &str| {
        let mut p = axpb(4, 4);
        edit(&mut p);
        match check_tile_program(&p) {
            Err(TileError::Malformed(m)) => assert!(m.contains(want), "{m:?} lacks {want:?}"),
            other => panic!("expected a refusal naming {want:?}, got {other:?}"),
        }
    };
    bad(&|p| p.block = 3, "power of two");
    bad(&|p| p.tile = 6, "multiple of the block");
    bad(
        &|p| p.body[1] = TileStmt::Let(1, X::Var(7)),
        "before it is bound",
    );
    bad(
        &|p| p.body[3] = TileStmt::Let(3, X::Where(b(X::Var(2)), b(X::Var(2)), b(X::Var(2)))),
        "not a predicate",
    );
    bad(
        &|p| {
            p.body[4] = TileStmt::Store {
                buffer: 0,
                offsets: X::Var(0),
                value: X::Var(3),
                mask: None,
            }
        },
        "not writable",
    );
    bad(
        &|p| p.body[0] = TileStmt::Let(0, X::Add(b(X::Arange), b(X::ConstF(1.0)))),
        "different kinds",
    );
    bad(
        &|p| {
            p.body[4] = TileStmt::Store {
                buffer: 1,
                offsets: X::Var(0),
                value: X::Var(1),
                mask: None,
            }
        },
        "not `f32`",
    );
    let store = |offsets: u32, mask: Option<u32>| TileStmt::Store {
        buffer: 1,
        offsets: X::Var(offsets),
        value: X::Var(3),
        mask: mask.map(X::Var),
    };
    bad(
        &|p| p.body[4] = store(2, Some(1)),
        "offsets that are not `u32`",
    );
    bad(&|p| p.body[4] = store(0, Some(0)), "not a predicate");
}

/// `out[i] = x[i] - 1` where `i < n`, and the fill `7.5` minus 1 elsewhere: a subtraction and a masked load's fill value,
/// neither of which the other programs use. The values are written out, not only compared with the interpreter.
#[test]
fn a_subtraction_and_a_masked_loads_fill_are_the_stated_values() {
    let mut p = TileProgram::new(
        "sub_fill",
        vec![
            buf("x", BufferRole::Read),
            buf("out", BufferRole::Write),
            TileParam::Scalar { name: "n".into() },
        ],
        4,
        4,
    );
    p.body = vec![
        TileStmt::Let(0, X::Arange),
        TileStmt::Let(1, X::Lt(b(X::Var(0)), b(X::Scalar(2)))),
        TileStmt::Let(
            2,
            X::Load {
                buffer: 0,
                offsets: b(X::Var(0)),
                mask: Some(b(X::Var(1))),
                other: 7.5,
            },
        ),
        TileStmt::Store {
            buffer: 1,
            offsets: X::Var(0),
            value: X::Sub(b(X::Var(2)), b(X::ConstF(1.0))),
            mask: None,
        },
    ];
    assert_eq!(check_tile_program(&p), Ok(()));
    let x = vec![10.0f32, 20.0, 30.0, 40.0];
    let (t, k) = both(&p, 1, &[Some(x), Some(vec![0.0; 4]), None], &[2]);
    assert_eq!(bits(&t), bits(&k));
    assert_eq!(t[1], [9.0, 19.0, 6.5, 6.5]);
}

#[test]
fn an_unmasked_out_of_range_access_is_refused_by_both_sides() {
    // the lowered kernel's checker-run launch and the interpreter must agree that this is an error, not a silent wrap
    let mut p = block_sum(4, 4);
    let TileStmt::Let(_, X::Load { mask, .. }) = &mut p.body[0] else {
        unreachable!()
    };
    *mask = None;
    let mut targs = vec![TileArg::Buffer(vec![1.0; 3]), TileArg::Buffer(vec![0.0; 1])];
    assert!(
        interpret(&p, 1, &mut targs).is_err(),
        "interpreter refuses a read past the buffer"
    );
    let k = lower_block_spmd(&p, 1).unwrap();
    let mut kargs = vec![f32_buffer(&[1.0; 3]), f32_buffer(&[0.0])];
    assert!(
        run_launch(&k, &mut kargs).is_err(),
        "the oracle refuses it too"
    );
}

/// `out[(T - 1) - i] = x[i]`: an unsigned subtraction in the offsets, run both ways. A subtraction read as an addition
/// reaches past the buffer, and a reversed copy is not a forward one.
#[test]
fn an_unsigned_subtraction_in_the_offsets_reverses_the_tile() {
    for (block, tile) in [(4, 4), (4, 8), (1, 3)] {
        let mut p = TileProgram::new(
            "reverse",
            vec![buf("x", BufferRole::Read), buf("out", BufferRole::Write)],
            block,
            tile,
        );
        let rev = X::Sub(b(X::ConstU(tile - 1)), b(X::Arange));
        p.body = vec![
            TileStmt::Let(
                0,
                X::Load {
                    buffer: 0,
                    offsets: b(X::Arange),
                    mask: None,
                    other: 0.0,
                },
            ),
            TileStmt::Store {
                buffer: 1,
                offsets: rev,
                value: X::Var(0),
                mask: None,
            },
        ];
        let x: Vec<f32> = (0..tile).map(|i| i as f32 + 1.0).collect();
        let want: Vec<f32> = x.iter().rev().copied().collect();
        let (t, k) = both(&p, 1, &[Some(x), Some(vec![0.0; tile as usize])], &[]);
        assert_eq!(t[1], want, "interpreter {block}x{tile}");
        assert_eq!(bits(&t), bits(&k), "{block}x{tile}");
    }
}

/// The reduction's result per block, from the interpreter and from the lowered kernel (which must agree bit for bit).
fn reduced(red: fn(Box<X>) -> X, block: u32, tile: u32, x: &[f32]) -> Vec<u32> {
    let p = block_reduce(block, tile, red);
    assert_eq!(check_tile_program(&p), Ok(()), "{block}x{tile}");
    let grid = (x.len() / tile as usize) as u32;
    let (t, k) = both(
        &p,
        grid,
        &[Some(x.to_vec()), Some(vec![0.0; grid as usize])],
        &[],
    );
    assert_eq!(
        bits(&t),
        bits(&k),
        "{block}x{tile}: lowered kernel vs interpreter"
    );
    t[1].iter().map(|v| v.to_bits()).collect()
}

#[test]
fn max_and_min_pick_the_extreme_wherever_it_sits_and_equal_the_interpreter() {
    for (block, tile) in [(2u32, 2u32), (4, 4), (4, 16), (8, 24), (16, 16), (1, 7)] {
        let n = tile as usize;
        // the maximum and the minimum placed at every position in turn: a fold that skips a slot or a lane is caught
        for at in 0..n {
            let mut x: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5 - 3.0).collect();
            x[at] = 100.0;
            x[(at + 1) % n] = -100.0;
            assert_eq!(
                f32::from_bits(reduced(X::Max, block, tile, &x)[0]),
                100.0,
                "{block}x{tile} at {at}"
            );
            assert_eq!(
                f32::from_bits(reduced(X::Min, block, tile, &x)[0]),
                -100.0,
                "{block}x{tile} at {at}"
            );
        }
    }
}

#[test]
fn a_nan_wins_and_a_tie_between_signed_zeros_is_decided_by_the_stated_order() {
    let (block, tile) = (4u32, 8u32);
    let mut x = vec![1.0f32; 8];
    x[5] = f32::NAN;
    assert!(
        f32::from_bits(reduced(X::Max, block, tile, &x)[0]).is_nan(),
        "max: NaN wins"
    );
    assert!(
        f32::from_bits(reduced(X::Min, block, tile, &x)[0]).is_nan(),
        "min: NaN wins"
    );
    // two NaNs with different payloads: the first in tree order is the result (thread 1 holds slots 1 and 5)
    let mut x = vec![0.0f32; 8];
    x[5] = f32::from_bits(0x7fc0_0001);
    x[2] = f32::from_bits(0x7fc0_0002);
    let (t, _) = (reduced(X::Max, block, tile, &x)[0], ());
    assert_eq!(
        t, 0x7fc0_0002,
        "the NaN of the earlier thread in the halving order wins"
    );
    // -0.0 and +0.0 tie: the operand earlier in the tree is kept, so moving the +0.0 changes the sign of the result
    let mut a = vec![-0.0f32; 8];
    a[0] = 0.0;
    let mut c = vec![-0.0f32; 8];
    c[7] = 0.0;
    let (ra, rc) = (
        reduced(X::Max, block, tile, &a)[0],
        reduced(X::Max, block, tile, &c)[0],
    );
    assert_eq!(ra, 0.0f32.to_bits(), "+0.0 first in the tree is kept");
    assert_eq!(
        rc,
        (-0.0f32).to_bits(),
        "-0.0 earlier in the tree is kept over a later +0.0"
    );
    let (ma, mc) = (
        reduced(X::Min, block, tile, &a)[0],
        reduced(X::Min, block, tile, &c)[0],
    );
    assert_eq!(
        (ma, mc),
        (ra, rc),
        "min keeps the earlier operand on a tie, as max does"
    );
}

#[test]
fn prod_follows_the_stated_tree_order_and_equals_the_interpreter() {
    let mut saw_order_matters = false;
    for (block, tile) in [(2u32, 2u32), (4, 4), (4, 16), (8, 24), (16, 16), (1, 7)] {
        let x: Vec<f32> = (0..tile as usize)
            .map(|i| [1.1f32, 0.9, 1.0000001, 3.3, 0.3, 1.7, 0.61][i % 7])
            .collect();
        let got = f32::from_bits(reduced(X::Prod, block, tile, &x)[0]);
        let naive = x.iter().fold(1.0f32, |a, v| a * v);
        saw_order_matters |= naive.to_bits() != got.to_bits();
    }
    assert!(
        saw_order_matters,
        "control: the data must make the stated order differ from a left-to-right product"
    );
}

#[test]
fn a_reduction_of_a_tile_that_is_not_f32_is_refused_with_an_accepted_control() {
    let ok = block_reduce(4, 4, X::Max);
    assert_eq!(check_tile_program(&ok), Ok(()));
    for red in [X::Sum as fn(Box<X>) -> X, X::Max, X::Min, X::Prod] {
        let mut p = block_reduce(4, 4, red);
        p.body[1] = TileStmt::Let(1, red(b(X::Arange)));
        assert!(
            matches!(check_tile_program(&p), Err(TileError::Malformed(m)) if m.contains("not `f32`")),
            "a `u32` tile"
        );
    }
}
