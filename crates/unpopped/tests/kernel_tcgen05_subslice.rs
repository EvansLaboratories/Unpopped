// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A sub-range of a tensor-memory allocation** (union rows Triton 59 and Mojo 10): `Stmt::Tcgen05St` and `Stmt::Tcgen05Ld`
//! take the first column as an ordinary integer expression, so a sub-range of the columns is the allocation read at an offset.
//! No view statement is needed. Each claim is compared with a hand-written expected array and has a mutant that moves it.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, TmemShape, Unroll, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::U32;

const COLS: u32 = 32;
const THREADS: u32 = 32;

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn at(alloc: u32, index: ScalarExpr) -> Place {
    Place::Alloc { alloc, index }
}

fn thread0(st: Stmt) -> Stmt {
    Stmt::If {
        cond: ScalarExpr::Binary(BinaryOp::CmpEq, Box::new(tid()), Box::new(u(0))),
        then: Block(vec![st]),
        els: Block(vec![]),
    }
}

fn store(alloc: u32, index: i64, value: ScalarExpr) -> Stmt {
    Stmt::Store {
        place: at(alloc, u(index)),
        value,
    }
}

fn sub_store(col: i64, count: u32) -> Stmt {
    Stmt::Tcgen05St {
        dst: 0,
        col: u(col),
        count,
        src: 2,
        shape: TmemShape::L32B32,
        pack: false,
    }
}

/// Read the whole lane back into private memory, then copy it to the output row of this thread.
fn read_back() -> Vec<Stmt> {
    vec![
        Stmt::Tcgen05Ld {
            src: 0,
            col: u(0),
            count: COLS,
            dst: 1,
            shape: TmemShape::L32B32,
            red: None,
            pack: false,
            compress: None,
        },
        Stmt::For {
            unroll: Unroll::None,
            local: 1,
            start: u(0),
            end: u(COLS.into()),
            step: u(1),
            body: Block(vec![
                Stmt::Load {
                    local: 0,
                    place: at(1, ScalarExpr::Local(1)),
                },
                Stmt::Store {
                    place: Place::Logical {
                        buffer: 0,
                        coords: vec![ScalarExpr::Add(
                            Box::new(ScalarExpr::Mul(Box::new(tid()), Box::new(u(COLS.into())))),
                            Box::new(ScalarExpr::Local(1)),
                        )],
                    },
                    value: ScalarExpr::Local(0),
                },
            ]),
        },
    ]
}

/// Zero the whole lane, then write a two-column sub-range at `first` and a one-column sub-range at `second`.
fn kernel(first: i64, second: i64) -> KernelFn {
    let t10 = ScalarExpr::Mul(Box::new(tid()), Box::new(u(10)));
    let plus = |k: i64| ScalarExpr::Add(Box::new(t10.clone()), Box::new(u(k)));
    let mut body = vec![
        thread0(Stmt::Tcgen05Alloc { d: 0, ncols: COLS }),
        Stmt::barrier(Scope::Block),
    ];
    body.extend((0..COLS).map(|c| store(1, c.into(), u(0))));
    body.extend([
        Stmt::Tcgen05St {
            dst: 0,
            col: u(0),
            count: COLS,
            src: 1,
            shape: TmemShape::L32B32,
            pack: false,
        },
        Stmt::Tcgen05WaitSt,
        Stmt::barrier(Scope::Block),
        store(2, 0, plus(1)),
        store(2, 1, plus(2)),
        sub_store(first, 2),
        Stmt::Tcgen05WaitSt,
        Stmt::barrier(Scope::Block),
        store(2, 0, plus(3)),
        sub_store(second, 1),
        Stmt::Tcgen05WaitSt,
        Stmt::barrier(Scope::Block),
    ]);
    body.extend(read_back());
    body.extend([
        Stmt::barrier(Scope::Block),
        thread0(Stmt::Tcgen05Dealloc { d: 0, ncols: COLS }),
    ]);
    let decl = |name, space, n| AllocDecl::new(name, space, U32, Extent::Static(n));
    let mut k = KernelFn::new(
        "subslice",
        U32,
        vec![Param::buffer("out", U32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(U32), LocalDecl::scalar(U32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([THREADS, 1, 1], [1, 1, 1]).with_subgroup(32, 32));
    k.allocs = vec![
        decl("tmem", MemorySpace::Tensor, 128 * COLS),
        decl("raw", MemorySpace::Private, COLS),
        decl("frag", MemorySpace::Private, 2),
    ];
    k
}

fn run(k: &KernelFn) -> Result<Vec<u32>, KernelTrap> {
    check_kernel(k).expect("checks");
    let len = (THREADS * COLS) as usize;
    let mut args = [KernelArg::Buffer(TypedBuffer::new(
        U32,
        vec![len as i64],
        vec![1],
        vec![0; len * 4],
    ))];
    run_launch(k, &mut args)?;
    let KernelArg::Buffer(b) = &args[0] else {
        unreachable!("a buffer")
    };
    Ok(b.bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

/// Lane `t`'s expected row: zero except the written columns.
fn expected(first: i64, second: i64) -> Vec<u32> {
    let mut out = vec![0u32; (THREADS * COLS) as usize];
    for t in 0..i64::from(THREADS) {
        let row = (t * i64::from(COLS)) as usize;
        out[row + first as usize] = (t * 10 + 1) as u32;
        out[row + first as usize + 1] = (t * 10 + 2) as u32;
        out[row + second as usize] = (t * 10 + 3) as u32;
    }
    out
}

#[test]
fn a_sub_range_written_at_a_column_offset_lands_there_and_nowhere_else() {
    assert_eq!(run(&kernel(4, 20)), Ok(expected(4, 20)));
}

#[test]
fn the_offset_is_what_places_it() {
    // mutant: the same writes one column along give a different lane
    assert_ne!(run(&kernel(5, 20)), Ok(expected(4, 20)));
    assert_eq!(run(&kernel(5, 20)), Ok(expected(5, 20)));
}

#[test]
fn two_sub_ranges_do_not_disturb_each_other() {
    // adjacent, then far apart: each keeps its own words
    assert_eq!(run(&kernel(6, 8)), Ok(expected(6, 8)));
    assert_eq!(run(&kernel(0, 31)), Ok(expected(0, 31)));
}
