// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A tensor-memory address chosen at run time** (union row CuTe 18, in part). There is no tensor-memory pointer: an
//! allocation is named by its index and addressed by column, and the column of `Stmt::Tcgen05St` and `Stmt::Tcgen05Ld` is
//! an ordinary integer expression, so "pointer plus offset" is that expression, chosen and computed while the kernel runs.
//!
//! What this does not give, and why the row stays open: the address cannot be **passed to a function**, because a tensor
//! allocation is refused as a call argument.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, CallArg, KernelFn, LocalDecl, Module, Param, Place, Stmt, TmemShape, Unroll,
    check_kernel, check_module,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::U32;

const COLS: u32 = 32;
const THREADS: u32 = 32;

fn u(v: u32) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn l(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
}

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}

fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Mul(Box::new(a), Box::new(b))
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

fn load(local: u32, buffer: u32, i: ScalarExpr) -> Stmt {
    Stmt::Load {
        local,
        place: Place::Logical {
            buffer,
            coords: vec![i],
        },
    }
}

fn store_out(i: ScalarExpr, value: ScalarExpr) -> Stmt {
    Stmt::Store {
        place: Place::Logical {
            buffer: 0,
            coords: vec![i],
        },
        value,
    }
}

fn st(col: ScalarExpr, count: u32, src: u32) -> Stmt {
    Stmt::Tcgen05St {
        dst: 0,
        col,
        count,
        src,
        shape: TmemShape::L32B32,
        pack: false,
    }
}

fn ld(col: ScalarExpr, count: u32, dst: u32) -> Stmt {
    Stmt::Tcgen05Ld {
        src: 0,
        col,
        count,
        dst,
        shape: TmemShape::L32B32,
        red: None,
        pack: false,
        compress: None,
    }
}

/// `ctl[0]` picks the base (column 4 or 20) and `ctl[1]` is added to it.
fn chosen() -> ScalarExpr {
    let base = ScalarExpr::Select(
        Box::new(ScalarExpr::Binary(
            BinaryOp::CmpNe,
            Box::new(l(2)),
            Box::new(u(0)),
        )),
        Box::new(u(4)),
        Box::new(u(20)),
    );
    add(base, l(3))
}

/// Allocate, zero the whole lane, and load the two control words into locals 2 and 3.
fn setup() -> Vec<Stmt> {
    let mut body = vec![
        thread0(Stmt::Tcgen05Alloc { d: 0, ncols: COLS }),
        Stmt::barrier(Scope::Block),
    ];
    body.extend((0..COLS).map(|c| Stmt::Store {
        place: at(1, u(c)),
        value: u(0),
    }));
    body.extend([
        st(u(0), COLS, 1),
        Stmt::Tcgen05WaitSt,
        Stmt::barrier(Scope::Block),
        load(2, 1, u(0)),
        load(3, 1, u(1)),
    ]);
    body
}

/// Write two columns at `addr`.
fn write_at(addr: ScalarExpr) -> Vec<Stmt> {
    let mut body: Vec<Stmt> = (0..2)
        .map(|c| Stmt::Store {
            place: at(2, u(c)),
            value: add(mul(tid(), u(10)), u(c + 1)),
        })
        .collect();
    body.extend([
        st(addr, 2, 2),
        Stmt::Tcgen05WaitSt,
        Stmt::barrier(Scope::Block),
    ]);
    body
}

/// Write to `out` the whole lane, and after it the one word read back at `addr + 1`; then release.
fn read_out(addr: ScalarExpr) -> Vec<Stmt> {
    let copy_lane = Stmt::For {
        unroll: Unroll::None,
        local: 1,
        start: u(0),
        end: u(COLS),
        step: u(1),
        body: Block(vec![
            Stmt::Load {
                local: 0,
                place: at(1, l(1)),
            },
            store_out(add(mul(tid(), u(COLS)), l(1)), l(0)),
        ]),
    };
    vec![
        ld(u(0), COLS, 1),
        ld(add(addr, u(1)), 1, 2),
        copy_lane,
        Stmt::Load {
            local: 0,
            place: at(2, u(0)),
        },
        store_out(add(u(THREADS * COLS), tid()), l(0)),
        Stmt::barrier(Scope::Block),
        thread0(Stmt::Tcgen05Dealloc { d: 0, ncols: COLS }),
    ]
}

/// The lane zeroed, two columns written at `addr`, and both read-backs in `out`.
fn kernel(addr: ScalarExpr) -> KernelFn {
    let mut body = setup();
    body.extend(write_at(addr.clone()));
    body.extend(read_out(addr));
    let decl = |name, space, n| AllocDecl::new(name, space, U32, Extent::Static(n));
    let mut k = KernelFn::new(
        "tmem_offset",
        U32,
        vec![
            Param::buffer("out", U32, BufferRole::Write, Some(1)),
            Param::buffer("ctl", U32, BufferRole::Read, Some(1)),
        ],
        vec![LocalDecl::scalar(U32); 4],
        Block(body),
    )
    .with_launch(LaunchShape::new([THREADS, 1, 1], [1, 1, 1]).with_subgroup(32, 32));
    k.allocs = vec![
        decl("tmem", MemorySpace::Tensor, 128 * COLS),
        decl("lane", MemorySpace::Private, COLS),
        decl("frag", MemorySpace::Private, 2),
    ];
    k
}

fn words(vals: &[u32]) -> KernelArg {
    let bytes = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    KernelArg::Buffer(TypedBuffer::new(
        U32,
        vec![vals.len() as i64],
        vec![1],
        bytes,
    ))
}

fn run(k: &KernelFn, ctl: [u32; 2]) -> Vec<u32> {
    assert_eq!(check_kernel(k), Ok(()), "well formed");
    let mut args = [
        words(&vec![0; (THREADS * COLS + THREADS) as usize]),
        words(&ctl),
    ];
    run_launch(k, &mut args).unwrap_or_else(|e| panic!("{e:?}"));
    let KernelArg::Buffer(out) = &args[0] else {
        unreachable!("a buffer")
    };
    out.bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Lane `t` is zero but for the two words at `col`; then one word per thread, the second of them.
fn expected(col: u32) -> Vec<u32> {
    let mut out = vec![0; (THREADS * COLS) as usize];
    for t in 0..THREADS {
        let at = (t * COLS + col) as usize;
        out[at] = t * 10 + 1;
        out[at + 1] = t * 10 + 2;
    }
    out.extend((0..THREADS).map(|t| t * 10 + 2));
    out
}

#[test]
fn cute_18_an_offset_chosen_at_run_time_addresses_tensor_memory() {
    let k = kernel(chosen());
    for (ctl, col) in [([1, 2], 6), ([0, 3], 23), ([0, 0], 20)] {
        assert_eq!(run(&k, ctl), expected(col), "ctl {ctl:?}");
    }
    // mutant: the offset read at run time is dropped from the address
    let mutant = ScalarExpr::Select(
        Box::new(ScalarExpr::Binary(
            BinaryOp::CmpNe,
            Box::new(l(2)),
            Box::new(u(0)),
        )),
        Box::new(u(4)),
        Box::new(u(20)),
    );
    assert_ne!(run(&kernel(mutant), [1, 2]), expected(6));
}

/// `main` passes its allocation in `space` to a function that stores through a buffer parameter.
fn passes(space: MemorySpace) -> Module {
    let launch = LaunchShape::new([THREADS, 1, 1], [1, 1, 1]).with_subgroup(32, 32);
    let mut main = KernelFn::new(
        "main",
        U32,
        vec![],
        vec![],
        Block(vec![Stmt::Call {
            callee: 1,
            args: vec![CallArg::Alloc(0)],
            result: None,
        }]),
    )
    .with_launch(launch);
    main.allocs = vec![AllocDecl::new("a", space, U32, Extent::Static(COLS))];
    let put = KernelFn::new(
        "put",
        U32,
        vec![Param::buffer("p", U32, BufferRole::Write, Some(1))],
        vec![],
        Block(vec![store_out(u(0), u(7))]),
    );
    Module::new(vec![main, put])
}

/// The part that stays open: a tensor allocation cannot be passed to a function.
#[test]
fn cute_18_tensor_memory_is_refused_as_a_call_argument() {
    assert_eq!(
        check_module(&passes(MemorySpace::Shared), 0),
        Ok(()),
        "control"
    );
    let refused = check_module(&passes(MemorySpace::Tensor), 0);
    assert!(
        format!("{refused:?}").contains("tensor memory passed to a callee"),
        "{refused:?}"
    );
}
