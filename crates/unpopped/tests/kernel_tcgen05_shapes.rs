// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The `.shape` of `Stmt::Tcgen05Ld` / `Tcgen05St`** (union rows CuTe 46, Triton 59; PTX ISA 9.5 Figures 186-190).
//! The rows below are copied from the figures: for a lane, the `(thread, register)` holding each of its columns.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, TmemShape, Unroll, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{U16, U32};

const LO: TmemShape = TmemShape::L16B64 { upper: false };
const B128: TmemShape = TmemShape::L16B128 { upper: false };
const B256: TmemShape = TmemShape::L16B256 { upper: false };
const SPLIT: TmemShape = TmemShape::L16B32X2 {
    upper: false,
    split_lanes: 16,
    split_cols: 0,
};

/// `(shape, .num, lane, [(thread, register) per column])`.
type Row = (TmemShape, u32, u32, &'static [(u32, u32)]);

const FIGURES: &[Row] = &[
    // Figure 186, .32x32b.x2
    (TmemShape::L32B32, 2, 0, &[(0, 0), (0, 1)]),
    (TmemShape::L32B32, 2, 31, &[(31, 0), (31, 1)]),
    // Figure 187, .16x64b.x2
    (LO, 2, 0, &[(0, 0), (2, 0), (0, 1), (2, 1)]),
    (LO, 2, 1, &[(4, 0), (6, 0), (4, 1), (6, 1)]),
    (LO, 2, 8, &[(1, 0), (3, 0), (1, 1), (3, 1)]),
    (LO, 2, 15, &[(29, 0), (31, 0), (29, 1), (31, 1)]),
    // Figure 188, .16x128b.x1
    (B128, 1, 0, &[(0, 0), (1, 0), (2, 0), (3, 0)]),
    (B128, 1, 7, &[(28, 0), (29, 0), (30, 0), (31, 0)]),
    (B128, 1, 8, &[(0, 1), (1, 1), (2, 1), (3, 1)]),
    (B128, 1, 13, &[(20, 1), (21, 1), (22, 1), (23, 1)]),
    // Figure 189, .16x256b.x1
    (
        B256,
        1,
        0,
        &[
            (0, 0),
            (0, 1),
            (1, 0),
            (1, 1),
            (2, 0),
            (2, 1),
            (3, 0),
            (3, 1),
        ],
    ),
    (
        B256,
        1,
        6,
        &[
            (24, 0),
            (24, 1),
            (25, 0),
            (25, 1),
            (26, 0),
            (26, 1),
            (27, 0),
            (27, 1),
        ],
    ),
    (
        B256,
        1,
        8,
        &[
            (0, 2),
            (0, 3),
            (1, 2),
            (1, 3),
            (2, 2),
            (2, 3),
            (3, 2),
            (3, 3),
        ],
    ),
    (
        B256,
        1,
        15,
        &[
            (28, 2),
            (28, 3),
            (29, 2),
            (29, 3),
            (30, 2),
            (30, 3),
            (31, 2),
            (31, 3),
        ],
    ),
    // Figure 190, .16x32bx2.x1 with a 16-lane split
    (SPLIT, 1, 0, &[(0, 0)]),
    (SPLIT, 1, 15, &[(15, 0)]),
    (SPLIT, 1, 16, &[(16, 0)]),
    (SPLIT, 1, 31, &[(31, 0)]),
];

#[test]
fn every_figure_cell_is_where_the_figure_draws_it() {
    for &(shape, num, lane, row) in FIGURES {
        assert_eq!(row.len() as u32, num * shape.columns(), "{shape:?}");
        for (col, &(t, r)) in row.iter().enumerate() {
            assert_eq!(
                shape.cell(t, r),
                (lane, col as u32),
                "{shape:?} thread {t} register {r}"
            );
        }
    }
}

#[test]
fn a_warp_covers_its_lanes_once_and_the_upper_half_is_sixteen_lanes_down() {
    let upper = [
        TmemShape::L16B64 { upper: true },
        TmemShape::L16B128 { upper: true },
        TmemShape::L16B256 { upper: true },
    ];
    for (lower, upper) in [LO, B128, B256].into_iter().zip(upper) {
        let regs = lower.registers() * 2;
        let mut seen: Vec<(u32, u32)> = (0..32)
            .flat_map(|t| (0..regs).map(move |r| lower.cell(t, r)))
            .collect();
        seen.sort_unstable();
        let all: Vec<(u32, u32)> = (0..16)
            .flat_map(|l| (0..2 * lower.columns()).map(move |c| (l, c)))
            .collect();
        assert_eq!(seen, all, "{lower:?}");
        for t in 0..32 {
            for r in 0..regs {
                let (lane, col) = lower.cell(t, r);
                assert_eq!(upper.cell(t, r), (lane + 16, col), "{upper:?}");
            }
        }
    }
}

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn at(alloc: u32, index: ScalarExpr) -> Place {
    Place::Alloc { alloc, index }
}

const COLS: u32 = 32;
const THREADS: u32 = 64;

fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}

fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Mul(Box::new(a), Box::new(b))
}

fn thread0(st: Stmt) -> Stmt {
    Stmt::If {
        cond: ScalarExpr::Binary(BinaryOp::CmpEq, Box::new(tid()), Box::new(u(0))),
        then: Block(vec![st]),
        els: Block(vec![]),
    }
}

fn st(src: u32, shape: TmemShape, count: u32) -> Stmt {
    Stmt::Tcgen05St {
        dst: 0,
        col: u(0),
        count,
        src,
        shape,
        pack: false,
    }
}

/// Allocates the columns, zeroes the raw side and fills the fragment with `1000 t + r`.
fn setup(registers: u32) -> Vec<Stmt> {
    let mut body = vec![
        thread0(Stmt::Tcgen05Alloc { d: 0, ncols: COLS }),
        Stmt::barrier(Scope::Block),
    ];
    body.extend((0..COLS).map(|c| Stmt::Store {
        place: at(1, u(c.into())),
        value: u(0),
    }));
    body.extend((0..registers).map(|r| Stmt::Store {
        place: at(2, u(r.into())),
        value: add(mul(tid(), u(1000)), u(r.into())),
    }));
    body
}

/// Writes the first `n` elements of the allocation `src` to `out[t * COLS ..]`.
fn copy_out(src: u32, n: u32) -> Stmt {
    let index = add(mul(tid(), u(COLS.into())), ScalarExpr::Local(1));
    Stmt::For {
        unroll: Unroll::None,
        local: 1,
        start: u(0),
        end: u(n.into()),
        step: u(1),
        body: Block(vec![
            Stmt::Load {
                local: 0,
                place: at(src, ScalarExpr::Local(1)),
            },
            Stmt::Store {
                place: Place::Logical {
                    buffer: 0,
                    coords: vec![index],
                },
                value: ScalarExpr::Local(0),
            },
        ]),
    }
}

/// Two warps. Each thread clears its lane, stores `1000 t + r` with `shape`, then either loads its whole lane raw or,
/// with `back`, loads with the same shape; what it loaded goes to `out[t * COLS ..]`.
fn kernel(shape: TmemShape, count: u32, registers: u32, back: bool) -> KernelFn {
    let (dst, ld_shape, ld_count, n) = if back {
        (2, shape, count, registers)
    } else {
        (1, TmemShape::L32B32, COLS, COLS)
    };
    let mut body = setup(registers);
    body.extend([
        st(1, TmemShape::L32B32, COLS),
        Stmt::Tcgen05WaitSt,
        Stmt::barrier(Scope::Block),
        st(2, shape, count),
        Stmt::Tcgen05WaitSt,
        Stmt::barrier(Scope::Block),
        Stmt::Tcgen05Ld {
            src: 0,
            col: u(0),
            count: ld_count,
            dst,
            shape: ld_shape,
            red: None,
            pack: false,
            compress: None,
        },
        copy_out(dst, n),
        Stmt::barrier(Scope::Block),
        thread0(Stmt::Tcgen05Dealloc { d: 0, ncols: COLS }),
    ]);
    launched(body, registers)
}

fn launched(body: Vec<Stmt>, registers: u32) -> KernelFn {
    let decl = |name, space, n| AllocDecl::new(name, space, U32, Extent::Static(n));
    let launch = LaunchShape::new([THREADS, 1, 1], [1, 1, 1]).with_subgroup(32, 32);
    let mut k = KernelFn::new(
        "shapes",
        U32,
        vec![Param::buffer("out", U32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(U32), LocalDecl::scalar(U32)],
        Block(body),
    )
    .with_launch(launch);
    k.allocs = vec![
        decl("tmem", MemorySpace::Tensor, 128 * COLS),
        decl("raw", MemorySpace::Private, COLS),
        decl("frag", MemorySpace::Private, registers),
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

#[test]
fn a_stored_shape_lands_in_each_warps_own_lanes() {
    for &(shape, num, lane, row) in FIGURES {
        let out = run(&kernel(shape, num, num * shape.registers(), false)).expect("runs");
        for warp in 0..2 {
            for (col, &(t, r)) in row.iter().enumerate() {
                let got = out[((32 * warp + lane) * COLS) as usize + col];
                assert_eq!(got, 1000 * (32 * warp + t) + r, "{shape:?} lane {lane}");
            }
        }
    }
}

#[test]
fn a_load_takes_the_cells_the_same_shape_stored() {
    let upper_split = TmemShape::L16B32X2 {
        upper: false,
        split_lanes: 0,
        split_cols: 4,
    };
    for shape in [LO, B128, B256, SPLIT, upper_split] {
        let registers = 2 * shape.registers();
        let out = run(&kernel(shape, 2, registers, true)).expect("runs");
        for t in 0..THREADS {
            for r in 0..registers {
                let got = out[(t * COLS + r) as usize];
                assert_eq!(got, 1000 * t + r, "{shape:?} thread {t} register {r}");
            }
        }
    }
}

#[test]
fn a_split_that_lands_on_the_first_access_races() {
    let overlapping = TmemShape::L16B32X2 {
        upper: false,
        split_lanes: 0,
        split_cols: 0,
    };
    let r = run(&kernel(overlapping, 1, 1, false));
    assert!(matches!(r, Err(KernelTrap::DataRace)), "{r:?}");
}

#[test]
fn the_columns_of_the_whole_instruction_must_be_allocated() {
    // 32 columns: .16x256b.x4 fills them, .x8 does not; a split of 32 columns is past the end
    run(&kernel(B256, 4, 16, false)).expect("the control");
    let past_split = TmemShape::L16B32X2 {
        upper: false,
        split_lanes: 0,
        split_cols: COLS,
    };
    for (shape, count, registers) in [(B256, 8, 32), (past_split, 1, 1)] {
        let r = run(&kernel(shape, count, registers, false));
        assert!(
            matches!(r, Err(KernelTrap::AllocOutOfBounds { alloc: 0 })),
            "{r:?}"
        );
    }
}

#[test]
fn the_checker_bounds_num_registers_and_split() {
    let ok =
        |shape, count, registers| check_kernel(&kernel(shape, count, registers, false)).is_ok();
    assert!(ok(B128, 64, 128));
    assert!(!ok(B128, 128, 256), "no .16x128b.x128");
    assert!(ok(B256, 32, 128));
    assert!(!ok(B256, 64, 256), "no .16x256b.x64");
    assert!(!ok(B256, 2, 7), "eight registers are needed");
    assert!(!ok(LO, 3, 3), "not a power of two");
    let split = |upper, split_lanes| TmemShape::L16B32X2 {
        upper,
        split_lanes,
        split_cols: 0,
    };
    assert!(ok(split(false, 16), 1, 1));
    assert!(!ok(split(false, 17), 1, 1));
    assert!(ok(split(true, 0), 1, 1));
    assert!(!ok(split(true, 1), 1, 1));
}

#[test]
fn the_default_shape_is_left_out_of_stored_kernels() {
    let ld = |shape| Stmt::Tcgen05Ld {
        src: 0,
        col: u(0),
        count: 1,
        dst: 1,
        shape,
        red: None,
        pack: false,
        compress: None,
    };
    let plain = serde_json::to_string(&ld(TmemShape::L32B32)).unwrap();
    assert!(!plain.contains("shape"), "{plain}");
    for shape in [TmemShape::L32B32, LO, SPLIT] {
        let text = serde_json::to_string(&ld(shape)).unwrap();
        assert_eq!(serde_json::from_str::<Stmt>(&text).unwrap(), ld(shape));
    }
}

fn release() -> [Stmt; 2] {
    let dealloc = Stmt::Tcgen05Dealloc { d: 0, ncols: COLS };
    [Stmt::barrier(Scope::Block), thread0(dealloc)]
}

/// Fill the tensor memory's lanes, then run `tail`.
fn stored_then(tail: Vec<Stmt>) -> KernelFn {
    let mut body = setup(1);
    body.extend([st(1, TmemShape::L32B32, COLS)]);
    body.extend(tail);
    body.extend(release());
    launched(body, 1)
}

fn load_one() -> Stmt {
    Stmt::Tcgen05Ld {
        src: 0,
        col: u(0),
        count: 1,
        dst: 2,
        shape: TmemShape::L32B32,
        pack: false,
        red: None,
        compress: None,
    }
}

/// Lane 0 of the second warp's memory is overwritten by thread 32, after the loads of the same cells.
fn loaded_then(wait: &[Stmt]) -> KernelFn {
    let mut tail = vec![Stmt::Tcgen05WaitSt, Stmt::barrier(Scope::Block), load_one()];
    tail.extend_from_slice(wait);
    tail.extend([Stmt::barrier(Scope::Block), st(2, TmemShape::L32B32, 1)]);
    stored_then(tail)
}

#[test]
fn a_stored_cell_is_unusable_until_the_wait() {
    let barrier = || Stmt::barrier(Scope::Block);
    let waited = [Stmt::Tcgen05WaitSt, barrier(), load_one()];
    run(&stored_then(waited.to_vec())).expect("the control");
    // the storing thread's own load, another thread's load after a barrier, and a wait that comes too late
    for tail in [
        vec![load_one()],
        vec![barrier(), load_one()],
        vec![barrier(), thread0(load_one()), Stmt::Tcgen05WaitSt],
    ] {
        let r = run(&stored_then(tail));
        assert!(
            matches!(r, Err(KernelTrap::TensorStoreUnwaited { alloc: 0 })),
            "{r:?}"
        );
    }
}

#[test]
fn a_loaded_cell_is_written_only_after_the_wait() {
    run(&loaded_then(&[Stmt::Tcgen05WaitLd])).expect("the control");
    // `wait::st` does not complete a load
    for wait in [vec![], vec![Stmt::Tcgen05WaitSt]] {
        let r = run(&loaded_then(&wait));
        assert!(
            matches!(r, Err(KernelTrap::WriteToInFlightAsyncRead { alloc: 0 })),
            "{r:?}"
        );
    }
}

/// Every thread stores the 16-bit values `100 t + e` with `.unpack::16b`, loads them back with `.pack::16b` and stores
/// those 8 columns further on; its whole lane then goes to `out`.
/// Stores `halves` distinct u16 values per thread into register 3.
fn half_fill(halves: u32) -> impl Iterator<Item = Stmt> {
    let spec = CastSpec {
        to: U16,
        round: RoundMode::NearestEven,
        sat: Saturation::Wrap,
    };
    (0..halves).map(move |e| Stmt::Store {
        place: at(3, u(e.into())),
        value: ScalarExpr::Cast(Box::new(add(mul(tid(), u(100)), u(e.into()))), spec),
    })
}

fn packed_kernel(shape: TmemShape, registers: u32) -> KernelFn {
    let halves = 2 * registers;
    let mut body = setup(1);
    body.extend(half_fill(halves));
    let store = |src, col| Stmt::Tcgen05St {
        dst: 0,
        col: u(col),
        count: 1,
        src,
        shape,
        pack: true,
    };
    body.extend([
        st(1, TmemShape::L32B32, COLS),
        Stmt::Tcgen05WaitSt,
        // the threads that write a lane are not all the thread that cleared it
        Stmt::barrier(Scope::Block),
        store(3, 0),
        Stmt::Tcgen05WaitSt,
        Stmt::Tcgen05Ld {
            src: 0,
            col: u(0),
            count: 1,
            dst: 4,
            shape,
            pack: true,
            red: None,
            compress: None,
        },
        Stmt::Tcgen05WaitLd,
        store(4, 16),
        Stmt::Tcgen05WaitSt,
        Stmt::barrier(Scope::Block),
        Stmt::Tcgen05Ld {
            src: 0,
            col: u(0),
            count: COLS,
            dst: 1,
            shape: TmemShape::L32B32,
            pack: false,
            red: None,
            compress: None,
        },
        copy_out(1, COLS),
    ]);
    body.extend(release());
    let mut k = launched(body, 1);
    for name in ["halves", "back"] {
        let alloc = AllocDecl::new(name, MemorySpace::Private, U16, Extent::Static(halves));
        k.allocs.push(alloc);
    }
    k
}

#[test]
fn packed_registers_are_the_low_halves_of_adjacent_columns() {
    // (shape, registers of a thread, the `(lane, column, value)` cells to see)
    let split = TmemShape::L16B32X2 {
        upper: false,
        split_lanes: 16,
        split_cols: 0,
    };
    let cases: [(TmemShape, u32, &[(u32, u32, u32)]); 3] = [
        (TmemShape::L32B32, 1, &[(5, 0, 500), (5, 1, 501)]),
        // Figure 188 doubled: thread 13 is lane 3, columns 2 and 3, and lane 11 for register 1
        (
            B128,
            2,
            &[(3, 2, 1300), (3, 3, 1301), (11, 2, 1302), (11, 3, 1303)],
        ),
        (split, 1, &[(3, 1, 301), (19, 1, 1901)]),
    ];
    for (shape, registers, cells) in cases {
        let out = run(&packed_kernel(shape, registers)).expect("runs");
        for &(lane, col, value) in cells {
            let row = (lane * COLS) as usize;
            assert_eq!(out[row + col as usize], value, "{shape:?} lane {lane}");
            assert_eq!(out[row + 16 + col as usize], value, "{shape:?} reloaded");
        }
    }
}

#[test]
fn the_checker_wants_a_16_bit_register_side_of_twice_the_length_for_pack() {
    let good = packed_kernel(TmemShape::L32B32, 1);
    check_kernel(&good).expect("the control");
    let mut short = good.clone();
    short.allocs[3].extent = Extent::Static(1);
    let mut wide = good.clone();
    wide.allocs[3].elem = U32;
    for k in [short, wide] {
        assert!(check_kernel(&k).is_err());
    }
    let unlaunched = KernelFn::new("w", U32, vec![], vec![], Block(vec![Stmt::Tcgen05WaitLd]));
    assert!(check_kernel(&unlaunched).is_err());
}
