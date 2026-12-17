// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`tcgen05.wait::ld` / `wait::st` and `.pack::16b` / `.unpack::16b`: the edges the first tests leave** (#806).
//! Two warps of one quadrant (warps 0 and 4 of a 160-thread block) reach the same tensor-memory cells, so what a wait tells the
//! race detector is visible: a completed load is a READ at its wait, a completed store a WRITE at its wait, a wait with nothing
//! pending logs nothing, and a read beside a read is no race. The packed half-words are checked on a split shape with a column
//! offset, on a signed element (whose sign must not leak into the high half) and on every element type the register side may or
//! may not have, the refusal asserted by name on a kernel that is otherwise well formed.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, Stmt, TmemShape, Unroll,
    check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, Bf16, F16, F32, I8, I16, U8, U16, U32};

const COLS: u32 = 32;

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(v.into(), U32)
}

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn bin(op: BinaryOp, a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Binary(op, Box::new(a), Box::new(b))
}

fn at(alloc: u32, index: ScalarExpr) -> Place {
    Place::Alloc { alloc, index }
}

fn when(cond: ScalarExpr, body: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond,
        then: Block(body),
        els: Block(vec![]),
    }
}

fn thread0(st: Stmt) -> Stmt {
    when(bin(BinaryOp::CmpEq, tid(), u(0)), vec![st])
}

/// Warp 0 (threads 0-31).
fn warp0(body: Vec<Stmt>) -> Stmt {
    when(bin(BinaryOp::CmpLt, tid(), u(32)), body)
}

/// Warp 4 (threads 128-159): the same quadrant of tensor memory as warp 0.
fn warp4(body: Vec<Stmt>) -> Stmt {
    when(bin(BinaryOp::CmpLt, u(127), tid()), body)
}

fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}

fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Mul(Box::new(a), Box::new(b))
}

fn barrier() -> Stmt {
    Stmt::barrier(Scope::Block)
}

fn st(src: u32, shape: TmemShape, count: u32, pack: bool) -> Stmt {
    Stmt::Tcgen05St {
        dst: 0,
        col: u(0),
        count,
        src,
        shape,
        pack,
    }
}

fn ld(dst: u32, shape: TmemShape, count: u32, pack: bool) -> Stmt {
    Stmt::Tcgen05Ld {
        src: 0,
        col: u(0),
        count,
        dst,
        shape,
        pack,
        red: None,
        compress: None,
    }
}

fn ld1() -> Stmt {
    ld(1, TmemShape::L32B32, 1, false)
}

fn st1() -> Stmt {
    st(1, TmemShape::L32B32, 1, false)
}

/// A launch of `threads` threads over a tensor allocation (0) and `extra` private ones (1..), run to the end after
/// allocating and releasing the columns.
fn kernel(threads: u32, mut middle: Vec<Stmt>, extra: Vec<AllocDecl>) -> KernelFn {
    let mut body = vec![thread0(Stmt::Tcgen05Alloc { d: 0, ncols: COLS }), barrier()];
    body.append(&mut middle);
    body.extend([
        barrier(),
        thread0(Stmt::Tcgen05Dealloc { d: 0, ncols: COLS }),
    ]);
    let launch = LaunchShape::new([threads, 1, 1], [1, 1, 1]).with_subgroup(32, 32);
    let mut k = KernelFn::new(
        "edges",
        U32,
        vec![Param::buffer("out", U32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(U32), LocalDecl::scalar(U32)],
        Block(body),
    )
    .with_launch(launch);
    k.allocs = vec![AllocDecl::new(
        "tmem",
        MemorySpace::Tensor,
        U32,
        Extent::Static(128 * COLS),
    )];
    k.allocs.extend(extra);
    k
}

fn private(name: &'static str, elem: ElementKind, n: u32) -> AllocDecl {
    AllocDecl::new(name, MemorySpace::Private, elem, Extent::Static(n))
}

fn run(k: &KernelFn, out_len: usize) -> Result<Vec<u32>, KernelTrap> {
    check_kernel(k).expect("checks");
    let mut args = [KernelArg::Buffer(TypedBuffer::new(
        U32,
        vec![out_len as i64],
        vec![1],
        vec![0; out_len * 4],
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

/// Every thread zeroes its register; warp 0 then fills its quadrant's cells (stored, waited and ordered by a barrier), so
/// that the cells `middle` touches hold a value.
fn two_quadrant_kernel(middle: Vec<Stmt>) -> KernelFn {
    let mut body = vec![
        Stmt::Store {
            place: at(1, u(0)),
            value: u(0),
        },
        warp0(vec![st1(), Stmt::Tcgen05WaitSt]),
        barrier(),
    ];
    body.extend(middle);
    kernel(160, body, vec![private("frag", U32, 1)])
}

fn races(middle: Vec<Stmt>) -> bool {
    matches!(
        run(&two_quadrant_kernel(middle), 1),
        Err(KernelTrap::DataRace)
    )
}

#[test]
fn two_warps_loading_the_same_cells_and_waiting_do_not_race() {
    // a load completes as a read, and a read beside a read is no race
    run(
        &two_quadrant_kernel(vec![
            warp0(vec![ld1(), Stmt::Tcgen05WaitLd]),
            warp4(vec![ld1(), Stmt::Tcgen05WaitLd]),
        ]),
        1,
    )
    .expect("two reads of one cell");
}

#[test]
fn a_waited_store_is_a_write_another_warp_must_be_ordered_after() {
    // the control: a barrier between the stored-and-waited cells and the other warp's read
    run(
        &two_quadrant_kernel(vec![
            warp0(vec![st1(), Stmt::Tcgen05WaitSt]),
            barrier(),
            warp4(vec![ld1(), Stmt::Tcgen05WaitLd]),
        ]),
        1,
    )
    .expect("ordered");
    assert!(races(vec![
        warp0(vec![st1(), Stmt::Tcgen05WaitSt]),
        warp4(vec![ld1(), Stmt::Tcgen05WaitLd]),
    ]));
    // and two stores of one cell, neither ordered after the other
    assert!(races(vec![
        warp0(vec![st1(), Stmt::Tcgen05WaitSt]),
        warp4(vec![st1(), Stmt::Tcgen05WaitSt]),
    ]));
}

#[test]
fn a_wait_with_nothing_pending_logs_nothing() {
    // warp 0 loads, waits, and after a barrier waits again while warp 4 stores the same cells: the second wait has no load to
    // complete, so it is not a read unordered with warp 4's write
    run(
        &two_quadrant_kernel(vec![
            warp0(vec![ld1(), Stmt::Tcgen05WaitLd]),
            barrier(),
            warp0(vec![Stmt::Tcgen05WaitLd]),
            warp4(vec![st1(), Stmt::Tcgen05WaitSt]),
        ]),
        1,
    )
    .expect("a repeated wait::ld");
    // the same for a repeated wait::st beside another warp's read
    run(
        &two_quadrant_kernel(vec![
            warp0(vec![st1(), Stmt::Tcgen05WaitSt]),
            barrier(),
            warp0(vec![Stmt::Tcgen05WaitSt]),
            warp4(vec![ld1(), Stmt::Tcgen05WaitLd]),
        ]),
        1,
    )
    .expect("a repeated wait::st");
}

/// Every thread copies its lane (all `COLS` 32-bit cells of `raw`) to `out[t * COLS ..]`.
fn copy_lane_out() -> Stmt {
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
                    coords: vec![add(mul(tid(), u(COLS.into())), ScalarExpr::Local(1))],
                },
                value: ScalarExpr::Local(0),
            },
        ]),
    }
}

/// The statements of [`packed_kernel`] after the register side is filled: clear the lane, the packed store, the packed load,
/// the packed store again 16 columns on, and the raw read of the lane.
fn packed_round_trip(shape: TmemShape) -> Vec<Stmt> {
    let store_at = |src, col| Stmt::Tcgen05St {
        dst: 0,
        col: u(col),
        count: 1,
        src,
        shape,
        pack: true,
    };
    vec![
        st(1, TmemShape::L32B32, COLS, false),
        Stmt::Tcgen05WaitSt,
        barrier(),
        store_at(2, 0),
        Stmt::Tcgen05WaitSt,
        ld(3, shape, 1, true),
        Stmt::Tcgen05WaitLd,
        store_at(3, 16),
        Stmt::Tcgen05WaitSt,
        barrier(),
        ld(1, TmemShape::L32B32, COLS, false),
        Stmt::Tcgen05WaitLd,
        copy_lane_out(),
    ]
}

/// Every thread fills `2 * registers` 16-bit values (`value(e)` as the register-side type `ty`), zeroes its raw side and runs
/// [`packed_round_trip`] with `shape`.
fn packed_kernel(
    ty: ElementKind,
    shape: TmemShape,
    registers: u32,
    value: impl Fn(u32) -> ScalarExpr,
) -> KernelFn {
    let halves = 2 * registers;
    let spec = CastSpec {
        to: ty,
        round: RoundMode::NearestEven,
        sat: Saturation::Wrap,
    };
    let fill = (0..halves).map(|e| Stmt::Store {
        place: at(2, u(e.into())),
        value: ScalarExpr::Cast(Box::new(value(e)), spec),
    });
    let zero = (0..COLS).map(|c| Stmt::Store {
        place: at(1, u(c.into())),
        value: u(0),
    });
    let mut middle: Vec<Stmt> = zero.chain(fill).collect();
    middle.extend(packed_round_trip(shape));
    let extra = vec![
        private("raw", U32, COLS),
        private("halves", ty, halves),
        private("back", ty, halves),
    ];
    kernel(64, middle, extra)
}

/// Thread `t`'s halves are `100 t + e`.
fn count_up(e: u32) -> ScalarExpr {
    add(mul(tid(), u(100)), u(e.into()))
}

#[test]
fn a_packed_split_shape_keeps_its_column_offset_unwidened() {
    // lanes 0-15 are threads 0-15 at columns 0 and 1; lanes 16-31 are threads 16-31 at the split's column offset (2, which
    // is NOT doubled: the offset is part of the address, only what lies past it is two cells wide) and the one after
    let split = TmemShape::L16B32X2 {
        upper: false,
        split_lanes: 16,
        split_cols: 2,
    };
    let out = run(&packed_kernel(U16, split, 1, count_up), 64 * COLS as usize).expect("runs");
    let cell = |lane: u32, col: u32| out[(lane * COLS + col) as usize];
    for (lane, col, value) in [
        (3, 0, 300),
        (3, 1, 301),
        (16, 2, 1600),
        (16, 3, 1601),
        (17, 2, 1700),
        (17, 3, 1701),
        (31, 2, 3100),
    ] {
        assert_eq!(cell(lane, col), value, "lane {lane} column {col}");
        // the reloaded copy, 16 columns further on, is the same
        assert_eq!(cell(lane, col + 16), value, "reloaded");
    }
    // nothing lands on the column the doubled offset would have used
    assert_eq!(cell(16, 4), 0);
    assert_eq!(cell(3, 2), 0);
}

#[test]
fn a_negative_half_keeps_its_sign_out_of_the_high_half_of_the_cell() {
    // an I16 -16 + e is 0xFFF0 + e in the low half; the cell is 32 bits and the oracle writes zero above the low half
    let value = |e: u32| ScalarExpr::ConstInt(i128::from(0xFFF0 + e), U32);
    let out = run(
        &packed_kernel(I16, TmemShape::L32B32, 1, value),
        64 * COLS as usize,
    )
    .expect("runs");
    for lane in [0u32, 5, 31] {
        for e in 0..2 {
            let want = 0xFFF0 + e;
            assert_eq!(out[(lane * COLS + e) as usize], want, "lane {lane} {e}");
            assert_eq!(out[(lane * COLS + 16 + e) as usize], want, "reloaded");
        }
    }
}

/// A well-formed kernel whose only pack statement has register side `ty`.
fn pack_side(ty: ElementKind, extent: u32, pack: bool) -> KernelFn {
    kernel(
        32,
        vec![st(1, TmemShape::L32B32, 1, pack)],
        vec![private("side", ty, extent)],
    )
}

#[test]
fn only_a_sixteen_bit_integer_or_float_register_side_packs() {
    for ty in [F16, Bf16, I16, U16] {
        check_kernel(&pack_side(ty, 2, true)).unwrap_or_else(|e| panic!("{ty:?}: {e:?}"));
    }
    for ty in [U32, F32, U8, I8] {
        let k = pack_side(ty, 2, true);
        let Err(KernelError::Tcgen05Unsupported { what }) = check_kernel(&k) else {
            panic!("{ty:?} was admitted as a packed side");
        };
        assert!(what.contains("16-bit element type"), "{ty:?}: {what}");
    }
    // one element is half what a register needs
    let Err(KernelError::Tcgen05Unsupported { what }) = check_kernel(&pack_side(U16, 1, true))
    else {
        panic!("a one-element packed side was admitted");
    };
    assert!(what.contains("twice the registers long"), "{what}");
    // without pack the side is the tensor element type, whatever its width
    check_kernel(&pack_side(U32, 1, false)).expect("the unpacked control");
}

fn raises(middle: Vec<Stmt>, want: &str) {
    let r = run(&two_quadrant_kernel(middle), 1);
    let got = match &r {
        Err(KernelTrap::WriteToInFlightAsyncRead { .. }) => "inflight",
        Err(KernelTrap::TensorStoreUnwaited { .. }) => "unwaited",
        Err(KernelTrap::DataRace) => "race",
        Ok(_) => "ok",
        Err(_) => "other",
    };
    assert_eq!(got, want, "{r:?}");
}

#[test]
fn a_wait_completes_only_the_loads_of_its_own_thread() {
    // warp 4 loads the cells and has not waited; warp 0 then loads the same cells and waits for its own, so its store of them
    // still finds warp 4's load in flight (the count of loads of a cell is one per load, not one per wait)
    raises(
        vec![
            warp4(vec![ld1()]),
            barrier(),
            warp0(vec![ld1(), Stmt::Tcgen05WaitLd, st1(), Stmt::Tcgen05WaitSt]),
            // had the store not trapped, every load is completed here, so the end of the launch adds no trap of its own
            warp4(vec![Stmt::Tcgen05WaitLd]),
        ],
        "inflight",
    );
}

/// `out[2 t + e] = halves[e]` widened to `u32`, through the 16-bit local `local`.
fn widen_half_out(e: u32, local: u32) -> [Stmt; 2] {
    let spec = CastSpec {
        to: U32,
        round: RoundMode::NearestEven,
        sat: Saturation::Wrap,
    };
    [
        Stmt::Load {
            local,
            place: at(2, u(e.into())),
        },
        Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![add(mul(tid(), u(2)), u(e.into()))],
            },
            value: ScalarExpr::Cast(Box::new(ScalarExpr::Local(local)), spec),
        },
    ]
}

/// One warp stores `0xABCD_1234` and `0xABCD_5678` in each lane's first two cells and loads them back packed into two halves.
fn narrowing_kernel() -> KernelFn {
    let word = |i: u32, v: i64| Stmt::Store {
        place: at(1, u(i.into())),
        value: u(v),
    };
    let mut middle = vec![
        word(0, 0xABCD_1234),
        word(1, 0xABCD_5678),
        st(1, TmemShape::L32B32, 2, false),
        Stmt::Tcgen05WaitSt,
        ld(2, TmemShape::L32B32, 1, true),
        Stmt::Tcgen05WaitLd,
    ];
    middle.extend(widen_half_out(0, 2));
    middle.extend(widen_half_out(1, 3));
    let extra = vec![private("frag", U32, 2), private("halves", U16, 2)];
    let mut k = kernel(32, middle, extra);
    k.locals.push(LocalDecl::scalar(U16));
    k.locals.push(LocalDecl::scalar(U16));
    k
}

#[test]
fn a_packed_load_keeps_the_low_half_of_each_cell_and_drops_the_high_half() {
    let out = run(&narrowing_kernel(), 64).expect("runs");
    for t in [0usize, 7, 31] {
        assert_eq!(out[2 * t], 0x1234, "thread {t} first half");
        assert_eq!(out[2 * t + 1], 0x5678, "thread {t} second half");
    }
}
