// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The serial C of a kernel with packed locals agrees with the launch interpreter** (ROADMAP U15, slice 2): a vector
//! `Load` and `Store` of 4, 8 and 16 lanes, lane-wise arithmetic, a lane swap that must read the old lanes, buffer and
//! `Shared` and `Private` allocation places, and the unaligned and out-of-range traps.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    AtomicOp, BarrierKind, Block, BufferRole, CallArg, KernelFn, LocalDecl, MemoryOrder, Module,
    Param, Place, PtrBase, PtrExpr, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::{run_launch, run_launch_module};
use unpopped::oracle::run_module;
use unpopped_cpu_c::lower_module;
use unpopped_vocab::ElementKind;

#[path = "support/cc.rs"]
mod cc;
#[path = "support/devices_run.rs"]
mod devices_run;
#[expect(
    dead_code,
    reason = "the shared driver; this file uses the part that runs a launched kernel"
)]
#[path = "support/kernel_run.rs"]
mod kernel_run;
#[expect(dead_code, reason = "this file checks the traps itself")]
#[path = "support/launch_run.rs"]
mod launch_run;
use launch_run::written;

const F32: ElementKind = ElementKind::F32;
const U32: ElementKind = ElementKind::U32;
const U8: ElementKind = ElementKind::U8;

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn local(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
}

fn lane(i: u32, j: u8) -> ScalarExpr {
    ScalarExpr::Extract(Box::new(local(i)), j)
}

fn at(buffer: u32, i: i64) -> Place {
    Place::Logical {
        buffer,
        coords: vec![u(i)],
    }
}

fn tile(i: i64) -> Place {
    Place::Alloc {
        alloc: 0,
        index: u(i),
    }
}

fn load(l: u32, place: Place) -> Stmt {
    Stmt::Load { local: l, place }
}

fn store(place: Place, value: ScalarExpr) -> Stmt {
    Stmt::Store { place, value }
}

/// `in` and `out` of `elem`, locals 0 and 1 packed `lanes` wide, a 32-element allocation in `space`.
fn kernel(elem: ElementKind, lanes: u8, space: MemorySpace, body: Vec<Stmt>) -> KernelFn {
    let mut k = KernelFn::new(
        "packed",
        F32,
        vec![
            Param::buffer("in", elem, BufferRole::Read, Some(1)),
            Param::buffer("out", elem, BufferRole::ReadWrite, Some(1)),
        ],
        vec![
            LocalDecl::packed(elem, lanes),
            LocalDecl::packed(elem, lanes),
        ],
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    k.allocs = vec![AllocDecl::new("tile", space, elem, Extent::Static(32))];
    k
}

fn f32_args(n: usize) -> Vec<KernelArg> {
    let vals: Vec<f32> = (1..=n).map(|i| i as f32).collect();
    vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[n as i64], &vals)),
        KernelArg::Buffer(TypedBuffer::from_f32(&[32], &[0.0; 32])),
    ]
}

fn u8_args() -> Vec<KernelArg> {
    let buf = |bytes: Vec<u8>| {
        KernelArg::Buffer(TypedBuffer {
            bytes,
            dtype: U8,
            shape: vec![32],
            strides: vec![1],
            base_offset: 0,
        })
    };
    vec![
        buf((0..32).map(|i| 250u8.wrapping_add(i)).collect()),
        buf(vec![0; 32]),
    ]
}

/// The C and the interpreter finish with the same bytes.
fn agree(tag: &str, k: &KernelFn, args: Vec<KernelArg>) {
    assert_eq!(check_kernel(k), Ok(()), "{tag}: well formed");
    let mut interp = args.clone();
    run_launch(k, &mut interp).unwrap_or_else(|e| panic!("{tag}: the interpreter trapped {e:?}"));
    let Some(c) = kernel_run::run_c(tag, k, &args) else {
        return;
    };
    assert_eq!(c.status, 0, "{tag}");
    let (want, dtypes) = written(k, &interp);
    kernel_run::same_bytes(tag, &c.outs, &want, &dtypes, 0);
}

/// The module's C and the interpreter finish with the same bytes.
fn module_agrees(tag: &str, m: &Module, args: Vec<KernelArg>) {
    let g = lower_module(m, 0).unwrap_or_else(|e| panic!("{tag}: lowering refused: {e}"));
    let entry = &m.fns[0];
    let mut interp = args.clone();
    if entry.launch.is_some() {
        run_launch_module(m, 0, &mut interp)
    } else {
        run_module(m, 0, &mut interp)
    }
    .unwrap_or_else(|e| panic!("{tag}: the interpreter trapped {e:?}"));
    let Some(c) = kernel_run::run_generated(tag, entry, &g, &args, |s| s) else {
        return;
    };
    assert_eq!(c.status, 0, "{tag}");
    let (want, dtypes) = written(entry, &interp);
    kernel_run::same_bytes(tag, &c.outs, &want, &dtypes, 0);
}

fn arithmetic_body(lanes: u8) -> Vec<Stmt> {
    let n = i64::from(lanes);
    let add = |a, b| ScalarExpr::Add(Box::new(a), Box::new(b));
    let swapped = (0..lanes).rev().map(|j| lane(0, j)).collect();
    vec![
        load(0, at(0, 0)),
        load(1, at(0, n)),
        // the lanes of local 0 reversed: every lane must read the old value
        Stmt::Assign {
            local: 0,
            value: ScalarExpr::Pack(swapped),
        },
        store(at(1, 0), add(local(0), local(1))),
        store(at(1, n), local(0)),
        // one lane of a lane-wise sum of two packed locals
        store(
            at(1, 2 * n - 1),
            ScalarExpr::Extract(Box::new(add(local(0), local(1))), 1),
        ),
    ]
}

#[test]
fn vector_access_and_lane_wise_arithmetic_agree_at_4_8_and_16_lanes() {
    for (tag, elem, lanes, args) in [
        ("packed_f32x4", F32, 4u8, f32_args(32)),
        ("packed_u8x8", U8, 8, u8_args()),
        ("packed_u8x16", U8, 16, u8_args()),
    ] {
        let k = kernel(elem, lanes, MemorySpace::Shared, arithmetic_body(lanes));
        agree(tag, &k, args);
    }
}

#[test]
fn a_round_trip_through_shared_and_private_allocations_agrees() {
    for (tag, space) in [
        ("packed_shared", MemorySpace::Shared),
        ("packed_private", MemorySpace::Private),
    ] {
        let k = kernel(
            F32,
            4,
            space,
            vec![
                load(0, at(0, 4)),
                store(tile(8), local(0)),
                load(1, tile(8)),
                store(at(1, 4), local(1)),
                Stmt::Store {
                    place: at(1, 0),
                    value: lane(1, 3),
                },
            ],
        );
        agree(tag, &k, f32_args(32));
    }
}

#[test]
fn several_threads_each_hold_their_own_lanes() {
    let tid = ScalarExpr::Exec(ExecId::ThreadIdx(0));
    let first = ScalarExpr::Mul(Box::new(tid.clone()), Box::new(u(4)));
    let place = |buffer| Place::Logical {
        buffer,
        coords: vec![first.clone()],
    };
    let k = kernel(
        F32,
        4,
        MemorySpace::Shared,
        vec![load(0, place(0)), store(place(1), local(0))],
    )
    .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]));
    agree("packed_threads", &k, f32_args(32));
}

#[test]
fn the_unaligned_and_out_of_range_traps_have_their_status() {
    // (tag, place of the load, buffer length, the interpreter's trap, the C status)
    let cases = [
        (
            "packed_unaligned",
            at(0, 2),
            8,
            KernelTrap::UnalignedVectorAccess { lanes: 4 },
            4,
        ),
        (
            "packed_unaligned_alloc",
            tile(2),
            8,
            KernelTrap::UnalignedVectorAccess { lanes: 4 },
            4,
        ),
        (
            "packed_past_end",
            at(0, 4),
            6,
            KernelTrap::OutOfBounds { buffer: 0 },
            1,
        ),
        (
            "packed_past_alloc",
            tile(28 + 4),
            8,
            KernelTrap::AllocOutOfBounds { alloc: 0 },
            1,
        ),
    ];
    for (tag, place, n, trap, status) in cases {
        let k = kernel(F32, 4, MemorySpace::Shared, vec![load(0, place)]);
        let args = f32_args(n);
        assert_eq!(run_launch(&k, &mut args.clone()), Err(trap), "{tag}");
        let Some(c) = kernel_run::run_c(tag, &k, &args) else {
            return;
        };
        assert_eq!(c.status, status, "{tag}");
    }
}

/// 32 narrow floats as bit patterns: signed zeros, subnormals, infinities, a NaN (one sign only: which of two NaNs a C addition keeps is the compiler's choice), values whose sum or product
/// overflows, and values that need rounding.
fn narrow_args(elem: ElementKind) -> Vec<KernelArg> {
    let specials: [u16; 16] = if elem == ElementKind::F16 {
        [
            0x3C00, 0xBC00, 0x0000, 0x8000, 0x0001, 0x03FF, 0x7C00, 0xFC00, 0xC000, 0xFE00, 0x7BFF,
            0x7BFF, 0x3C01, 0x1000, 0x4248, 0xC500,
        ]
    } else {
        [
            0x3F80, 0xBF80, 0x0000, 0x8000, 0x0001, 0x007F, 0x7F80, 0xFF80, 0xC000, 0xFFC0, 0x7F7F,
            0x7F7F, 0x3F81, 0x3B80, 0x4049, 0xC0A0,
        ]
    };
    let buf = |vals: Vec<u16>| {
        KernelArg::Buffer(TypedBuffer {
            bytes: vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
            dtype: elem,
            shape: vec![vals.len() as i64],
            strides: vec![1],
            base_offset: 0,
        })
    };
    // the second half is the first rotated, so a lane pairs with a different value
    let input = (0..32).map(|i| specials[(i + i / 16 * 5) % 16]).collect();
    vec![buf(input), buf(vec![0; 64])]
}

/// Two packed loads `first` elements apart, one lane-wise operator, a vector store, one lane of a lane-wise difference
/// and one lane moved unchanged.
fn narrow_body(lanes: u8, first: i64, op: usize) -> Vec<Stmt> {
    let n = i64::from(lanes);
    let bx = Box::new;
    let value = match op {
        0 => ScalarExpr::Add(bx(local(0)), bx(local(1))),
        1 => ScalarExpr::Mul(bx(local(0)), bx(local(1))),
        2 => ScalarExpr::Fma(bx(local(0)), bx(local(1)), bx(local(0))),
        _ => ScalarExpr::Binary(BinaryOp::Min, bx(local(0)), bx(local(1))),
    };
    let difference = ScalarExpr::Sub(bx(local(0)), bx(local(1)));
    vec![
        load(0, at(0, first)),
        load(1, at(0, (first + 16 + n) % 32)),
        store(at(1, 0), value.clone()),
        store(at(1, n), ScalarExpr::Extract(bx(difference), 1)),
        store(at(1, n + 1), lane(0, 1)),
        Stmt::Assign { local: 1, value },
        store(at(1, 2 * n), local(1)),
    ]
}

#[test]
fn narrow_float_lanes_agree_at_4_and_8_lanes() {
    for (tag, elem) in [("f16", ElementKind::F16), ("bf16", ElementKind::Bf16)] {
        for lanes in [4u8, 8] {
            for op in 0..4 {
                for first in [0, 8] {
                    let body = narrow_body(lanes, first, op);
                    let mut k = kernel(elem, lanes, MemorySpace::Shared, body);
                    k.params[1] = Param::buffer("out", elem, BufferRole::ReadWrite, Some(1));
                    let tag = format!("packed_{tag}x{lanes}_{op}_{first}");
                    agree(&tag, &k, narrow_args(elem));
                }
            }
        }
    }
}

/// A packed local keeps its lanes across a `Device` barrier, per block.
#[test]
fn lanes_survive_a_device_barrier_in_every_block() {
    let block = ScalarExpr::Exec(ExecId::BlockIdx(0));
    let first = ScalarExpr::Mul(Box::new(block), Box::new(u(4)));
    let place = |buffer| Place::Logical {
        buffer,
        coords: vec![first.clone()],
    };
    let barrier = Stmt::Barrier {
        kind: BarrierKind::Full,
        scope: Scope::Device,
    };
    let double = ScalarExpr::Add(Box::new(local(0)), Box::new(local(0)));
    let body = vec![load(0, place(0)), barrier, store(place(1), double)];
    let k = kernel(F32, 4, MemorySpace::Shared, body)
        .with_launch(LaunchShape::new([1, 1, 1], [3, 1, 1]));
    agree("packed_device_barrier", &k, f32_args(32));
}

/// A launch of two devices holds each device's lanes apart across a `Device` barrier.
#[test]
fn each_device_holds_its_own_lanes() {
    let barrier = Stmt::Barrier {
        kind: BarrierKind::Full,
        scope: Scope::Device,
    };
    let double = ScalarExpr::Add(Box::new(local(0)), Box::new(local(0)));
    let body = vec![load(0, at(0, 0)), barrier, store(at(1, 0), double)];
    let k = kernel(F32, 4, MemorySpace::Shared, body)
        .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]).with_devices(2));
    let mut second = f32_args(32);
    if let KernelArg::Buffer(b) = &mut second[0] {
        b.bytes.rotate_left(16);
    }
    devices_run::agree_devices("packed_two_devices", &k, vec![f32_args(32), second]);
}

/// A callee with a packed local, serial and under a launch.
#[test]
fn a_packed_local_in_a_module_function_agrees() {
    for launched in [false, true] {
        let io = || {
            vec![
                Param::buffer("in", F32, BufferRole::Read, Some(1)),
                Param::buffer("out", F32, BufferRole::ReadWrite, Some(1)),
            ]
        };
        let callee = KernelFn::new(
            "twice",
            F32,
            io(),
            vec![LocalDecl::packed(F32, 4)],
            Block(vec![
                load(0, at(0, 4)),
                store(
                    at(1, 0),
                    ScalarExpr::Add(Box::new(local(0)), Box::new(local(0))),
                ),
            ]),
        );
        let call = Stmt::Call {
            callee: 1,
            args: vec![CallArg::Buffer(0), CallArg::Buffer(1)],
            result: None,
        };
        let own = vec![load(0, at(0, 0)), call, store(at(1, 4), local(0))];
        let mut entry = KernelFn::new(
            "entry",
            F32,
            io(),
            vec![LocalDecl::packed(F32, 4)],
            Block(own),
        );
        if launched {
            entry = entry.with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
        }
        let m = Module::new(vec![entry, callee]);
        module_agrees(&format!("packed_module_{launched}"), &m, f32_args(32));
    }
}

/// `(in, out)` as every kernel of the result test takes them.
fn in_out() -> Vec<Param> {
    vec![
        Param::buffer("in", F32, BufferRole::Read, Some(1)),
        Param::buffer("out", F32, BufferRole::ReadWrite, Some(1)),
    ]
}

/// A function returning the 4 lanes at `first`, doubled, through an early `Return`.
fn doubled_at(first: i64) -> KernelFn {
    let double = ScalarExpr::Add(Box::new(local(0)), Box::new(local(0)));
    let mut f = KernelFn::new(
        "doubled",
        F32,
        in_out(),
        vec![LocalDecl::packed(F32, 4)],
        Block(vec![
            load(0, at(0, first)),
            Stmt::Assign {
                local: 0,
                value: double,
            },
            Stmt::Return,
        ]),
    );
    f.result = Some(0);
    f
}

/// A packed value returned by a callee, serial and in every thread of a launch.
#[test]
fn a_packed_function_result_agrees() {
    for threads in [0u32, 2] {
        let call = |callee, l| Stmt::Call {
            callee,
            args: vec![CallArg::Buffer(0), CallArg::Buffer(1)],
            result: Some(l),
        };
        let first = if threads == 0 {
            u(0)
        } else {
            let tid = ScalarExpr::Exec(ExecId::ThreadIdx(0));
            ScalarExpr::Mul(Box::new(tid), Box::new(u(4)))
        };
        let out = |plus: i64| Place::Logical {
            buffer: 1,
            coords: vec![ScalarExpr::Add(Box::new(first.clone()), Box::new(u(plus)))],
        };
        let mut entry = KernelFn::new(
            "entry",
            F32,
            in_out(),
            vec![LocalDecl::packed(F32, 4); 2],
            Block(vec![
                call(1, 0),
                call(2, 1),
                store(out(0), local(0)),
                store(out(8), local(1)),
            ]),
        );
        if threads != 0 {
            entry = entry.with_launch(LaunchShape::new([threads, 1, 1], [1, 1, 1]));
        }
        let m = Module::new(vec![entry, doubled_at(4), doubled_at(8)]);
        module_agrees(&format!("packed_result_{threads}"), &m, f32_args(32));
    }
}

/// A lane of a `Pack` of narrow values, in a kernel with no packed local, is computed on as a float, not as bits.
#[test]
fn a_lane_of_a_pack_of_narrow_scalars_is_computed_as_a_float() {
    let elem = ElementKind::F16;
    let pick = |j| {
        let pack = ScalarExpr::Pack(vec![local(0), local(1)]);
        ScalarExpr::Extract(Box::new(pack), j)
    };
    let sum = ScalarExpr::Add(Box::new(pick(0)), Box::new(pick(1)));
    let mut k = kernel(elem, 4, MemorySpace::Shared, Vec::new());
    k.params[1] = Param::buffer("out", elem, BufferRole::ReadWrite, Some(1));
    k.locals = vec![LocalDecl::scalar(elem), LocalDecl::scalar(elem)];
    k.body = Block(vec![
        load(0, at(0, 0)),
        load(1, at(0, 14)),
        store(at(1, 0), sum),
    ]);
    agree("pack_lane_f16", &k, narrow_args(elem));
}

/// Tag, lane element, lane count and the scalar whose bits are the lanes.
fn bitcast_cases() -> Vec<(&'static str, ElementKind, u8, ScalarExpr)> {
    let int = |v: i128, t| ScalarExpr::ConstInt(v, t);
    vec![
        ("bc_u32_u8x4", U8, 4u8, int(0x8403_02FF, U32)),
        (
            "bc_u64_u8x8",
            U8,
            8,
            int(0xF807_0605_0403_02FF, ElementKind::U64),
        ),
        (
            "bc_u64_u32x2",
            U32,
            2,
            int(0x8000_0001_7FFF_FFFF, ElementKind::U64),
        ),
        (
            "bc_i64_u16x4",
            ElementKind::U16,
            4,
            int(-2, ElementKind::I64),
        ),
        (
            "bc_i32_i8x4",
            ElementKind::I8,
            4,
            int(-0x0102_0380, ElementKind::I32),
        ),
        (
            "bc_u64_f32x2",
            F32,
            2,
            int(0x4040_0000_BF80_0000, ElementKind::U64),
        ),
        ("bc_u32_f16x2", ElementKind::F16, 2, int(0xC500_3C01, U32)),
        (
            "bc_u64_bf16x4",
            ElementKind::Bf16,
            4,
            int(0x7F80_FFC0_BF80_3F81, ElementKind::U64),
        ),
        // strict `f32` lanes: the bits reinterpreted, not the word converted to a float
        (
            "bc_u64_f32sx2",
            ElementKind::F32Strict,
            2,
            int(0x4040_0000_BF80_0000, ElementKind::U64),
        ),
    ]
}

fn agree_bitcast(tag: &str, elem: ElementKind, lanes: u8, word: ScalarExpr) {
    let value = ScalarExpr::BitcastPacked(Box::new(word), elem, lanes);
    let mut body = vec![
        Stmt::Let {
            local: 0,
            init: value.clone(),
        },
        store(at(1, 0), local(0)),
    ];
    // one lane read straight from the bitcast
    body.push(store(
        at(1, i64::from(lanes)),
        ScalarExpr::Extract(Box::new(value), lanes - 1),
    ));
    let mut k = kernel(elem, lanes, MemorySpace::Shared, body);
    k.params[1] = Param::buffer("out", elem, BufferRole::ReadWrite, Some(1));
    let width = match elem {
        ElementKind::U16 | ElementKind::F16 | ElementKind::Bf16 => 2,
        ElementKind::U32 | ElementKind::F32 | ElementKind::F32Strict => 4,
        _ => 1,
    };
    let buf = || {
        KernelArg::Buffer(TypedBuffer {
            bytes: vec![0; 32 * width],
            dtype: elem,
            shape: vec![32],
            strides: vec![1],
            base_offset: 0,
        })
    };
    agree(tag, &k, vec![buf(), buf()]);
}

/// A `BitcastPacked` bound to a packed local and read a lane at a time: lane 0 is the least significant bits.
#[test]
fn a_bitcast_packed_value_agrees_lane_for_lane() {
    for (tag, elem, lanes, word) in bitcast_cases() {
        agree_bitcast(tag, elem, lanes, word);
    }
}

/// The three element shapes the lane-wise operator runs over: tag, element, lanes, and the two source words.
fn lane_wise_cases() -> [(&'static str, ElementKind, u8, (u64, u64)); 3] {
    [
        (
            "bcop_u32_i8x4",
            ElementKind::I8,
            4,
            (0x7F01_FF80, 0x0102_0381),
        ),
        (
            "bcop_u32_u16x2",
            ElementKind::U16,
            2,
            (0xFFFF_0001, 0x0002_0001),
        ),
        (
            "bcop_u64_f32x2",
            F32,
            2,
            (0x4040_0000_BF80_0000, 0x3F80_0000_4000_0000),
        ),
    ]
}

/// A kernel storing `value` whole and its last lane, over `elem` x `lanes`.
fn lane_wise_kernel(elem: ElementKind, lanes: u8, value: ScalarExpr) -> KernelFn {
    let body = vec![
        Stmt::Let {
            local: 0,
            init: value.clone(),
        },
        store(at(1, 0), local(0)),
        store(
            at(1, i64::from(lanes)),
            ScalarExpr::Extract(Box::new(value), lanes - 1),
        ),
    ];
    let mut k = kernel(elem, lanes, MemorySpace::Shared, body);
    k.params[1] = Param::buffer("out", elem, BufferRole::ReadWrite, Some(1));
    k
}

/// A zeroed 32-element buffer of `elem`.
fn zeroed_buffer(elem: ElementKind) -> KernelArg {
    let width = match elem {
        ElementKind::I8 => 1,
        ElementKind::U16 => 2,
        _ => 4,
    };
    KernelArg::Buffer(TypedBuffer {
        bytes: vec![0; 32 * width],
        dtype: elem,
        shape: vec![32],
        strides: vec![1],
        base_offset: 0,
    })
}

/// A lane-wise operator over two `BitcastPacked` values: bound to a packed local, stored whole, and one lane read from it.
#[test]
fn a_lane_wise_operator_over_bitcast_packed_values_agrees() {
    for (tag, elem, lanes, (a, b)) in lane_wise_cases() {
        let int = |v: u64| match elem {
            F32 => ScalarExpr::ConstInt(i128::from(v), ElementKind::U64),
            _ => ScalarExpr::ConstInt(i128::from(v), U32),
        };
        let cast = |v: u64| ScalarExpr::BitcastPacked(Box::new(int(v)), elem, lanes);
        for op in 0..2 {
            let (x, y) = (Box::new(cast(a)), Box::new(cast(b)));
            let value = if op == 0 {
                ScalarExpr::Add(x, y)
            } else {
                ScalarExpr::Mul(x, y)
            };
            let k = lane_wise_kernel(elem, lanes, value);
            agree(
                &format!("{tag}_op{op}"),
                &k,
                vec![zeroed_buffer(elem), zeroed_buffer(elem)],
            );
        }
    }
}

/// The two-lane `Add` on a pair, old value kept, in a buffer and in `Shared` memory.
#[test]
fn a_two_lane_atomic_add_agrees() {
    for (tag, elem) in [("f16", ElementKind::F16), ("bf16", ElementKind::Bf16)] {
        for (space, place) in [("buffer", at(1, 2)), ("shared", tile(4))] {
            let add = Stmt::AtomicRmw {
                op: AtomicOp::Add,
                place: place.clone(),
                value: local(0),
                old: Some(1),
                order: MemoryOrder::Relaxed,
                scope: Scope::Device,
            };
            for first in [0, 6, 10, 12, 14] {
                let body = vec![
                    load(0, at(0, first)),
                    store(tile(4), local(0)),
                    add.clone(),
                    store(at(1, 8), local(1)),
                    load(2, place.clone()),
                    store(at(1, 12), local(2)),
                ];
                let mut k = kernel(elem, 2, MemorySpace::Shared, body);
                k.locals.push(LocalDecl::packed(elem, 2));
                k.params[1] = Param::buffer("out", elem, BufferRole::ReadWrite, Some(1));
                let name = format!("pair_add_{tag}_{space}_{first}");
                agree(&name, &k, narrow_args(elem));
            }
        }
    }
}

/// A pair that is not aligned to two elements traps like the interpreter.
#[test]
fn a_misaligned_two_lane_atomic_traps() {
    let elem = ElementKind::F16;
    let add = Stmt::AtomicRmw {
        op: AtomicOp::Add,
        place: at(1, 1),
        value: local(0),
        old: None,
        order: MemoryOrder::Relaxed,
        scope: Scope::Device,
    };
    let body = vec![load(0, at(0, 0)), add];
    let mut k = kernel(elem, 2, MemorySpace::Shared, body);
    k.params[1] = Param::buffer("out", elem, BufferRole::ReadWrite, Some(1));
    let args = narrow_args(elem);
    assert_eq!(
        run_launch(&k, &mut args.clone()),
        Err(KernelTrap::UnalignedVectorAccess { lanes: 2 })
    );
    let Some(c) = kernel_run::run_c("pair_add_misaligned", &k, &args) else {
        return;
    };
    assert_eq!(c.status, 4);
}

/// 32 four-bit elements (16 bytes, every nibble value in both halves) and an `I32` buffer.
fn nibble_args(elem: ElementKind) -> Vec<KernelArg> {
    let buf = |bytes: Vec<u8>, dtype, n| {
        KernelArg::Buffer(TypedBuffer {
            bytes,
            dtype,
            shape: vec![n],
            strides: vec![1],
            base_offset: 0,
        })
    };
    let packed = (0..16u8).map(|i| (i * 0x11).wrapping_add(0x10)).collect();
    vec![
        buf(packed, elem, 32),
        buf(vec![0; 128], ElementKind::I32, 32),
    ]
}

/// A vector `Load` of four-bit or two-bit lanes, a round trip through a `Private` allocation, and each lane widened out.
#[test]
fn four_bit_packed_lanes_agree() {
    for elem in [
        ElementKind::I4,
        ElementKind::U4,
        ElementKind::I2,
        ElementKind::U2,
    ] {
        for (lanes, first) in [(2u8, 2i64), (4, 12), (8, 24), (16, 16)] {
            let n = i64::from(lanes);
            let mut body = vec![
                load(0, at(0, first)),
                store(tile(n), local(0)),
                load(1, tile(n)),
            ];
            body.extend((0..lanes).map(|j| {
                let wide = ScalarExpr::Cast(
                    Box::new(lane(1, j)),
                    CastSpec {
                        to: ElementKind::I32,
                        round: RoundMode::NearestEven,
                        sat: Saturation::Wrap,
                    },
                );
                store(at(1, i64::from(j)), wide)
            }));
            let mut k = kernel(elem, lanes, MemorySpace::Private, body);
            k.params[1] = Param::buffer("out", ElementKind::I32, BufferRole::ReadWrite, Some(1));
            agree(&format!("packed_{elem:?}x{lanes}"), &k, nibble_args(elem));
        }
    }
}

/// A `BitcastPacked` to four-bit lanes, each lane widened out: lane 0 is the least significant nibble.
#[test]
fn a_bitcast_packed_value_of_four_bit_lanes_agrees() {
    let wide = |e: ScalarExpr| {
        ScalarExpr::Cast(
            Box::new(e),
            CastSpec {
                to: ElementKind::I32,
                round: RoundMode::NearestEven,
                sat: Saturation::Wrap,
            },
        )
    };
    // an integer leaf is 32 or 64 bits wide: the 8- and 16-bit words are a wrapping `Cast` of one
    let narrowed = |v: i128, to| {
        ScalarExpr::Cast(
            Box::new(ScalarExpr::ConstInt(v, ElementKind::U32)),
            CastSpec {
                to,
                round: RoundMode::NearestEven,
                sat: Saturation::Wrap,
            },
        )
    };
    let words = [
        (2u8, narrowed(0xA7, ElementKind::U8)),
        (4, narrowed(0x80F1, ElementKind::U16)),
        (8, ScalarExpr::ConstInt(0x8F07_1CA9, ElementKind::U32)),
        (
            16,
            ScalarExpr::ConstInt(0xF807_0605_0403_02F8, ElementKind::U64),
        ),
    ];
    // a two-bit lane is half as wide, so each word takes twice the lanes
    let pair_words = [
        (4u8, narrowed(0xA7, ElementKind::U8)),
        (8, narrowed(0x80F1, ElementKind::U16)),
        (16, ScalarExpr::ConstInt(0x8F07_1CA9, ElementKind::U32)),
    ];
    for (elem, words) in [
        (ElementKind::I4, &words[..]),
        (ElementKind::U4, &words[..]),
        (ElementKind::I2, &pair_words[..]),
        (ElementKind::U2, &pair_words[..]),
    ] {
        for (lanes, word) in words {
            let value = ScalarExpr::BitcastPacked(Box::new(word.clone()), elem, *lanes);
            let mut body = vec![Stmt::Let {
                local: 0,
                init: value.clone(),
            }];
            for j in 0..*lanes {
                body.push(store(at(1, i64::from(j)), wide(lane(0, j))));
                body.push(store(
                    at(1, 16 + i64::from(j)),
                    wide(ScalarExpr::Extract(Box::new(value.clone()), j)),
                ));
            }
            let mut k = kernel(elem, *lanes, MemorySpace::Private, body);
            k.params[1] = Param::buffer("out", ElementKind::I32, BufferRole::ReadWrite, Some(1));
            agree(&format!("bc_{elem:?}x{lanes}"), &k, nibble_args(elem));
        }
    }
}

/// A callee's vector `Load` of its allocation-bound parameter reads the allocation, in C as in the interpreter.
#[test]
fn a_vector_access_of_a_bound_allocation_in_a_callee_agrees() {
    let callee = KernelFn::new(
        "from_bound",
        F32,
        vec![
            Param::buffer("t", F32, BufferRole::ReadWrite, Some(1)),
            Param::buffer("out", F32, BufferRole::ReadWrite, Some(1)),
        ],
        vec![LocalDecl::packed(F32, 4)],
        Block(vec![load(0, at(0, 4)), store(at(1, 0), local(0))]),
    );
    let fill = store(tile(4), local(0));
    let call = Stmt::Call {
        callee: 1,
        args: vec![CallArg::Alloc(0), CallArg::Buffer(1)],
        result: None,
    };
    let entry = kernel(
        F32,
        4,
        MemorySpace::Shared,
        vec![load(0, at(0, 0)), fill, call],
    );
    module_agrees(
        "packed_bound",
        &Module::new(vec![entry, callee]),
        f32_args(32),
    );
}

/// The vector forms at a byte offset or through a pointer are not spelled: declined by name, never miscompiled.
#[test]
fn a_vector_access_at_a_byte_offset_or_through_a_pointer_is_declined() {
    let raw = Place::Raw {
        buffer: 0,
        byte_offset: u(16),
        elem: F32,
    };
    let by_byte = kernel(F32, 4, MemorySpace::Shared, vec![load(0, raw)]);
    let mut by_pointer = kernel(
        F32,
        4,
        MemorySpace::Shared,
        vec![
            Stmt::SetPtr {
                local: 2,
                value: PtrExpr::Base {
                    base: PtrBase::Buffer(0),
                    index: u(4),
                },
            },
            load(
                0,
                Place::Ptr {
                    local: 2,
                    offset: u(0),
                },
            ),
        ],
    );
    by_pointer
        .locals
        .push(LocalDecl::pointer(F32, MemorySpace::Global));
    for (k, names) in [(by_byte, "Place::Raw"), (by_pointer, "vector access")] {
        assert_eq!(check_kernel(&k), Ok(()), "the checker admits it");
        let err = lower_module(&Module::new(vec![k]), 0)
            .map(|_| ())
            .expect_err("declined");
        assert!(format!("{err}").contains(names), "{names}: {err}");
    }
}
