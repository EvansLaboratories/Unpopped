// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Packed values inside a kernel** (ROADMAP U15, the kernel-interpreter slice). `Extract` of a `Pack`, of a lane-wise
//! operator over `Pack`s, and of a `BitcastPacked` evaluates in a kernel body as it does in a plan expression
//! (`oracle::expr_eval::packed_lane`). Each lane has a distinct value so a wrong lane shows.

use unpopped::exec::LaunchShape;
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const F32: ElementKind = ElementKind::F32;
const U8: ElementKind = ElementKind::U8;
const U32: ElementKind = ElementKind::U32;

fn c(v: f64) -> ScalarExpr {
    ScalarExpr::Const(v)
}

fn extract(x: ScalarExpr, i: u8) -> ScalarExpr {
    ScalarExpr::Extract(Box::new(x), i)
}

fn to_f32(x: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Cast(
        Box::new(x),
        CastSpec {
            to: F32,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    )
}

/// `out[0] = <value>` where `value` is an F32 expression over packed forms; the kernel's one thread runs it.
fn run_value(value: ScalarExpr) -> f32 {
    let k = KernelFn::new(
        "packed",
        F32,
        vec![Param::buffer("out", F32, BufferRole::Write, Some(1))],
        vec![LocalDecl::scalar(F32)],
        Block(vec![
            Stmt::Let {
                local: 0,
                init: value,
            },
            Stmt::Store {
                place: Place::Logical {
                    buffer: 0,
                    coords: vec![ScalarExpr::ConstInt(0, U32)],
                },
                value: ScalarExpr::Local(0),
            },
        ]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    check_kernel(&k).expect("well formed");
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[-1.0]))];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(b) = &args[0] else {
        unreachable!("a buffer")
    };
    f32::from_le_bytes(b.bytes[..4].try_into().unwrap())
}

#[test]
fn a_lane_of_a_pack_is_that_lane() {
    let p = || ScalarExpr::Pack(vec![c(1.5), c(2.5), c(3.5), c(4.5)]);
    assert_eq!(run_value(extract(p(), 0)), 1.5);
    assert_eq!(run_value(extract(p(), 2)), 3.5);
}

#[test]
fn a_lane_wise_operator_applies_to_the_same_lane() {
    let sum = ScalarExpr::Add(
        Box::new(ScalarExpr::Pack(vec![c(1.0), c(2.0)])),
        Box::new(ScalarExpr::Pack(vec![c(10.0), c(20.0)])),
    );
    assert_eq!(run_value(extract(sum.clone(), 0)), 11.0);
    assert_eq!(run_value(extract(sum, 1)), 22.0);
}

#[test]
fn a_lane_of_a_bitcast_is_sliced_from_its_bits_lane_zero_least_significant() {
    // 0x04030201 as four u8 lanes: lane 0 = 1, lane 2 = 3
    let word = || ScalarExpr::ConstInt(0x0403_0201, U32);
    let lane = |i| {
        to_f32(extract(
            ScalarExpr::BitcastPacked(Box::new(word()), U8, 4),
            i,
        ))
    };
    assert_eq!(run_value(lane(0)), 1.0);
    assert_eq!(run_value(lane(2)), 3.0);
    assert_eq!(run_value(lane(3)), 4.0);
}

/// ROADMAP U80: the scalar code a lowering spells for a lane (`types::bitcast_lane`) has the interpreter's bits for the
/// `Extract` it replaces, for each lane type, over a word whose every byte has its top bit set or clear in turn.
#[test]
fn the_sliced_scalar_code_of_a_bitcast_lane_agrees_with_the_extract() {
    let word = ScalarExpr::ConstInt(0x84C3_7281, U32);
    let wide = |x| {
        to_f32(ScalarExpr::Cast(
            Box::new(x),
            CastSpec {
                to: ElementKind::I32,
                round: RoundMode::NearestEven,
                sat: Saturation::Wrap,
            },
        ))
    };
    for (elem, n) in [
        (U8, 4u8),
        (ElementKind::I8, 4),
        (ElementKind::U16, 2),
        (ElementKind::I16, 2),
        (ElementKind::F16, 2),
        (ElementKind::Bf16, 2),
    ] {
        for j in 0..n {
            let lane = extract(
                ScalarExpr::BitcastPacked(Box::new(word.clone()), elem, n),
                j,
            );
            let sliced = unpopped::types::bitcast_lane(&word, U32, (elem, n), j)
                .expect("a spelled lane type");
            let float = matches!(elem, ElementKind::F16 | ElementKind::Bf16);
            let read = |x| run_value(if float { to_f32(x) } else { wide(x) });
            assert_eq!(
                read(lane).to_bits(),
                read(sliced).to_bits(),
                "{elem:?} lane {j}"
            );
        }
    }
}

/// Four-bit lanes of a `BitcastPacked` (ROADMAP U15): lane 0 is the least significant nibble, `I4` sign-extends on widening.
#[test]
fn a_lane_of_a_four_bit_bitcast_is_a_nibble_of_its_bits() {
    // 0x80F1 as four nibbles, lane 0 first: 1, F, 0, 8
    let word = || ScalarExpr::ConstInt(0x80F1, U32);
    let narrow = || {
        ScalarExpr::Cast(
            Box::new(word()),
            CastSpec {
                to: ElementKind::U16,
                round: RoundMode::NearestEven,
                sat: Saturation::Wrap,
            },
        )
    };
    let lane = |elem, i| {
        to_f32(ScalarExpr::Cast(
            Box::new(extract(
                ScalarExpr::BitcastPacked(Box::new(narrow()), elem, 4),
                i,
            )),
            CastSpec {
                to: ElementKind::I32,
                round: RoundMode::NearestEven,
                sat: Saturation::Wrap,
            },
        ))
    };
    let u4 = ElementKind::U4;
    let i4 = ElementKind::I4;
    assert_eq!(run_value(lane(u4, 0)), 1.0);
    assert_eq!(run_value(lane(u4, 1)), 15.0);
    assert_eq!(run_value(lane(i4, 1)), -1.0);
    assert_eq!(run_value(lane(i4, 3)), -8.0);
}

/// `let p: packed = <packed>; out[0] = <value over Local(0)>` (local 0 is the packed one, local 1 the F32 result).
fn run_packed_local(packed: ScalarExpr, lanes: u8, value: ScalarExpr) -> Result<f32, String> {
    let k = KernelFn::new(
        "packed_local",
        F32,
        vec![Param::buffer("out", F32, BufferRole::Write, Some(1))],
        vec![LocalDecl::packed(F32, lanes), LocalDecl::scalar(F32)],
        Block(vec![
            Stmt::Let {
                local: 0,
                init: packed,
            },
            Stmt::Let {
                local: 1,
                init: value,
            },
            Stmt::Store {
                place: Place::Logical {
                    buffer: 0,
                    coords: vec![ScalarExpr::ConstInt(0, U32)],
                },
                value: ScalarExpr::Local(1),
            },
        ]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    check_kernel(&k).map_err(|e| format!("check: {e:?}"))?;
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[-1.0]))];
    run_launch(&k, &mut args).map_err(|e| format!("run: {e:?}"))?;
    let KernelArg::Buffer(b) = &args[0] else {
        unreachable!("a buffer")
    };
    Ok(f32::from_le_bytes(b.bytes[..4].try_into().unwrap()))
}

/// A packed LOCAL (`Let` of a `Pack`, read back by `Extract(Local(_), i)`; ROADMAP U15, slice 1): the local holds the lanes as one word of
/// bits (lane 0 least significant, the layout of `BitcastPacked`), so each lane reads back as written, in any lane order and at any
/// element type.
#[test]
fn a_packed_local_reads_back_each_lane_as_written() {
    let p = || ScalarExpr::Pack(vec![c(1.5), c(2.5), c(3.5), c(4.5)]);
    let lane = |i| extract(ScalarExpr::Local(0), i);
    for (i, want) in [1.5, 2.5, 3.5, 4.5].into_iter().enumerate() {
        assert_eq!(
            run_packed_local(p(), 4, lane(i as u8)),
            Ok(want),
            "lane {i}"
        );
    }
}

/// Integer lanes narrower than the compute type: four `u8` lanes bitcast out of one word, held in a packed local.
#[test]
fn a_packed_local_of_u8_lanes_keeps_their_order_and_width() {
    let word = ScalarExpr::ConstInt(0x0403_0201, U32);
    let p = ScalarExpr::BitcastPacked(Box::new(word), U8, 4);
    let k = |i: u8| {
        let mut local = KernelFn::new(
            "packed_u8_local",
            F32,
            vec![Param::buffer("out", F32, BufferRole::Write, Some(1))],
            vec![LocalDecl::packed(U8, 4), LocalDecl::scalar(F32)],
            Block(vec![
                Stmt::Let {
                    local: 0,
                    init: p.clone(),
                },
                Stmt::Let {
                    local: 1,
                    init: to_f32(extract(ScalarExpr::Local(0), i)),
                },
                Stmt::Store {
                    place: Place::Logical {
                        buffer: 0,
                        coords: vec![ScalarExpr::ConstInt(0, U32)],
                    },
                    value: ScalarExpr::Local(1),
                },
            ]),
        )
        .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
        local.name = format!("lane{i}");
        local
    };
    for (i, want) in [1.0f32, 2.0, 3.0, 4.0].into_iter().enumerate() {
        let kernel = k(i as u8);
        check_kernel(&kernel).expect("well formed");
        let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[-1.0]))];
        run_launch(&kernel, &mut args).expect("runs");
        let KernelArg::Buffer(b) = &args[0] else {
            unreachable!("a buffer")
        };
        assert_eq!(
            f32::from_le_bytes(b.bytes[..4].try_into().unwrap()),
            want,
            "lane {i}"
        );
    }
}

/// `Assign` replaces every lane at once.
#[test]
fn assigning_a_packed_local_replaces_all_its_lanes() {
    let k = KernelFn::new(
        "packed_assign",
        F32,
        vec![Param::buffer("out", F32, BufferRole::Write, Some(1))],
        vec![LocalDecl::packed(F32, 2), LocalDecl::scalar(F32)],
        Block(vec![
            Stmt::Let {
                local: 0,
                init: ScalarExpr::Pack(vec![c(1.0), c(2.0)]),
            },
            Stmt::Assign {
                local: 0,
                value: ScalarExpr::Pack(vec![c(10.0), c(20.0)]),
            },
            Stmt::Let {
                local: 1,
                init: ScalarExpr::Add(
                    Box::new(extract(ScalarExpr::Local(0), 0)),
                    Box::new(extract(ScalarExpr::Local(0), 1)),
                ),
            },
            Stmt::Store {
                place: Place::Logical {
                    buffer: 0,
                    coords: vec![ScalarExpr::ConstInt(0, U32)],
                },
                value: ScalarExpr::Local(1),
            },
        ]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    check_kernel(&k).expect("well formed");
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[-1.0]))];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(b) = &args[0] else {
        unreachable!("a buffer")
    };
    assert_eq!(f32::from_le_bytes(b.bytes[..4].try_into().unwrap()), 30.0);
}

/// Two scalar locals of `elem`, packed by the expression itself: a lane of that `Pack`, and a sum of two lanes.
fn run_pack_of_locals(elem: ElementKind, values: [ScalarExpr; 2]) -> f32 {
    let pick = |j| {
        let pack = ScalarExpr::Pack(vec![ScalarExpr::Local(0), ScalarExpr::Local(1)]);
        extract(pack, j)
    };
    let sum = ScalarExpr::Add(Box::new(pick(0)), Box::new(pick(1)));
    let [a, b] = values;
    let k = KernelFn::new(
        "pack_of_locals",
        F32,
        vec![Param::buffer("out", F32, BufferRole::Write, Some(1))],
        vec![
            LocalDecl::scalar(elem),
            LocalDecl::scalar(elem),
            LocalDecl::scalar(F32),
        ],
        Block(vec![
            Stmt::Let { local: 0, init: a },
            Stmt::Let { local: 1, init: b },
            Stmt::Let {
                local: 2,
                init: to_f32(sum),
            },
            Stmt::Store {
                place: Place::Logical {
                    buffer: 0,
                    coords: vec![ScalarExpr::ConstInt(0, U32)],
                },
                value: ScalarExpr::Local(2),
            },
        ]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    check_kernel(&k).expect("well formed");
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[-1.0]))];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(b) = &args[0] else {
        unreachable!("a buffer")
    };
    f32::from_le_bytes(b.bytes[..4].try_into().unwrap())
}

#[test]
fn a_lane_of_a_pack_evaluates_when_the_lanes_are_not_the_compute_dtype() {
    let int = |v| ScalarExpr::ConstInt(v, U32);
    assert_eq!(run_pack_of_locals(U32, [int(7), int(30)]), 37.0);
    let f16 = |v| {
        ScalarExpr::Cast(
            Box::new(c(v)),
            CastSpec {
                to: ElementKind::F16,
                round: RoundMode::NearestEven,
                sat: Saturation::Wrap,
            },
        )
    };
    assert_eq!(
        run_pack_of_locals(ElementKind::F16, [f16(1.5), f16(2.25)]),
        3.75
    );
}

/// A one-thread kernel that loads four `elem` lanes from element `first` and stores one lane, widened, to `out[0]`.
fn nibble_kernel(elem: ElementKind, first: i64, lane: u8) -> KernelFn {
    let at = |buffer, i: i64| Place::Logical {
        buffer,
        coords: vec![ScalarExpr::ConstInt(i128::from(i), U32)],
    };
    // a sub-byte Cast takes an integer on the other side
    let int = ScalarExpr::Cast(
        Box::new(extract(ScalarExpr::Local(0), lane)),
        CastSpec {
            to: ElementKind::I32,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    );
    let wide = to_f32(int);
    KernelFn::new(
        "nibbles",
        F32,
        vec![
            Param::buffer("in", elem, BufferRole::Read, Some(1)),
            Param::buffer("out", F32, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::packed(elem, 4)],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: at(0, first),
            },
            Stmt::Store {
                place: at(1, 0),
                value: wide,
            },
        ]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

/// Runs `nibble_kernel` over the bytes `21 43 E5 87` and returns the stored float.
fn run_nibbles(elem: ElementKind, first: i64, lane: u8) -> Result<f32, KernelTrap> {
    let k = nibble_kernel(elem, first, lane);
    check_kernel(&k).expect("well formed");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer {
            bytes: vec![0x21, 0x43, 0xE5, 0x87],
            dtype: elem,
            shape: vec![8],
            strides: vec![1],
            base_offset: 0,
        }),
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[-100.0])),
    ];
    run_launch(&k, &mut args).map(|_| {
        let KernelArg::Buffer(b) = &args[1] else {
            unreachable!("a buffer")
        };
        f32::from_le_bytes(b.bytes[..4].try_into().unwrap())
    })
}

/// Four-bit lanes (ROADMAP U15): lane 0 is the low nibble of the first byte, `I4` sign-extends, and an unaligned vector
/// load of them traps.
#[test]
fn a_vector_load_of_four_bit_lanes_reads_each_nibble() {
    let run = run_nibbles;
    // elements 4 to 7 are the nibbles 5, E, 7, 8
    for (lane, unsigned, signed) in [
        (0, 5.0, 5.0),
        (1, 14.0, -2.0),
        (2, 7.0, 7.0),
        (3, 8.0, -8.0),
    ] {
        assert_eq!(
            run(ElementKind::U4, 4, lane),
            Ok(unsigned),
            "U4 lane {lane}"
        );
        assert_eq!(run(ElementKind::I4, 4, lane), Ok(signed), "I4 lane {lane}");
    }
    assert_eq!(
        run(ElementKind::U4, 2, 0),
        Err(KernelTrap::UnalignedVectorAccess { lanes: 4 })
    );
}

/// A kernel-layer integer operator (bitwise, shift) under a `Bitcast`, a `Cast` or a `BitcastPacked` is typed by the
/// kernel rules, so a checked kernel runs (it panicked "ill-typed Bitcast operand").
#[test]
fn a_kernel_integer_operator_under_a_reinterpretation_runs() {
    use unpopped::ir::BinaryOp;
    let and = || {
        ScalarExpr::Binary(
            BinaryOp::BitAnd,
            Box::new(ScalarExpr::ConstInt(0x3FC0_00FF, U32)),
            Box::new(ScalarExpr::ConstInt(0xFFFF_FF00, U32)),
        )
    };
    let bits = ScalarExpr::Bitcast(Box::new(and()), F32);
    assert_eq!(run_value(bits), 1.5);
    assert_eq!(run_value(to_f32(and())), 0x3FC0_0000_u32 as f32);
    let lane = extract(ScalarExpr::BitcastPacked(Box::new(and()), U8, 4), 3);
    assert_eq!(run_value(to_f32(lane)), 63.0);
}
