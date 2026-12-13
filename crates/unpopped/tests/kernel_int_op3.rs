// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`ScalarExpr::IntOp3`** in the interpreter: `lop3`, `prmt`, `shf` and `cvt.pack`, with the expected words worked by
//! hand from the PTX ISA 9.5 definitions.

use unpopped::exec::LaunchShape;
use unpopped::ir::{DpxOp, DpxType, IntOp3, PrmtMode, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, F32, I32, U32};

fn lit(v: u32, t: ElementKind) -> Box<ScalarExpr> {
    let v = if t == I32 {
        i128::from(v as i32)
    } else {
        i128::from(v)
    };
    Box::new(ScalarExpr::ConstInt(v, t))
}

fn kernel(value: ScalarExpr) -> KernelFn {
    KernelFn::new(
        "int_op3",
        U32,
        vec![Param::buffer("out", U32, BufferRole::Write, Some(1))],
        vec![],
        Block(vec![Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![ScalarExpr::ConstInt(0, U32)],
            },
            value,
        }]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn node(op: IntOp3, [a, b, c]: [u32; 3]) -> ScalarExpr {
    let t = if matches!(op, IntOp3::PackSat { .. }) {
        I32
    } else {
        U32
    };
    ScalarExpr::IntOp3(op, lit(a, t), lit(b, t), lit(c, U32))
}

fn eval(op: IntOp3, operands: [u32; 3]) -> u32 {
    let k = kernel(node(op, operands));
    let out = TypedBuffer::new(U32, vec![1], vec![1], vec![0; 4]);
    let mut args = [KernelArg::Buffer(out)];
    run_launch(&k, &mut args).unwrap_or_else(|e| panic!("{op:?}: {e:?}"));
    let KernelArg::Buffer(out) = &args[0] else {
        unreachable!("one buffer argument")
    };
    u32::from_le_bytes(out.bytes[..4].try_into().expect("four bytes"))
}

#[test]
fn lop3_reads_its_table_with_a_as_the_high_index_bit() {
    let (a, b, c) = (0xFF00_FF00, 0xF0F0_0F0F, 0x1234_5678);
    let of = |lut| eval(IntOp3::Lop3(lut), [a, b, c]);
    assert_eq!(of(0x80), a & b & c);
    assert_eq!(of(0xFE), a | b | c);
    assert_eq!(of(0x40), a & b & !c);
    assert_eq!(of(0x1A), (a & b | c) ^ a);
    assert_eq!((of(0x00), of(0xFF), of(0xF0)), (0, u32::MAX, a));
}

#[test]
fn prmt_picks_bytes_of_b_above_a_in_every_mode() {
    // byte n of {b, a} is 0x10 + n, except byte 7, whose sign bit is set
    let (a, b) = (0x1312_1110, 0x9716_1514);
    let of = |mode, c| eval(IntOp3::Prmt(mode), [a, b, c]);
    assert_eq!(of(PrmtMode::Bytes, 0x7650), 0x9716_1510);
    // selector 0xF replicates the sign of byte 7; 0x8 that of byte 0
    assert_eq!(of(PrmtMode::Bytes, 0x008F), 0x1010_00FF);
    let rows: [(PrmtMode, u32, u32); 6] = [
        (PrmtMode::F4e, 1, 0x1413_1211),
        (PrmtMode::B4e, 0, 0x1516_9710),
        (PrmtMode::Rc8, 2, 0x1212_1212),
        (PrmtMode::Ecl, 1, 0x1312_1111),
        (PrmtMode::Ecr, 1, 0x1111_1110),
        (PrmtMode::Rc16, 1, 0x1312_1312),
    ];
    for (mode, c, want) in rows {
        assert_eq!(of(mode, c), want, "{mode:?}");
        assert_eq!(of(mode, c | 0xFFFF_FFF0), want, "{mode:?} reads c & 3");
    }
}

#[test]
fn a_funnel_shift_wraps_or_clamps_its_amount() {
    let (a, b) = (0x8765_4321, 0x0FED_CBA9);
    let of = |left, clamp, c| eval(IntOp3::FunnelShift { left, clamp }, [a, b, c]);
    assert_eq!(of(true, false, 8), 0xEDCB_A987);
    assert_eq!(of(false, false, 8), 0xA987_6543);
    assert_eq!((of(true, false, 32), of(false, false, 32)), (b, a));
    assert_eq!((of(true, true, 32), of(false, true, 32)), (a, b));
    assert_eq!(of(true, true, 40), a);
    assert_eq!(of(true, false, 40), of(true, false, 8));
}

#[test]
fn cvt_pack_saturates_both_and_fills_from_c() {
    let pack = |signed, bits| IntOp3::PackSat { signed, bits };
    let minus = |v: i32| v as u32;
    let c = 0x1234_5678;
    assert_eq!(eval(pack(false, 16), [70_000, 5, c]), 0xFFFF_0005);
    assert_eq!(
        eval(pack(true, 16), [minus(-40_000), 40_000, c]),
        0x8000_7FFF
    );
    assert_eq!(eval(pack(true, 8), [minus(-1), 200, c]), 0x5678_FF7F);
    assert_eq!(eval(pack(false, 4), [minus(-3), 99, c]), 0x3456_780F);
    assert_eq!(eval(pack(true, 2), [minus(-9), 1, c]), 0x2345_6789);
}

#[test]
fn the_checker_takes_32_bit_integers_only_and_the_listed_widths() {
    let refused = |v| check_kernel(&kernel(v)).is_err();
    let float = Box::new(ScalarExpr::Const(1.0));
    let word = || lit(1, U32);
    let bad = IntOp3::Lop3(1);
    assert_eq!(check_kernel(&kernel(node(bad, [1, 2, 3]))), Ok(()));
    let mut f = kernel(ScalarExpr::IntOp3(bad, float, word(), word()));
    f.compute = F32;
    assert!(check_kernel(&f).is_err(), "a float operand");
    let widths = IntOp3::PackSat {
        signed: true,
        bits: 3,
    };
    assert!(refused(node(widths, [1, 2, 3])), "a width cvt.pack has not");
    let unsigned = ScalarExpr::IntOp3(
        IntOp3::PackSat {
            signed: true,
            bits: 8,
        },
        word(),
        word(),
        word(),
    );
    assert!(refused(unsigned), "cvt.pack converts signed integers");
}

#[test]
fn dp4a_adds_four_byte_products_to_c_by_each_operands_signedness() {
    // bytes of a: 1, 2, 3, 0xFF; bytes of b: 10, 20, 30, 2
    let (a, b) = (0xFF03_0201, 0x021E_140A);
    let of = |a_signed, b_signed, c| eval(IntOp3::Dp4a { a_signed, b_signed }, [a, b, c]);
    assert_eq!(of(false, false, 5), 5 + 10 + 40 + 90 + 510);
    assert_eq!(of(true, false, 5), 5 + 10 + 40 + 90 - 2);
    // the sum wraps
    assert_eq!(of(false, false, u32::MAX), 649);
}

#[test]
fn the_dpx_ops_read_words_and_halves_by_their_type() {
    let of = |op, ty, w: [i32; 3]| eval(IntOp3::Dpx(op, ty), w.map(|v| v as u32)) as i32;
    use DpxOp::{AddMax, AddMin, Max3, Min3};
    use DpxType::{S16x2, S16x2Relu, S32, S32Relu, U16x2, U32 as Word};
    assert_eq!(of(Max3, S32, [-5, -9, -7]), -5);
    assert_eq!(of(Max3, Word, [-5, 9, 7]), -5);
    assert_eq!(of(Min3, S32, [-5, -9, -7]), -9);
    assert_eq!(of(Min3, S32Relu, [-5, -9, -7]), 0);
    assert_eq!(of(AddMax, S32, [3, 4, 5]), 7);
    assert_eq!(of(AddMin, S32, [3, 4, 5]), 5);
    // the sum wraps before the comparison
    assert_eq!(of(AddMax, S32, [i32::MAX, 1, 0]), 0);
    assert_eq!(of(AddMin, S32Relu, [-3, 1, 9]), 0);
    // halves are independent: (high, low)
    let pair = |hi: i16, lo: i16| ((u32::from(hi as u16) << 16) | u32::from(lo as u16)) as i32;
    let w = [pair(-2, 100), pair(-3, 0x7000), pair(-9, 5)];
    assert_eq!(of(Max3, S16x2, w), pair(-2, 0x7000));
    assert_eq!(of(Max3, U16x2, w), pair(-2, 0x7000));
    assert_eq!(of(Min3, U16x2, w), pair(-9, 5));
    assert_eq!(of(AddMax, S16x2, w), pair(-5, 0x7064));
    assert_eq!(of(AddMin, S16x2Relu, w), pair(0, 5));
}

#[test]
fn bfe_extracts_a_field_and_fills_above_it() {
    let a = 0x8000_F0F0;
    let of = |signed, pos, len| eval(IntOp3::Bfe { signed }, [a, pos, len]);
    assert_eq!(of(false, 4, 8), 0x0F);
    assert_eq!(of(true, 4, 8), 0x0F);
    // the field's top bit is set
    assert_eq!(of(true, 12, 4), 0xFFFF_FFFF);
    assert_eq!(of(false, 12, 4), 0xF);
    // past bit 31: the fill is bit 31 of `a`, for a field that starts inside or beyond
    assert_eq!(of(true, 28, 8), 0xFFFF_FFF8);
    assert_eq!(of(false, 28, 8), 0x8);
    assert_eq!(of(true, 40, 8), u32::MAX);
    assert_eq!(of(false, 40, 8), 0);
    assert_eq!(
        (of(true, 4, 0), of(false, 0, 32), of(false, 0, 255)),
        (0, a, a)
    );
    // only the low byte of the position and length is read
    assert_eq!(of(false, 0x104, 0x108), 0x0F);
}

#[test]
fn bfi_inserts_the_low_bits_of_a_into_b() {
    let of = |a, b, pos: u32, len: u32| eval(IntOp3::Bfi, [a, b, pos | len << 8]);
    assert_eq!(of(0xFFFF_FFAB, 0x1111_1111, 8, 8), 0x1111_AB11);
    assert_eq!(of(0xFF, 0, 28, 8), 0xF000_0000);
    assert_eq!(of(0xFF, 7, 32, 8), 7);
    assert_eq!(of(0xFF, 7, 4, 0), 7);
    assert_eq!(of(0xABCD_EF01, 0, 0, 32), 0xABCD_EF01);
}

#[test]
fn mad_hi_adds_c_to_the_high_word_of_the_product() {
    let of = |signed, a, b, c| eval(IntOp3::MadHi { signed }, [a, b, c]);
    assert_eq!(of(false, u32::MAX, u32::MAX, 0), 0xFFFF_FFFE);
    assert_eq!(of(true, u32::MAX, u32::MAX, 0), 0);
    assert_eq!(of(true, u32::MAX, 2, 0), u32::MAX);
    assert_eq!(of(false, u32::MAX, 2, 0), 1);
    // the addition wraps
    assert_eq!(of(false, 1 << 31, 4, u32::MAX), 1);
}
