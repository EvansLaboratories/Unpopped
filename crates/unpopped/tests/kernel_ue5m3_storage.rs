// SPDX-License-Identifier: MIT OR Apache-2.0
//! `F8UE5M3` as a stored kernel element (ROADMAP U47; KISS 0.35.0 6.1-0022, the unsigned E5M3 scale): a buffer of it is
//! admitted and its value is read and written through a `Cast`; it is still declined as the compute type, and a `Cast`
//! into it saturates. No emitter in this repository lowers it.

use unpopped::exec::LaunchShape;
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const UE: ElementKind = ElementKind::F8UE5M3;
const F32: ElementKind = ElementKind::F32;

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::ConstInt(0, ElementKind::I64)],
    }
}

fn cast(e: ScalarExpr, to: ElementKind, sat: Saturation) -> ScalarExpr {
    let spec = CastSpec {
        to,
        round: RoundMode::NearestEven,
        sat,
    };
    ScalarExpr::Cast(Box::new(e), spec)
}

/// `out[0] = f32(x[0])` and `back[0] = ue5m3(y[0])`.
fn scale_kernel(compute: ElementKind, sat: Saturation) -> KernelFn {
    let body = vec![
        Stmt::Load {
            local: 0,
            place: at(0),
        },
        Stmt::Store {
            place: at(1),
            value: cast(ScalarExpr::Local(0), F32, Saturation::Wrap),
        },
        Stmt::Load {
            local: 1,
            place: at(2),
        },
        Stmt::Store {
            place: at(3),
            value: cast(ScalarExpr::Local(1), UE, sat),
        },
    ];
    let params = vec![
        Param::buffer("x", UE, BufferRole::Read, Some(1)),
        Param::buffer("out", F32, BufferRole::Write, Some(1)),
        Param::buffer("y", F32, BufferRole::Read, Some(1)),
        Param::buffer("back", UE, BufferRole::Write, Some(1)),
    ];
    let locals = vec![LocalDecl::scalar(UE), LocalDecl::scalar(F32)];
    KernelFn::new("k", compute, params, locals, Block(body))
        .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

/// (the value of `code`, the code of `y`)
fn run(code: u8, y: f32) -> (f32, u8) {
    let k = scale_kernel(F32, Saturation::ClampFinite);
    assert_eq!(check_kernel(&k), Ok(()));
    let buf = |t, bytes| KernelArg::Buffer(TypedBuffer::new(t, vec![1], vec![1], bytes));
    let mut args = vec![
        buf(UE, vec![code]),
        buf(F32, vec![0; 4]),
        buf(F32, y.to_le_bytes().to_vec()),
        buf(UE, vec![0]),
    ];
    run_launch(&k, &mut args).unwrap();
    let (KernelArg::Buffer(out), KernelArg::Buffer(back)) = (&args[1], &args[3]) else {
        unreachable!()
    };
    let out = f32::from_le_bytes(out.bytes[..4].try_into().unwrap());
    (out, back.bytes[0])
}

/// KISS 0.35.0 6.1-0022: no sign, exponent 5 (bias 15), mantissa 3, `0xFF` NaN; written here, not taken from the codec.
fn value(code: u8) -> f32 {
    let (e, m) = (i32::from(code >> 3), f32::from(code & 7));
    match e {
        0 => m / 8.0 * 2f32.powi(-14),
        _ => (1.0 + m / 8.0) * 2f32.powi(e - 15),
    }
}

#[test]
fn every_code_reads_its_value_and_encodes_back_to_itself() {
    for code in 0..0xFFu8 {
        let (out, back) = run(code, value(code));
        assert_eq!(out, value(code), "code {code:#04x}");
        assert_eq!(back, code, "code {code:#04x}");
    }
    assert!(run(0xFF, 0.0).0.is_nan());
    assert_eq!(value(0xFE), 114_688.0);
}

#[test]
fn a_cast_into_it_rounds_to_nearest_even_and_saturates() {
    let step = 2f32.powi(-17); // the smallest subnormal
    for (y, code) in [
        (f32::NAN, 0xFF),
        (-1.0, 0x00),
        (-0.0, 0x00),
        (f32::NEG_INFINITY, 0x00),
        (f32::INFINITY, 0xFE),
        (114_688.0, 0xFE),
        (130_000.0, 0xFE),
        (1.0e9, 0xFE),
        (1.0625, 0x78),
        (1.1875, 0x7A),
        (step * 0.5, 0x00),
        (step * 1.5, 0x02),
    ] {
        assert_eq!(run(0, y).1, code, "{y}");
    }
}

#[test]
fn a_wrapping_cast_into_it_is_refused() {
    assert!(matches!(
        check_kernel(&scale_kernel(F32, Saturation::Wrap)),
        Err(KernelError::Type(_))
    ));
}

#[test]
fn it_is_not_a_compute_type() {
    assert_eq!(
        check_kernel(&scale_kernel(UE, Saturation::ClampFinite)),
        Err(KernelError::DtypeNotComputed { dtype: UE })
    );
}

#[test]
fn it_survives_the_text_codec() {
    let text = serde_json::to_string(&LocalDecl::scalar(UE)).expect("serialises");
    let back: LocalDecl = serde_json::from_str(&text).expect("parses");
    assert_eq!(back.elem, UE, "{text}");
}
