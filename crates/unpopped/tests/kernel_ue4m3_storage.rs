// SPDX-License-Identifier: MIT OR Apache-2.0
//! `F8UE4M3` as a stored kernel element (ROADMAP U47, the NVFP4 scale): a buffer, local or allocation of it is admitted
//! and its value is read and written through a `Cast`; it is still declined as the compute type.

use unpopped::exec::LaunchShape;
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const UE: ElementKind = ElementKind::F8UE4M3;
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

/// `out[0] = f32(x[0])` and `back[0] = ue4m3(f32(x[0]) * 2)`.
fn scale_kernel(compute: ElementKind) -> KernelFn {
    let wide = cast(ScalarExpr::Local(0), F32, Saturation::Wrap);
    let doubled = ScalarExpr::Add(Box::new(wide.clone()), Box::new(wide.clone()));
    let body = vec![
        Stmt::Load {
            local: 0,
            place: at(0),
        },
        Stmt::Store {
            place: at(1),
            value: wide,
        },
        Stmt::Store {
            place: at(2),
            value: cast(doubled, UE, Saturation::ClampFinite),
        },
    ];
    let params = vec![
        Param::buffer("x", UE, BufferRole::Read, Some(1)),
        Param::buffer("out", F32, BufferRole::Write, Some(1)),
        Param::buffer("back", UE, BufferRole::Write, Some(1)),
    ];
    KernelFn::new(
        "k",
        compute,
        params,
        vec![LocalDecl::scalar(UE)],
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn run(code: u8) -> (f32, u8) {
    let k = scale_kernel(F32);
    assert_eq!(check_kernel(&k), Ok(()));
    let buf = |t, bytes| KernelArg::Buffer(TypedBuffer::new(t, vec![1], vec![1], bytes));
    let mut args = vec![buf(UE, vec![code]), buf(F32, vec![0; 4]), buf(UE, vec![0])];
    run_launch(&k, &mut args).unwrap();
    let (KernelArg::Buffer(out), KernelArg::Buffer(back)) = (&args[1], &args[2]) else {
        unreachable!()
    };
    let out = f32::from_le_bytes(out.bytes[..4].try_into().unwrap());
    (out, back.bytes[0])
}

/// KISS 0.24.0 6.1-0020: no sign, exponent 4 (bias 7), mantissa 3, `0x7F` NaN; written here, not taken from the codec.
fn value(code: u8) -> f32 {
    let (e, m) = (i32::from(code >> 3), f32::from(code & 7));
    match e {
        0 => m / 8.0 * 2f32.powi(-6),
        _ => (1.0 + m / 8.0) * 2f32.powi(e - 7),
    }
}

#[test]
fn every_code_reads_through_a_cast_and_a_doubled_value_is_stored_back() {
    for code in 0..0x7Fu8 {
        let (out, back) = run(code);
        assert_eq!(out, value(code), "code {code:#04x}");
        // doubling is exact until it saturates at the largest finite code (448)
        let twice = (2.0 * value(code)).min(448.0);
        assert_eq!(value(back), twice, "code {code:#04x}");
    }
    let (out, back) = run(0x7F);
    assert!(out.is_nan());
    assert_eq!(back, 0x7F);
}

#[test]
fn it_is_not_a_compute_type() {
    assert_eq!(
        check_kernel(&scale_kernel(UE)),
        Err(KernelError::DtypeNotComputed { dtype: UE })
    );
}
