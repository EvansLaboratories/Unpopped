// SPDX-License-Identifier: MIT OR Apache-2.0
//! What `F8E8M0` (the MX block scale, ROADMAP U47) is not: it is loaded, copied and cast from (`e8m0_cast.rs`), never cast into,
//! computed with or used as a compute type.

use unpopped::exec::LaunchShape;
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const E8: ElementKind = ElementKind::F8E8M0;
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

/// `out[0] = value`, `back[0] = x[0]`, where local 0 holds `x[0]`.
fn kernel(compute: ElementKind, value: ScalarExpr, back: ScalarExpr) -> KernelFn {
    let body = vec![
        Stmt::Load {
            local: 0,
            place: at(0),
        },
        Stmt::Store {
            place: at(1),
            value,
        },
        Stmt::Store {
            place: at(2),
            value: back,
        },
    ];
    let params = vec![
        Param::buffer("x", E8, BufferRole::Read, Some(1)),
        Param::buffer("out", F32, BufferRole::Write, Some(1)),
        Param::buffer("back", E8, BufferRole::Write, Some(1)),
    ];
    KernelFn::new(
        "k",
        compute,
        params,
        vec![LocalDecl::scalar(E8)],
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn wide() -> ScalarExpr {
    cast(ScalarExpr::Local(0), F32, Saturation::Wrap)
}

#[test]
fn every_code_reads_through_a_cast_and_copies_unchanged() {
    let k = kernel(F32, wide(), ScalarExpr::Local(0));
    assert_eq!(check_kernel(&k), Ok(()));
    // 2^(code - 127) by repeated doubling from 2^-127, written here and not taken from the codec
    let mut expect = f32::from_bits(1 << 22);
    for code in 0..=255u8 {
        let buf = |t, bytes| KernelArg::Buffer(TypedBuffer::new(t, vec![1], vec![1], bytes));
        let mut args = vec![buf(E8, vec![code]), buf(F32, vec![0; 4]), buf(E8, vec![0])];
        run_launch(&k, &mut args).unwrap();
        let (KernelArg::Buffer(out), KernelArg::Buffer(back)) = (&args[1], &args[2]) else {
            unreachable!()
        };
        let out = f32::from_le_bytes(out.bytes[..4].try_into().unwrap());
        if code == 0xFF {
            assert!(out.is_nan());
        } else {
            assert_eq!(out, expect, "code {code:#04x}");
            expect *= 2.0;
        }
        assert_eq!(back.bytes[0], code, "code {code:#04x}");
    }
}

#[test]
fn a_cast_into_it_is_declined() {
    for sat in [Saturation::Wrap, Saturation::ClampFinite] {
        let k = kernel(F32, wide(), cast(wide(), E8, sat));
        assert!(check_kernel(&k).is_err(), "{sat:?}");
    }
}

#[test]
fn arithmetic_on_two_codes_is_declined() {
    let sum = ScalarExpr::Add(
        Box::new(ScalarExpr::Local(0)),
        Box::new(ScalarExpr::Local(0)),
    );
    let k = kernel(F32, wide(), sum);
    assert!(check_kernel(&k).is_err());
}

#[test]
fn it_is_not_a_compute_type() {
    let k = kernel(E8, wide(), ScalarExpr::Local(0));
    assert_eq!(
        check_kernel(&k),
        Err(KernelError::DtypeNotComputed { dtype: E8 })
    );
}
