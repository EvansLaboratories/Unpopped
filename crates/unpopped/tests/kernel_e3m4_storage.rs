// SPDX-License-Identifier: MIT OR Apache-2.0
//! `F8E3M4` as a stored kernel element (ROADMAP U68): a buffer, local, scalar parameter or allocation of it is admitted, a
//! load and a store copy its byte, and its value is read and written through a `Cast`. It is declined as the compute type,
//! and nothing does arithmetic on it (nor on its sibling `F8UE4M3`) without that `Cast`.

use unpopped::exec::LaunchShape;
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const E3M4: ElementKind = ElementKind::F8E3M4;
const UE4M3: ElementKind = ElementKind::F8UE4M3;
const F32: ElementKind = ElementKind::F32;

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::ConstInt(0, ElementKind::I64)],
    }
}

fn cast(e: ScalarExpr, to: ElementKind) -> ScalarExpr {
    let spec = CastSpec {
        to,
        round: RoundMode::NearestEven,
        sat: Saturation::Wrap,
    };
    ScalarExpr::Cast(Box::new(e), spec)
}

/// `wide[0] = f32(x[0])`, `twice[0] = e3m4(f32(x[0]) * 2)`, `copy[0] = x[0]`.
fn scale_kernel(compute: ElementKind) -> KernelFn {
    let wide = cast(ScalarExpr::Local(0), F32);
    let doubled = ScalarExpr::Add(Box::new(wide.clone()), Box::new(wide.clone()));
    let store = |b, value| Stmt::Store {
        place: at(b),
        value,
    };
    let body = vec![
        Stmt::Load {
            local: 0,
            place: at(0),
        },
        store(1, wide),
        store(2, cast(doubled, E3M4)),
        store(3, ScalarExpr::Local(0)),
    ];
    let params = vec![
        Param::buffer("x", E3M4, BufferRole::Read, Some(1)),
        Param::buffer("wide", F32, BufferRole::Write, Some(1)),
        Param::buffer("twice", E3M4, BufferRole::Write, Some(1)),
        Param::buffer("copy", E3M4, BufferRole::Write, Some(1)),
    ];
    KernelFn::new(
        "k",
        compute,
        params,
        vec![LocalDecl::scalar(E3M4)],
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn run(code: u8) -> (f32, u8, u8) {
    let k = scale_kernel(F32);
    assert_eq!(check_kernel(&k), Ok(()));
    let buf = |t, bytes| KernelArg::Buffer(TypedBuffer::new(t, vec![1], vec![1], bytes));
    let mut args = vec![
        buf(E3M4, vec![code]),
        buf(F32, vec![0; 4]),
        buf(E3M4, vec![0]),
        buf(E3M4, vec![0]),
    ];
    run_launch(&k, &mut args).unwrap();
    let byte = |i: usize| match &args[i] {
        KernelArg::Buffer(b) => b.bytes.clone(),
        _ => unreachable!(),
    };
    let wide = f32::from_le_bytes(byte(1)[..4].try_into().unwrap());
    (wide, byte(2)[0], byte(3)[0])
}

/// KISS 0.24.0 6.1-0019: sign 1, exponent 3 (bias 3), mantissa 4, infinity at exponent 7 with mantissa 0, NaN at exponent 7
/// otherwise; written here, not taken from the codec.
fn value(code: u8) -> f32 {
    let sign = if code & 0x80 == 0 { 1.0 } else { -1.0 };
    let (e, m) = (i32::from((code >> 4) & 7), f32::from(code & 15));
    sign * match (e, code & 15) {
        (0, _) => m / 16.0 * 2f32.powi(-2),
        (7, 0) => f32::INFINITY,
        (7, _) => f32::NAN,
        _ => (1.0 + m / 16.0) * 2f32.powi(e - 3),
    }
}

#[test]
fn every_code_is_copied_read_through_a_cast_and_a_doubled_value_stored_back() {
    for code in 0..=u8::MAX {
        let (wide, twice, copy) = run(code);
        assert_eq!(copy, code, "a load and a store copy the byte {code:#04x}");
        let v = value(code);
        if v.is_nan() {
            assert!(wide.is_nan() && value(twice).is_nan(), "code {code:#04x}");
            continue;
        }
        assert_eq!(wide.to_bits(), v.to_bits(), "code {code:#04x}");
        // doubling is exact up to the largest finite value (15.5), and past it `Wrap` overflows to infinity
        let doubled = 2.0 * v;
        let want = if doubled.abs() > 15.5 {
            f32::INFINITY.copysign(doubled)
        } else {
            doubled
        };
        assert_eq!(value(twice).to_bits(), want.to_bits(), "code {code:#04x}");
    }
}

#[test]
fn it_is_not_a_compute_type() {
    assert_eq!(
        check_kernel(&scale_kernel(E3M4)),
        Err(KernelError::DtypeNotComputed { dtype: E3M4 })
    );
}

/// `out[0] = f32(op(x[0], x[0]))` with no `Cast` between the load and the operator.
fn arithmetic_kernel(
    elem: ElementKind,
    op: fn(Box<ScalarExpr>, Box<ScalarExpr>) -> ScalarExpr,
) -> KernelFn {
    let x = || Box::new(ScalarExpr::Local(0));
    KernelFn::new(
        "a",
        F32,
        vec![
            Param::buffer("x", elem, BufferRole::Read, Some(1)),
            Param::buffer("out", F32, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(elem)],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: at(0),
            },
            Stmt::Store {
                place: at(1),
                value: cast(op(x(), x()), F32),
            },
        ]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

#[test]
fn nothing_computes_on_a_stored_8_bit_float_without_a_cast() {
    for elem in [E3M4, UE4M3] {
        for op in [ScalarExpr::Add, ScalarExpr::Mul] {
            let got = check_kernel(&arithmetic_kernel(elem, op));
            assert!(got.is_err(), "{elem:?}: arithmetic was admitted: {got:?}");
        }
    }
    // the control: the same kernel over F32 passes
    assert_eq!(
        check_kernel(&arithmetic_kernel(F32, ScalarExpr::Add)),
        Ok(())
    );
}
