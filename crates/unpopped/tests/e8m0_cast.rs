// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`Cast` from `F8E8M0`**: a kernel loads an MX block scale and converts it to `f32` or `f64`. Code `c` is `2^(c - 127)`
//! and `0xFF` is NaN (OCP MX; the decoder is `cast_ref::decode_e8m0`). The expected values come from `powi`, over all
//! 256 codes. `F8E8M0` is a source only, and only into `f32`, `f32s` and `f64`.

use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, run_kernel};
use unpopped::types::check_cast;
use unpopped_vocab::ElementKind::{self, Bf16, F8E6M2, F8E8M0, F16, F32, F64, I32, U8};

fn spec(to: ElementKind) -> CastSpec {
    CastSpec {
        to,
        round: RoundMode::NearestEven,
        sat: Saturation::Wrap,
    }
}

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::ConstInt(0, I32)],
    }
}

/// `out[0] = (to) scale[0]`, returning the bytes of `out`.
fn convert(code: u8, to: ElementKind, width: usize) -> Vec<u8> {
    let k = KernelFn::new(
        "e8m0_cast",
        to,
        vec![
            Param::buffer("scale", F8E8M0, BufferRole::Read, Some(1)),
            Param::buffer("out", to, BufferRole::ReadWrite, Some(1)),
        ],
        vec![LocalDecl::scalar(F8E8M0)],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: at(0),
            },
            Stmt::Store {
                place: at(1),
                value: ScalarExpr::Cast(Box::new(ScalarExpr::Local(0)), spec(to)),
            },
        ]),
    );
    assert_eq!(check_kernel(&k), Ok(()));
    let buffer = |ty, bytes| KernelArg::Buffer(TypedBuffer::new(ty, vec![1], vec![1], bytes));
    let mut args = vec![buffer(F8E8M0, vec![code]), buffer(to, vec![0; width])];
    run_kernel(&k, &mut args).expect("runs");
    let KernelArg::Buffer(b) = &args[1] else {
        unreachable!("a buffer")
    };
    b.bytes.clone()
}

#[test]
fn every_code_converts_to_its_power_of_two() {
    for code in 0..=254u8 {
        let want = 2f64.powi(i32::from(code) - 127);
        let single = f32::from_le_bytes(convert(code, F32, 4).try_into().unwrap());
        let double = f64::from_le_bytes(convert(code, F64, 8).try_into().unwrap());
        assert_eq!(f64::from(single), want, "code {code}");
        assert_eq!(double, want, "code {code}");
    }
}

#[test]
fn the_nan_code_converts_to_nan() {
    assert!(f32::from_le_bytes(convert(0xFF, F32, 4).try_into().unwrap()).is_nan());
}

#[test]
fn every_other_direction_and_destination_is_refused() {
    assert!(check_cast(F8E8M0, spec(F32)).is_ok());
    for to in [F16, Bf16, I32, U8, F8E8M0] {
        assert!(check_cast(F8E8M0, spec(to)).is_err(), "to {to:?}");
    }
    assert!(check_cast(F32, spec(F8E8M0)).is_err());
    assert!(check_cast(F8E6M2, spec(F32)).is_err());
}
