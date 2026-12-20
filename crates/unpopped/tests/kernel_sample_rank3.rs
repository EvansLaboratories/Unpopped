// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::Sample` of a rank-3 buffer and of an element that widens to `F32` exactly (ROADMAP U21): trilinear and nearest reads in
//! the buffer's coordinate order, `I8`, `U16` and `F16` texels, and the refusals (rank 4, an element that does not widen exactly)
//! each beside an accepted control.

use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Module, Param, Place, SampleAddress,
    SampleFilter, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::run_module;
use unpopped_vocab::ElementKind::{self, F16, F32, I8, I32, U16, U32};

use SampleAddress::Clamp;
use SampleFilter::{Linear, Nearest};

fn kernel(elem: ElementKind, coords: &[f64], filter: SampleFilter) -> KernelFn {
    let params = vec![
        Param::buffer("t", elem, BufferRole::Read, Some(coords.len() as u8)),
        Param::buffer("out", F32, BufferRole::Write, Some(1)),
    ];
    let body = vec![
        Stmt::Sample {
            local: 0,
            buffer: 0,
            coords: coords.iter().map(|&c| ScalarExpr::Const(c)).collect(),
            filter,
            address: Clamp,
            layer: None,
        },
        Stmt::Store {
            place: Place::Logical {
                buffer: 1,
                coords: vec![ScalarExpr::ConstInt(0, U32)],
            },
            value: ScalarExpr::Local(0),
        },
    ];
    KernelFn::new("k", F32, params, vec![LocalDecl::scalar(F32)], Block(body))
}

/// Sample a buffer of `elem` texels given as little-endian `bytes`.
fn sample(
    elem: ElementKind,
    shape: &[i64],
    bytes: Vec<u8>,
    coords: &[f64],
    f: SampleFilter,
) -> f32 {
    let mut strides = vec![1i64; shape.len()];
    for d in (0..shape.len().saturating_sub(1)).rev() {
        strides[d] = strides[d + 1] * shape[d + 1];
    }
    let module = Module::new(vec![kernel(elem, coords, f)]);
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::new(elem, shape.to_vec(), strides, bytes)),
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
    ];
    run_module(&module, 0, &mut args).expect("runs");
    let KernelArg::Buffer(out) = &args[1] else {
        unreachable!("a buffer")
    };
    f32::from_le_bytes(out.bytes[..4].try_into().unwrap())
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// A 2x2x2 volume holding 0..8, the last dimension fastest.
fn volume() -> Vec<u8> {
    f32_bytes(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
}

#[test]
fn a_rank_3_buffer_is_read_in_coordinate_order() {
    let at = |c: [f64; 3], f| sample(F32, &[2, 2, 2], volume(), &c, f);
    // texel (1, 0, 1) is 1*4 + 0*2 + 1
    assert_eq!(at([1.5, 0.5, 1.5], Nearest), 5.0);
    assert_eq!(at([0.5, 0.5, 1.5], Nearest), 1.0);
    assert_eq!(at([0.5, 1.5, 0.5], Nearest), 2.0);
    // on a texel centre the filter reads that texel alone
    assert_eq!(at([1.5, 0.5, 0.5], Linear), 4.0);
    // half way along the first axis only: (0 + 4) / 2
    assert_eq!(at([1.0, 0.5, 0.5], Linear), 2.0);
    // half way along each axis: the mean of all eight
    assert_eq!(at([1.0, 1.0, 1.0], Linear), 3.5);
    // a quarter of the way along the last axis, texels (0,0,0)=0 and (0,0,1)=1
    assert_eq!(at([0.5, 0.5, 0.75], Linear), 0.25);
}

#[test]
fn integer_and_half_texels_widen_exactly() {
    let i8s: Vec<u8> = [-128i8, 0, 127, 5].iter().map(|&v| v as u8).collect();
    assert_eq!(sample(I8, &[4], i8s.clone(), &[1.0], Linear), -64.0);
    assert_eq!(sample(I8, &[4], i8s, &[0.5], Nearest), -128.0);
    let u16s: Vec<u8> = [0u16, 65535].iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(sample(U16, &[2], u16s, &[1.0], Linear), 32767.5);
    // binary16: 1.5 = 0x3E00, 0.5 = 0x3800
    let halves: Vec<u8> = [0x3E00u16, 0x3800]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(sample(F16, &[2], halves.clone(), &[1.0], Linear), 1.0);
    assert_eq!(sample(F16, &[2], halves, &[1.5], Nearest), 0.5);
}

#[test]
fn refusals_have_an_accepted_control_beside_each() {
    let ok = |e, n: usize| check_kernel(&kernel(e, &vec![0.5; n], Nearest));
    assert_eq!(ok(F32, 3), Ok(()));
    assert_eq!(ok(F16, 3), Ok(()));
    let rank = ok(F32, 4);
    assert!(
        matches!(rank, Err(KernelError::TypeMismatch { what }) if what.contains("rank 1 to 3"))
    );
    // an element that does not widen to F32 without rounding keeps the refusal
    let wide = ok(I32, 2);
    assert!(
        matches!(wide, Err(KernelError::TypeMismatch { what }) if what.contains("element other than"))
    );
}
