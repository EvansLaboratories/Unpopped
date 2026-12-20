// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::Sample` of FP8 texels (ROADMAP U21): each FP8 value widens to `F32` exactly, so the filter's weights act on the texel's
//! own value. An element that does not widen exactly stays refused, beside the accepted control.

use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Module, Param, Place, SampleAddress, SampleFilter,
    Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::run_module;
use unpopped_vocab::ElementKind::{self, F32, Fp8E4M3FN, Fp8E5M2, I32, U32};

fn kernel(elem: ElementKind, c: f64, filter: SampleFilter) -> KernelFn {
    let params = vec![
        Param::buffer("t", elem, BufferRole::Read, Some(1)),
        Param::buffer("out", F32, BufferRole::Write, Some(1)),
    ];
    let body = vec![
        Stmt::Sample {
            local: 0,
            buffer: 0,
            coords: vec![ScalarExpr::Const(c)],
            filter,
            address: SampleAddress::Clamp,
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

fn sample(elem: ElementKind, bytes: &[u8], c: f64, f: SampleFilter) -> f32 {
    let module = Module::new(vec![kernel(elem, c, f)]);
    let n = bytes.len() as i64;
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::new(elem, vec![n], vec![1], bytes.to_vec())),
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
    ];
    run_module(&module, 0, &mut args).expect("runs");
    let KernelArg::Buffer(out) = &args[1] else {
        unreachable!("a buffer")
    };
    f32::from_le_bytes(out.bytes[..4].try_into().unwrap())
}

#[test]
fn fp8_texels_widen_exactly() {
    // E4M3FN: 0x30 = 0.5, 0x38 = 1.0, 0x40 = 2.0
    let e4 = [0x38u8, 0x40];
    assert_eq!(sample(Fp8E4M3FN, &e4, 1.0, SampleFilter::Linear), 1.5);
    assert_eq!(sample(Fp8E4M3FN, &e4, 1.5, SampleFilter::Nearest), 2.0);
    assert_eq!(sample(Fp8E4M3FN, &[0x30], 0.5, SampleFilter::Nearest), 0.5);
    // E5M2: 0x3C = 1.0, 0x40 = 2.0, 0xC0 = -2.0
    let e5 = [0x3Cu8, 0xC0];
    assert_eq!(sample(Fp8E5M2, &e5, 1.0, SampleFilter::Linear), -0.5);
    assert_eq!(sample(Fp8E5M2, &e5, 0.5, SampleFilter::Nearest), 1.0);
}

#[test]
fn an_element_that_does_not_widen_exactly_is_still_refused() {
    assert_eq!(
        check_kernel(&kernel(Fp8E4M3FN, 0.5, SampleFilter::Nearest)),
        Ok(())
    );
    assert_eq!(
        check_kernel(&kernel(Fp8E5M2, 0.5, SampleFilter::Nearest)),
        Ok(())
    );
    assert!(check_kernel(&kernel(I32, 0.5, SampleFilter::Nearest)).is_err());
}
