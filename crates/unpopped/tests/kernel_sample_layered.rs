// SPDX-License-Identifier: MIT OR Apache-2.0
//! A layered `Stmt::Sample` (ROADMAP U21): the layer is the buffer's first dimension, an integer that is never filtered and is
//! clamped to the buffer, and the coordinates filter the rest (the `tex1DLayered` / `tex2DLayered` of CUDA). Expected values are
//! computed from the layout, each refusal beside an accepted control.

use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Module, Param, Place, SampleAddress,
    SampleFilter, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::run_module;
use unpopped_vocab::ElementKind::{F32, I32, U32};

use SampleFilter::{Linear, Nearest};

fn kernel(layer: Option<ScalarExpr>, coords: &[f64], rank: u8, filter: SampleFilter) -> KernelFn {
    let params = vec![
        Param::buffer("t", F32, BufferRole::Read, Some(rank)),
        Param::buffer("out", F32, BufferRole::Write, Some(1)),
    ];
    let body = vec![
        Stmt::Sample {
            local: 0,
            buffer: 0,
            coords: coords.iter().map(|&c| ScalarExpr::Const(c)).collect(),
            filter,
            address: SampleAddress::Clamp,
            layer,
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

fn layer(l: i128) -> Option<ScalarExpr> {
    Some(ScalarExpr::ConstInt(l, I32))
}

/// Sample a buffer of shape `shape` whose texel is `100 * layer + 10 * row + column`.
fn sample(shape: &[i64], l: i128, coords: &[f64], f: SampleFilter) -> f32 {
    let (rank, mut data) = (shape.len(), Vec::new());
    let (rows, cols) = if rank == 3 {
        (shape[1], shape[2])
    } else {
        (1, shape[1])
    };
    for a in 0..shape[0] {
        for r in 0..rows {
            for c in 0..cols {
                data.push((100 * a + 10 * r + c) as f32);
            }
        }
    }
    let mut strides = vec![1i64; rank];
    for d in (0..rank - 1).rev() {
        strides[d] = strides[d + 1] * shape[d + 1];
    }
    let module = Module::new(vec![kernel(layer(l), coords, rank as u8, f)]);
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(shape, &data)),
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
    ];
    let _ = strides;
    run_module(&module, 0, &mut args).expect("runs");
    let KernelArg::Buffer(out) = &args[1] else {
        unreachable!("a buffer")
    };
    f32::from_le_bytes(out.bytes[..4].try_into().unwrap())
}

#[test]
fn a_1d_layered_read_picks_its_layer_and_filters_along_the_row() {
    let at = |l, x, f| sample(&[3, 4], l, &[x], f);
    assert_eq!(at(1, 2.5, Nearest), 102.0);
    assert_eq!(at(2, 0.5, Nearest), 200.0);
    // half way between texels 0 and 1 of layer 2: the layer is not mixed in
    assert_eq!(at(2, 1.0, Linear), 200.5);
    assert_eq!(at(0, 1.0, Linear), 0.5);
}

#[test]
fn a_layer_outside_the_buffer_is_clamped() {
    let at = |l| sample(&[3, 4], l, &[0.5], Nearest);
    assert_eq!(at(-5), 0.0);
    assert_eq!(at(2), 200.0);
    assert_eq!(at(99), 200.0);
}

#[test]
fn a_2d_layered_read_filters_both_axes_inside_one_layer() {
    let at = |l, c: [f64; 2], f| sample(&[2, 2, 3], l, &c, f);
    // layer 1, row 1, column 2
    assert_eq!(at(1, [1.5, 2.5], Nearest), 112.0);
    // the centre of the 2x2 corner (rows 0-1, columns 0-1) of layer 1: (100 + 101 + 110 + 111) / 4
    assert_eq!(at(1, [1.0, 1.0], Linear), 105.5);
}

#[test]
fn refusals_have_an_accepted_control_beside_each() {
    assert_eq!(check_kernel(&kernel(layer(1), &[0.5], 2, Nearest)), Ok(()));
    // one coordinate too many for the rank once the layer is counted
    assert!(matches!(
        check_kernel(&kernel(layer(1), &[0.5, 0.5], 2, Nearest)),
        Err(KernelError::TypeMismatch { what }) if what.contains("coordinate count")
    ));
    // a layer that is not an integer
    let float_layer = Some(ScalarExpr::Const(1.0));
    assert!(matches!(
        check_kernel(&kernel(float_layer, &[0.5], 2, Nearest)),
        Err(KernelError::TypeMismatch { what }) if what.contains("layer")
    ));
    // a layer and nothing to filter
    assert!(check_kernel(&kernel(layer(0), &[], 1, Nearest)).is_err());
}
