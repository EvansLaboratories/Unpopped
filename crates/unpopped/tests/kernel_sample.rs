// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::Sample`: the checker and the oracle.

use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Module, Param, Place, SampleAddress, SampleFilter,
    Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::run_module;
use unpopped_vocab::ElementKind::{F32, U32};

use SampleAddress::{Clamp, Wrap};
use SampleFilter::{Linear, Nearest};

/// Sample `t` (a buffer of `coords.len()` dimensions, role `role`) into `out[0]`.
fn kernel(coords: &[f64], role: BufferRole, how: (SampleFilter, SampleAddress)) -> KernelFn {
    let rank = Some(coords.len() as u8);
    let params = vec![
        Param::buffer("t", F32, role, rank),
        Param::buffer("out", F32, BufferRole::Write, Some(1)),
    ];
    let body = vec![
        Stmt::Sample {
            local: 0,
            buffer: 0,
            coords: coords.iter().map(|&c| ScalarExpr::Const(c)).collect(),
            filter: how.0,
            address: how.1,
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
    let locals = vec![LocalDecl::scalar(F32)];
    KernelFn::new("k", F32, params, locals, Block(body))
}

fn sample(
    shape: &[i64],
    texels: &[f32],
    coords: &[f64],
    how: (SampleFilter, SampleAddress),
) -> f32 {
    let module = Module::new(vec![kernel(coords, BufferRole::Read, how)]);
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(shape, texels)),
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
    ];
    run_module(&module, 0, &mut args).expect("runs");
    let KernelArg::Buffer(out) = &args[1] else {
        unreachable!("a buffer")
    };
    f32::from_le_bytes(out.bytes[..4].try_into().unwrap())
}

#[test]
fn one_dimension_filters_and_addresses() {
    let t = [10.0, 20.0, 40.0];
    for (c, how, want) in [
        (1.0, (Nearest, Clamp), 20.0),
        (0.9, (Nearest, Clamp), 10.0),
        (-0.5, (Nearest, Clamp), 10.0),
        (-0.5, (Nearest, Wrap), 40.0),
        (3.5, (Nearest, Wrap), 10.0),
        (1.5, (Linear, Clamp), 20.0),
        (1.75, (Linear, Clamp), 25.0),
        (0.0, (Linear, Clamp), 10.0),
        (0.0, (Linear, Wrap), 25.0),
    ] {
        assert_eq!(sample(&[3], &t, &[c], how), want, "{c} {how:?}");
    }
}

#[test]
fn two_dimensions_take_coordinates_in_the_buffer_order() {
    // rows [1, 2, 3] and [5, 9, 13]
    let t = [1.0, 2.0, 3.0, 5.0, 9.0, 13.0];
    assert_eq!(sample(&[2, 3], &t, &[1.5, 0.5], (Nearest, Clamp)), 5.0);
    // a quarter of the way from row 0 to row 1, half way from column 1 to column 2
    assert_eq!(sample(&[2, 3], &t, &[0.75, 2.0], (Linear, Clamp)), 4.625);
}

#[test]
fn the_checker_wants_a_read_buffer() {
    assert!(check_kernel(&kernel(&[0.5], BufferRole::Read, (Nearest, Clamp))).is_ok());
    assert!(check_kernel(&kernel(&[0.5], BufferRole::ReadWrite, (Nearest, Clamp))).is_err());
}
