// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::MatVec` and `Stmt::OuterAccumulate` (Slang union row 27, part): the checker and the oracle.

use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, Module, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped::oracle::run_module;
use unpopped_vocab::ElementKind::{self, F16, F32, F64, Fp8E5M2, I8, I32, U8, U32};

fn at(buffer: u32, i: i128) -> Place {
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::ConstInt(i, U32)],
    }
}

/// Buffers `m` (read-write), `x`, `y` (read-write).
fn kernel(body: Stmt) -> KernelFn {
    let p = |n, role| Param::buffer(n, F32, role, Some(1));
    let params = vec![
        p("m", BufferRole::ReadWrite),
        p("x", BufferRole::Read),
        p("y", BufferRole::ReadWrite),
    ];
    KernelFn::new("k", F32, params, vec![], Block(vec![body]))
}

fn args(values: [&[f32]; 3]) -> Vec<KernelArg> {
    values
        .iter()
        .map(|v| KernelArg::Buffer(TypedBuffer::from_f32(&[v.len() as i64], v)))
        .collect()
}

fn read(a: &KernelArg) -> Vec<f32> {
    let KernelArg::Buffer(b) = a else {
        unreachable!("a buffer")
    };
    let four = |c: &[u8]| f32::from_le_bytes(c.try_into().unwrap());
    b.bytes.chunks(4).map(four).collect()
}

fn mat_vec(bias: Option<Place>, rows: u32, cols: u32) -> Stmt {
    Stmt::MatVec {
        out: at(2, 0),
        matrix: at(0, 0),
        input: at(1, 0),
        bias,
        rows,
        cols,
    }
}

fn outer(matrix: Place) -> Stmt {
    Stmt::OuterAccumulate {
        matrix,
        row: at(1, 0),
        col: at(2, 0),
        rows: 2,
        cols: 3,
    }
}

#[test]
fn a_row_major_product_with_and_without_a_bias() {
    let m = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    for (bias, want) in [(None, [321.0, 654.0]), (Some(at(2, 0)), [331.0, 674.0])] {
        let module = Module::new(vec![kernel(mat_vec(bias, 2, 3))]);
        let mut a = args([&m, &[1.0, 10.0, 100.0], &[10.0, 20.0]]);
        run_module(&module, 0, &mut a).expect("runs");
        assert_eq!(read(&a[2]), want);
    }
}

#[test]
fn every_thread_adds_its_outer_product() {
    let k = kernel(outer(at(0, 0))).with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]));
    assert_eq!(check_kernel(&k), Ok(()));
    let mut a = args([&[1.0; 6], &[2.0, 3.0], &[1.0, 10.0, 100.0]]);
    run_launch(&k, &mut a).expect("runs");
    assert_eq!(read(&a[0]), [9.0, 81.0, 801.0, 13.0, 121.0, 1201.0]);
}

#[test]
fn the_checker_bounds_the_shape_and_the_roles() {
    assert_eq!(
        check_kernel(&kernel(mat_vec(None, 2, 3))),
        Ok(()),
        "control"
    );
    for (rows, cols) in [(0, 3), (2, 0), (1025, 3), (2, 1025)] {
        let r = check_kernel(&kernel(mat_vec(None, rows, cols)));
        assert!(matches!(r, Err(KernelError::TypeMismatch { .. })), "{r:?}");
    }
    // `x` is read-only: neither a result nor an accumulator
    let into_x = Stmt::MatVec {
        out: at(1, 0),
        matrix: at(0, 0),
        input: at(2, 0),
        bias: None,
        rows: 1,
        cols: 1,
    };
    assert!(check_kernel(&kernel(into_x)).is_err());
    assert!(check_kernel(&kernel(outer(at(1, 0)))).is_err());
}

#[test]
fn a_run_past_the_buffer_traps() {
    let module = Module::new(vec![kernel(mat_vec(None, 2, 3))]);
    let mut a = args([&[0.0; 5], &[0.0; 3], &[0.0; 2]]);
    assert!(run_module(&module, 0, &mut a).is_err());
}

/// Buffers `m`, `x`, `y`, `out` of the given elements: a 2x3 product with bias `y`, or an accumulate of `x`·`y` into `m`.
fn typed(body: Stmt, elements: [ElementKind; 4]) -> KernelFn {
    let roles = [
        ("m", BufferRole::ReadWrite),
        ("x", BufferRole::Read),
        ("y", BufferRole::Read),
        ("out", BufferRole::ReadWrite),
    ];
    let params = roles
        .into_iter()
        .zip(elements)
        .map(|((n, role), e)| Param::buffer(n, e, role, Some(1)))
        .collect();
    KernelFn::new("k", F32, params, vec![], Block(vec![body]))
}

fn typed_mat_vec() -> Stmt {
    Stmt::MatVec {
        out: at(3, 0),
        matrix: at(0, 0),
        input: at(1, 0),
        bias: Some(at(2, 0)),
        rows: 2,
        cols: 3,
    }
}

fn buffer(dtype: ElementKind, len: i64, bytes: Vec<u8>) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::new(dtype, vec![len], vec![1], bytes))
}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_words(a: &KernelArg) -> Vec<u32> {
    let KernelArg::Buffer(b) = a else {
        unreachable!("a buffer")
    };
    let four = |c: &[u8]| u32::from_le_bytes(c.try_into().unwrap());
    b.bytes.chunks(4).map(four).collect()
}

#[test]
fn half_and_byte_float_factors_sum_in_f32() {
    // 1.5 and -2.0 as F16; 1.0 and 0.5 as Fp8E5M2
    let halves = |v: &[u16]| v.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<_>>();
    let k = typed(typed_mat_vec(), [F16, Fp8E5M2, F32, F32]);
    assert_eq!(check_kernel(&k), Ok(()));
    let mut a = vec![
        buffer(
            F16,
            6,
            halves(&[0x3E00, 0xC000, 0x3E00, 0xC000, 0x3E00, 0xC000]),
        ),
        buffer(Fp8E5M2, 3, vec![0x3C, 0x38, 0x3C]),
        buffer(F32, 2, words(&[10.0_f32.to_bits(), 0])),
        buffer(F32, 2, words(&[0, 0])),
    ];
    run_module(&Module::new(vec![k]), 0, &mut a).expect("runs");
    // 10 + 1.5 - 1 + 1.5 = 12; -2 + 0.75 - 2 = -3.25
    let got: Vec<f32> = read_words(&a[3]).into_iter().map(f32::from_bits).collect();
    assert_eq!(got, [12.0, -3.25]);
}

#[test]
fn signed_and_unsigned_bytes_sum_in_i32_and_wrap() {
    let k = typed(typed_mat_vec(), [I8, U8, I32, I32]);
    assert_eq!(check_kernel(&k), Ok(()));
    let mut a = vec![
        buffer(I8, 6, vec![0x80, 0x80, 0x80, 127, 127, 127]),
        buffer(U8, 3, vec![255, 255, 255]),
        buffer(I32, 2, words(&[0, i32::MAX as u32])),
        buffer(I32, 2, words(&[0, 0])),
    ];
    run_module(&Module::new(vec![k]), 0, &mut a).expect("runs");
    let high = i32::MAX.wrapping_add(3 * 127 * 255);
    assert_eq!(read_words(&a[3]), [(-97_920_i32) as u32, high as u32]);
}

#[test]
fn an_integer_outer_product_accumulates_atomically_in_i32() {
    let outer = Stmt::OuterAccumulate {
        matrix: at(0, 0),
        row: at(1, 0),
        col: at(2, 0),
        rows: 2,
        cols: 1,
    };
    let k = typed(outer, [I32, I8, U8, I32]).with_launch(LaunchShape::new([2, 1, 1], [1, 1, 1]));
    assert_eq!(check_kernel(&k), Ok(()));
    let mut a = vec![
        buffer(I32, 2, words(&[1, 1])),
        buffer(I8, 2, vec![0xFF, 3]),
        buffer(U8, 1, vec![200]),
        buffer(I32, 1, words(&[0])),
    ];
    run_launch(&k, &mut a).expect("runs");
    assert_eq!(read_words(&a[0]), [(-399_i32) as u32, 1201]);
}

#[test]
fn the_factor_and_accumulator_elements_must_agree() {
    for elements in [
        [F32, I8, F32, F32],
        [I8, I8, F32, I32],
        [I8, I8, I32, F32],
        [F16, F16, F32, F16],
        [I32, I32, I32, I32],
        [F64, F64, F32, F32],
    ] {
        let r = check_kernel(&typed(typed_mat_vec(), elements));
        assert!(
            matches!(r, Err(KernelError::TypeMismatch { .. })),
            "{elements:?} {r:?}"
        );
    }
}
