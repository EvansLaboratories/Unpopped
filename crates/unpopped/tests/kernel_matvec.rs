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
use unpopped_vocab::ElementKind::{F32, U32};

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
