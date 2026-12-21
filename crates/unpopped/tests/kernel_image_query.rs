// SPDX-License-Identifier: MIT OR Apache-2.0
//! **An image size query** (`Stmt::ImageQuery`; ROADMAP U21): the texel count along one dimension of a buffer, or its level
//! count, which is 1. The oracle's answer is checked against the shape the test built, the checker's refusals each have an
//! accepted control beside them, and the query reads no texel.

use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, ImageQueryKind, KernelError, KernelFn, LocalDecl, Param, Place, Stmt,
    check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{F32, I32, U32};

fn u(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, U32)
}

/// One thread: query each of `queries` of the `rows x cols` image into `out[i]`.
fn kernel(role: BufferRole, queries: &[ImageQueryKind]) -> KernelFn {
    let mut body = Vec::new();
    for (i, q) in queries.iter().enumerate() {
        body.push(Stmt::ImageQuery {
            local: i as u32,
            buffer: 0,
            query: *q,
        });
        body.push(Stmt::Store {
            place: Place::Logical {
                buffer: 1,
                coords: vec![u(i as i128)],
            },
            value: ScalarExpr::Local(i as u32),
        });
    }
    KernelFn::new(
        "image_query",
        I32,
        vec![
            Param::buffer("img", F32, role, Some(2)),
            Param::buffer("out", U32, BufferRole::Write, Some(1)),
        ],
        queries.iter().map(|_| LocalDecl::scalar(U32)).collect(),
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn run(k: &KernelFn, rows: usize, cols: usize, n: usize) -> Vec<u32> {
    assert_eq!(check_kernel(k), Ok(()));
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::new(
            F32,
            vec![rows as i64, cols as i64],
            vec![cols as i64, 1],
            vec![0; 4 * rows * cols],
        )),
        KernelArg::Buffer(TypedBuffer::new(
            U32,
            vec![n as i64],
            vec![1],
            vec![0; 4 * n],
        )),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(b) = &args[1] else {
        unreachable!("a buffer")
    };
    b.bytes
        .chunks(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

#[test]
fn the_query_returns_each_dimension_and_one_level() {
    let qs = [
        ImageQueryKind::Size(0),
        ImageQueryKind::Size(1),
        ImageQueryKind::Levels,
    ];
    assert_eq!(run(&kernel(BufferRole::Read, &qs), 3, 5, 3), [3, 5, 1]);
    // a different shape gives a different answer: the value is the buffer's, not a constant
    assert_eq!(run(&kernel(BufferRole::ReadWrite, &qs), 7, 2, 3), [7, 2, 1]);
}

#[test]
fn the_checker_refuses_what_an_image_cannot_be() {
    let ok = kernel(BufferRole::Read, &[ImageQueryKind::Size(1)]);
    assert_eq!(check_kernel(&ok), Ok(()));
    let past = kernel(BufferRole::Read, &[ImageQueryKind::Size(2)]);
    assert!(matches!(
        check_kernel(&past),
        Err(KernelError::TypeMismatch { .. })
    ));
    let write_only = kernel(BufferRole::Write, &[ImageQueryKind::Size(0)]);
    assert!(matches!(
        check_kernel(&write_only),
        Err(KernelError::TypeMismatch { .. })
    ));
}
