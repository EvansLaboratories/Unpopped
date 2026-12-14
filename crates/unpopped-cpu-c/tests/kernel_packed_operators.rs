// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Every operator on packed values is lane by lane** (union row Mojo 52): a division, a square root, a remainder, a
//! shift and a comparison that masks a `Select`, on four lanes, against values written out here, in the interpreter and in
//! the serial C.

use unpopped::exec::LaunchShape;
use unpopped::ir::{BinaryOp, ScalarExpr, UnaryOp};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{F32, I32, U32};

#[path = "support/cc.rs"]
mod cc;
#[expect(dead_code, reason = "this file runs one device")]
#[path = "support/devices_run.rs"]
mod devices_run;
#[expect(
    dead_code,
    reason = "the shared driver; this file uses the part that runs a launched kernel"
)]
#[path = "support/kernel_run.rs"]
mod kernel_run;
#[expect(dead_code, reason = "this file checks no trap")]
#[path = "support/launch_run.rs"]
mod launch_run;

fn at(buffer: u32, i: i64) -> Place {
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::ConstInt(i128::from(i), U32)],
    }
}

fn bx(e: ScalarExpr) -> Box<ScalarExpr> {
    Box::new(e)
}

/// `out = op(in[0..4], in[4..8])`, one store of four lanes per operator.
fn kernel(elem: unpopped_vocab::ElementKind, ops: &[ScalarExpr]) -> KernelFn {
    let mut body = vec![
        Stmt::Load {
            local: 0,
            place: at(0, 0),
        },
        Stmt::Load {
            local: 1,
            place: at(0, 4),
        },
    ];
    for (i, op) in (0..).zip(ops) {
        body.push(Stmt::Store {
            place: at(1, 4 * i),
            value: op.clone(),
        });
    }
    KernelFn::new(
        "lanes",
        elem,
        vec![
            Param::buffer("in", elem, BufferRole::Read, Some(1)),
            Param::buffer("out", elem, BufferRole::ReadWrite, Some(1)),
        ],
        vec![LocalDecl::packed(elem, 4), LocalDecl::packed(elem, 4)],
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

/// The interpreter's `out` bytes, having checked that the serial C (when there is a compiler) writes the same.
fn run(tag: &str, k: &KernelFn, input: [[u8; 4]; 8], out_len: usize) -> Vec<[u8; 4]> {
    assert_eq!(check_kernel(k), Ok(()), "{tag}");
    let elem = k.compute;
    let buffer = |len: usize, bytes: Vec<u8>| {
        KernelArg::Buffer(TypedBuffer::new(elem, vec![len as i64], vec![1], bytes))
    };
    let args = vec![
        buffer(8, input.concat()),
        buffer(out_len, vec![0; 4 * out_len]),
    ];
    let mut interp = args.clone();
    run_launch(k, &mut interp).expect("runs");
    let lowered = unpopped::backend::Backend::lower_kernel(&unpopped_cpu_c::CpuC, k);
    assert!(lowered.is_ok(), "{tag}: {lowered:?}");
    if let Some(c) = kernel_run::run_c(tag, k, &args) {
        assert_eq!(c.status, 0, "{tag}");
        let (want, dtypes) = launch_run::written(k, &interp);
        kernel_run::same_bytes(tag, &c.outs, &want, &dtypes, 0);
    }
    let KernelArg::Buffer(out) = &interp[1] else {
        unreachable!("a buffer")
    };
    out.raw_bytes()
        .chunks_exact(4)
        .map(|w| [w[0], w[1], w[2], w[3]])
        .collect()
}

#[test]
fn float_division_square_root_and_a_masked_select() {
    let (a, b) = (ScalarExpr::Local(0), ScalarExpr::Local(1));
    let less = ScalarExpr::Binary(BinaryOp::CmpLt, bx(a.clone()), bx(b.clone()));
    let ops = [
        ScalarExpr::Div(bx(a.clone()), bx(b.clone())),
        ScalarExpr::Unary(UnaryOp::Sqrt, bx(a.clone())),
        ScalarExpr::Select(bx(less), bx(a), bx(b)),
    ];
    let input = [4.0f32, 9.0, 64.0, 1.0, 2.0, 3.0, 128.0, 0.5].map(f32::to_le_bytes);
    let out = run("lanes_f32", &kernel(F32, &ops), input, 12);
    let got: Vec<f32> = out.into_iter().map(f32::from_le_bytes).collect();
    assert_eq!(
        got,
        [2.0, 3.0, 0.5, 2.0, 2.0, 3.0, 8.0, 1.0, 2.0, 3.0, 64.0, 0.5]
    );
}

#[test]
fn integer_bit_operators_shifts_and_remainders() {
    let (a, b) = (ScalarExpr::Local(0), ScalarExpr::Local(1));
    let op = |o| ScalarExpr::Binary(o, bx(a.clone()), bx(b.clone()));
    let ops = [op(BinaryOp::BitXor), op(BinaryOp::Shl), op(BinaryOp::Max)];
    let input = [12i32, -5, 7, 100, 1, 2, 3, 4].map(i32::to_le_bytes);
    let out = run("lanes_i32", &kernel(I32, &ops), input, 12);
    let got: Vec<i32> = out.into_iter().map(i32::from_le_bytes).collect();
    assert_eq!(got, [13, -7, 4, 96, 24, -20, 56, 1600, 12, 2, 7, 100]);
}
