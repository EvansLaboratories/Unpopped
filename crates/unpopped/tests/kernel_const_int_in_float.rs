// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Constant integer expressions in a float kernel** are evaluated at their own integer type.

use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, Param, Place, Stmt};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, run_kernel};
use unpopped_vocab::ElementKind as E;

fn c(v: i128, t: E) -> Box<ScalarExpr> {
    Box::new(ScalarExpr::ConstInt(v, t))
}

fn run(value: ScalarExpr) -> f32 {
    let k = KernelFn::new(
        "k",
        E::F32,
        vec![Param::buffer("out", E::F32, BufferRole::Write, Some(1))],
        vec![],
        Block(vec![Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![ScalarExpr::ConstInt(0, E::I32)],
            },
            value: ScalarExpr::Cast(
                Box::new(value),
                CastSpec {
                    to: E::F32,
                    round: RoundMode::NearestEven,
                    sat: Saturation::Wrap,
                },
            ),
        }]),
    );
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0]))];
    run_kernel(&k, &mut args).expect("the kernel runs");
    let KernelArg::Buffer(b) = &args[0] else {
        panic!("a buffer")
    };
    f32::from_le_bytes(b.bytes[..4].try_into().expect("four bytes"))
}

#[test]
fn a_u32_constant_expression_keeps_its_unsigned_value() {
    let max = u32::MAX as f32;
    let bin = |op, a: i128, b: i128| ScalarExpr::Binary(op, c(a, E::U32), c(b, E::U32));
    let m = i128::from(u32::MAX);
    let got = [
        run(bin(BinaryOp::BitXor, 0, m)),
        run(bin(BinaryOp::BitOr, 0, m)),
        run(bin(BinaryOp::BitAnd, m, m)),
        run(bin(BinaryOp::Shr, m, 0)),
        run(bin(BinaryOp::Shl, m, 0)),
        run(ScalarExpr::Div(c(m, E::U32), c(1, E::U32))),
    ];
    assert_eq!(got, [max; 6]);
}
