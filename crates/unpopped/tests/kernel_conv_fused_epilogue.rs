// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A convolution with a fused epilogue** (union row CUTLASS 51): each thread computes one output element of an NHWC
//! convolution (stride 1, no padding) and, in the same kernel, multiplies it by its channel's scale, adds its channel's bias
//! and applies a ReLU. The reference scatters each input element into the outputs it reaches and then does the epilogue.
//! Mutants (activation before the bias; the first channel's scale for every channel) fail by value.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, Unroll, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{F32, U32};

const H: usize = 4;
const W: usize = 5;
const C: usize = 2;
const R: usize = 3;
const S: usize = 2;
const K: usize = 3;
const P: usize = H - R + 1;
const Q: usize = W - S + 1;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mutant {
    None,
    ReluBeforeBias,
    FirstScale,
}

fn l(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
}
fn cu(v: usize) -> ScalarExpr {
    ScalarExpr::ConstInt(v as i128, U32)
}
fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}
fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Mul(Box::new(a), Box::new(b))
}
fn relu(a: ScalarExpr) -> ScalarExpr {
    let zero = ScalarExpr::Const(0.0);
    ScalarExpr::Binary(BinaryOp::Max, Box::new(a), Box::new(zero))
}
fn thread(dim: u8) -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(dim))
}
fn at(buffer: u32, i: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![i],
    }
}
fn load(local: u32, buffer: u32, i: ScalarExpr) -> Stmt {
    Stmt::Load {
        local,
        place: at(buffer, i),
    }
}
fn counted(local: u32, end: usize, body: Vec<Stmt>) -> Stmt {
    Stmt::For {
        unroll: Unroll::None,
        local,
        start: cu(0),
        end: cu(end),
        step: cu(1),
        body: Block(body),
    }
}

/// The convolution at output `(p, q, k)` = threads `(2, 1, 0)`, into local 0. Buffers 0 `x` `[H*W*C]`, 1 `f` `[K*R*S*C]`.
fn convolve() -> Stmt {
    let (p, q, k) = (thread(2), thread(1), thread(0));
    let x = add(
        mul(add(mul(add(p, l(1)), cu(W)), add(q, l(2))), cu(C)),
        l(3),
    );
    let f = add(
        mul(add(mul(add(mul(k, cu(R)), l(1)), cu(S)), l(2)), cu(C)),
        l(3),
    );
    let tap = vec![
        load(4, 0, x),
        load(5, 1, f),
        Stmt::Assign {
            local: 0,
            value: add(l(0), mul(l(4), l(5))),
        },
    ];
    counted(1, R, vec![counted(2, S, vec![counted(3, C, tap)])])
}

/// Buffers 2 `scale` `[K]`, 3 `bias` `[K]`, 4 `out` `[P*Q*K]`. Locals: 0 the sum, 1 to 3 the tap, 4 `x`, 5 `f`, 6 the
/// channel's scale, 7 its bias.
fn kernel(mutant: Mutant) -> KernelFn {
    let (p, q, k) = (thread(2), thread(1), thread(0));
    let scale_at = if mutant == Mutant::FirstScale {
        cu(0)
    } else {
        k.clone()
    };
    let scaled = mul(l(0), l(6));
    let value = if mutant == Mutant::ReluBeforeBias {
        add(relu(scaled), l(7))
    } else {
        relu(add(scaled, l(7)))
    };
    let body = vec![
        Stmt::Let {
            local: 0,
            init: ScalarExpr::Const(0.0),
        },
        convolve(),
        load(6, 2, scale_at),
        load(7, 3, k.clone()),
        Stmt::Store {
            place: at(4, add(mul(add(mul(p, cu(Q)), q), cu(K)), k)),
            value,
        },
    ];
    let params = ["x", "f", "scale", "bias", "out"]
        .map(|name| {
            let role = if name == "out" {
                BufferRole::ReadWrite
            } else {
                BufferRole::Read
            };
            Param::buffer(name, F32, role, Some(1))
        })
        .to_vec();
    let locals = [F32, U32, U32, U32, F32, F32, F32, F32]
        .map(LocalDecl::scalar)
        .to_vec();
    KernelFn::new("conv_fused_epilogue", F32, params, locals, Block(body))
        .with_launch(LaunchShape::new([K as u32, Q as u32, P as u32], [1, 1, 1]))
}

fn ints(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * (salt + 3) + salt) % 7) as f32 - 3.0)
        .collect()
}

const SCALE: [f32; K] = [0.5, -2.0, 4.0];
const BIAS: [f32; K] = [3.0, -1.0, 0.5];

fn reference() -> Vec<f32> {
    let (x, f) = (ints(H * W * C, 1), ints(K * R * S * C, 2));
    let mut sums = [0.0f32; P * Q * K];
    for (i, &v) in x.iter().enumerate() {
        let (ih, iw, c) = (i / (W * C), i / C % W, i % C);
        for (r, s) in (0..R * S).map(|t| (t / S, t % S)) {
            let (Some(p), Some(q)) = (ih.checked_sub(r), iw.checked_sub(s)) else {
                continue;
            };
            if p < P && q < Q {
                for k in 0..K {
                    sums[(p * Q + q) * K + k] += v * f[((k * R + r) * S + s) * C + c];
                }
            }
        }
    }
    sums.iter()
        .enumerate()
        .map(|(i, &v)| (v * SCALE[i % K] + BIAS[i % K]).max(0.0))
        .collect()
}

fn run(mutant: Mutant) -> Vec<f32> {
    let k = kernel(mutant);
    assert_eq!(check_kernel(&k), Ok(()));
    let data = [
        ints(H * W * C, 1),
        ints(K * R * S * C, 2),
        SCALE.to_vec(),
        BIAS.to_vec(),
        vec![0.0; P * Q * K],
    ];
    let mut args: Vec<KernelArg> = data
        .iter()
        .map(|v| KernelArg::Buffer(TypedBuffer::from_f32(&[v.len() as i64], v)))
        .collect();
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(out) = &args[4] else {
        unreachable!("a buffer")
    };
    out.bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn the_fused_convolution_matches_the_scatter_reference() {
    let want = reference();
    assert!(want.contains(&0.0) && want.iter().any(|&v| v > 0.0));
    assert_eq!(run(Mutant::None), want);
}

#[test]
fn the_epilogue_mutants_fail_by_value() {
    for m in [Mutant::ReluBeforeBias, Mutant::FirstScale] {
        assert_ne!(run(m), reference(), "{m:?}");
    }
}
