// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The operand alignment contract of a vectorised GEMM** (union row CUTLASS 7): `A` is read four `F32` at a time (a 16-byte
//! access), so its leading dimension must be a multiple of 4 elements. Every such leading dimension gives the reference
//! product, with the padding between rows filled with NaN; one that is not a multiple of 4 traps on the second row.
//! A kernel that takes `K` for the leading dimension reads the padding and fails by value.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, Unroll, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{F32, I32};

const M: usize = 3;
const N: usize = 2;
const K: usize = 8;

fn c(v: usize) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v as i64), I32)
}
fn l(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
}
fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}
fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Mul(Box::new(a), Box::new(b))
}
fn thread(axis: u8) -> ScalarExpr {
    ScalarExpr::Cast(
        Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(axis))),
        CastSpec {
            to: I32,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    )
}
fn at(buffer: u32, i: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![i],
    }
}

/// One vector of four `K` steps: `a` as one access, `b` (row-major `K x N`) element by element.
fn vector_step(lda: usize) -> Vec<Stmt> {
    let (n, m) = (thread(0), thread(1));
    let k0 = mul(l(1), c(4));
    let mut step = vec![Stmt::Load {
        local: 2,
        place: at(0, add(mul(m, c(lda)), k0.clone())),
    }];
    for lane in 0..4u8 {
        let k = add(k0.clone(), c(usize::from(lane)));
        step.push(Stmt::Load {
            local: 3 + u32::from(lane),
            place: at(1, add(mul(k, c(N)), n.clone())),
        });
        step.push(Stmt::Assign {
            local: 0,
            value: add(
                l(0),
                mul(
                    ScalarExpr::Extract(Box::new(l(2)), lane),
                    l(3 + u32::from(lane)),
                ),
            ),
        });
    }
    step
}

/// Thread `(n, m)` computes `out[m][n]`. Locals: 0 `acc`, 1 the vector index, 2 four elements of `a`, 3 to 6 four of `b`.
fn gemm(lda: usize) -> KernelFn {
    let params = vec![
        Param::buffer("a", F32, BufferRole::Read, Some(1)),
        Param::buffer("b", F32, BufferRole::Read, Some(1)),
        Param::buffer("out", F32, BufferRole::ReadWrite, Some(1)),
    ];
    let mut locals = vec![
        LocalDecl::scalar(F32),
        LocalDecl::scalar(I32),
        LocalDecl::packed(F32, 4),
    ];
    locals.extend(vec![LocalDecl::scalar(F32); 4]);
    let body = vec![
        Stmt::Let {
            local: 0,
            init: ScalarExpr::Const(0.0),
        },
        Stmt::For {
            unroll: Unroll::None,
            local: 1,
            start: c(0),
            end: c(K / 4),
            step: c(1),
            body: Block(vector_step(lda)),
        },
        Stmt::Store {
            place: at(2, add(mul(thread(1), c(N)), thread(0))),
            value: l(0),
        },
    ];
    KernelFn::new("aligned_gemm", F32, params, locals, Block(body))
        .with_launch(LaunchShape::new([N as u32, M as u32, 1], [1, 1, 1]))
}

fn a_at(m: usize, k: usize) -> f32 {
    ((m * 5 + k * 3) % 11) as f32 - 4.0
}
fn b_at(k: usize, n: usize) -> f32 {
    ((k * 7 + n * 2) % 9) as f32 - 3.0
}

fn reference() -> Vec<f32> {
    (0..M * N)
        .map(|i| (0..K).map(|k| a_at(i / N, k) * b_at(k, i % N)).sum())
        .collect()
}

/// `A` stored with leading dimension `stored`, NaN in the padding; the kernel is told `told`.
fn run(stored: usize, told: usize) -> Result<Vec<f32>, KernelTrap> {
    let mut a = vec![f32::NAN; M * stored];
    for m in 0..M {
        for k in 0..K {
            a[m * stored + k] = a_at(m, k);
        }
    }
    let b: Vec<f32> = (0..K * N).map(|i| b_at(i / N, i % N)).collect();
    let kernel = gemm(told);
    assert_eq!(check_kernel(&kernel), Ok(()), "lda {told}");
    let buffer = |v: &[f32]| KernelArg::Buffer(TypedBuffer::from_f32(&[v.len() as i64], v));
    let mut args = vec![buffer(&a), buffer(&b), buffer(&[0.0; M * N])];
    run_launch(&kernel, &mut args)?;
    let KernelArg::Buffer(out) = &args[2] else {
        unreachable!("a buffer")
    };
    Ok(out
        .bytes
        .chunks(4)
        .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
        .collect())
}

#[test]
fn every_leading_dimension_of_a_multiple_of_four_gives_the_product() {
    for lda in [8, 12, 16] {
        assert_eq!(run(lda, lda), Ok(reference()), "lda {lda}");
    }
}

#[test]
fn a_leading_dimension_that_breaks_the_16_byte_rule_traps() {
    assert_eq!(
        run(10, 10),
        Err(KernelTrap::UnalignedVectorAccess { lanes: 4 })
    );
}

#[test]
fn taking_k_for_the_leading_dimension_fails_by_value() {
    let got = run(12, K).expect("aligned, so it runs");
    let want = reference();
    assert_eq!(got[..N], want[..N], "row 0 starts at 0 under either");
    assert!(got[N..].iter().any(|v| v.is_nan()), "{got:?}");
}
