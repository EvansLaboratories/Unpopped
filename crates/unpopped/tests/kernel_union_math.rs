// SPDX-License-Identifier: MIT OR Apache-2.0
//! `saturate`, `lerp`, `modf`, `frexp` and `sincos` (Slang 40 and 41) as compositions of existing nodes, each run on the
//! oracle against a reference written here.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr, UnaryOp};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, F32, U32};

type E = ScalarExpr;

fn b(e: E) -> Box<E> {
    Box::new(e)
}
fn u(v: u32) -> E {
    E::ConstInt(i128::from(v), U32)
}
fn c(v: f64) -> E {
    E::Const(v)
}
fn l(i: u32) -> E {
    E::Local(i)
}
fn bin(op: BinaryOp, x: E, y: E) -> E {
    E::Binary(op, b(x), b(y))
}
fn un(op: UnaryOp, x: E) -> E {
    E::Unary(op, b(x))
}
fn sub(x: E, y: E) -> E {
    E::Sub(b(x), b(y))
}
fn select(cond: E, then: E, other: E) -> E {
    E::Select(b(cond), b(then), b(other))
}
fn bits(x: E) -> E {
    E::Bitcast(b(x), U32)
}
fn cast(x: E, to: ElementKind) -> E {
    E::Cast(
        b(x),
        CastSpec {
            to,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    )
}

/// One thread per row of `N` inputs. Locals `0..N` (F32) hold the row, `extra` locals follow, and `results` are stored
/// as the bit patterns of the row's outputs.
fn run<const N: usize, const M: usize>(
    rows: &[[f32; N]],
    extra: &[ElementKind],
    prelude: Vec<Stmt>,
    results: [E; M],
) -> Vec<[f32; M]> {
    let tid = || E::Exec(ExecId::ThreadIdx(0));
    let index =
        |stride: usize, k: usize| E::Add(b(E::Mul(b(tid()), b(u(stride as u32)))), b(u(k as u32)));
    let at = |buffer, i| Place::Logical {
        buffer,
        coords: vec![i],
    };
    let mut body: Vec<Stmt> = (0..N)
        .map(|k| Stmt::Load {
            local: k as u32,
            place: at(0, index(N, k)),
        })
        .collect();
    body.extend(prelude);
    body.extend(results.into_iter().enumerate().map(|(k, e)| Stmt::Store {
        place: at(1, index(M, k)),
        value: bits(e),
    }));
    let params = vec![
        Param::buffer("in", F32, BufferRole::Read, Some(1)),
        Param::buffer("out", U32, BufferRole::Write, Some(1)),
    ];
    let types = std::iter::repeat_n(F32, N).chain(extra.iter().copied());
    let locals = types.map(LocalDecl::scalar).collect();
    let k = KernelFn::new("math", F32, params, locals, Block(body))
        .with_launch(LaunchShape::new([rows.len() as u32, 1, 1], [1, 1, 1]));
    execute::<N, M>(&k, rows)
}

/// Check `k`, run it over `rows` and read back `M` floats per row.
fn execute<const N: usize, const M: usize>(k: &KernelFn, rows: &[[f32; N]]) -> Vec<[f32; M]> {
    assert_eq!(check_kernel(k), Ok(()));
    let buffer = |dtype, bytes: Vec<u8>| {
        let n = bytes.len() as i64 / 4;
        KernelArg::Buffer(TypedBuffer::new(dtype, vec![n], vec![1], bytes))
    };
    let input = rows
        .iter()
        .flatten()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let mut args = vec![buffer(F32, input), buffer(U32, vec![0; rows.len() * M * 4])];
    run_launch(k, &mut args).expect("the oracle runs it");
    let KernelArg::Buffer(out) = &args[1] else {
        unreachable!("a buffer")
    };
    out.bytes
        .chunks(M * 4)
        .map(|row| {
            std::array::from_fn(|k| f32::from_le_bytes(row[k * 4..k * 4 + 4].try_into().unwrap()))
        })
        .collect()
}

fn assert_bits<const M: usize>(got: &[[f32; M]], want: &[[f32; M]]) {
    let to_bits = |v: &[[f32; M]]| v.iter().map(|r| r.map(f32::to_bits)).collect::<Vec<_>>();
    assert_eq!(to_bits(got), to_bits(want), "{got:?} against {want:?}");
}

#[test]
fn saturate_clamps_to_the_unit_interval_and_sends_nan_to_zero() {
    let rows = [
        [-2.0f32],
        [0.25],
        [1.5],
        [f32::INFINITY],
        [f32::NEG_INFINITY],
        [f32::NAN],
    ];
    let clamped = bin(
        BinaryOp::FminIeee,
        bin(BinaryOp::FmaxIeee, l(0), c(0.0)),
        c(1.0),
    );
    let got = run(&rows, &[], vec![], [clamped]);
    assert_bits(&got, &[[0.0], [0.25], [1.0], [1.0], [0.0], [0.0]]);
}

#[test]
fn lerp_moves_from_x_towards_y_by_s() {
    let rows = [
        [2.0f32, 10.0, 0.0],
        [2.0, 10.0, 1.0],
        [2.0, 10.0, 0.25],
        [-4.0, 4.0, 1.5],
    ];
    let lerp = E::Add(b(l(0)), b(E::Mul(b(sub(l(1), l(0))), b(l(2)))));
    let got = run(&rows, &[], vec![], [lerp]);
    assert_bits(&got, &[[2.0], [10.0], [4.0], [8.0]]);
}

#[test]
fn modf_splits_into_parts_that_both_keep_the_sign() {
    let rows = [
        [2.75f32],
        [-2.75],
        [-0.5],
        [-3.0],
        [f32::INFINITY],
        [f32::NEG_INFINITY],
    ];
    let infinite = bin(BinaryOp::CmpEq, un(UnaryOp::Abs, l(0)), c(f64::INFINITY));
    let difference = select(infinite, c(0.0), sub(l(0), un(UnaryOp::Trunc, l(0))));
    let fraction = bin(BinaryOp::Copysign, difference, l(0));
    let got = run(&rows, &[], vec![], [fraction, un(UnaryOp::Trunc, l(0))]);
    assert_bits(
        &got,
        &[
            [0.75, 2.0],
            [-0.75, -2.0],
            [-0.5, -0.0],
            [-0.0, -3.0],
            [0.0, f32::INFINITY],
            [-0.0, f32::NEG_INFINITY],
        ],
    );
}

/// `frexp`: a subnormal is first scaled by `2^24`; zero, infinity and NaN return themselves with exponent 0.
/// Local 0 is `x`, 1 the scaled value, 2 its bits.
fn frexp() -> (Vec<Stmt>, [E; 2]) {
    let magnitude = || un(UnaryOp::Abs, l(0));
    let subnormal = || {
        bin(
            BinaryOp::CmpLt,
            magnitude(),
            c(f64::from(f32::MIN_POSITIVE)),
        )
    };
    let ordinary = || {
        bin(
            BinaryOp::BitAnd,
            bin(BinaryOp::CmpGt, magnitude(), c(0.0)),
            bin(BinaryOp::CmpLt, magnitude(), c(f64::INFINITY)),
        )
    };
    let scaled = select(subnormal(), E::Mul(b(l(0)), b(c(16_777_216.0))), l(0));
    let prelude = vec![
        Stmt::Let {
            local: 1,
            init: scaled,
        },
        Stmt::Let {
            local: 2,
            init: bits(l(1)),
        },
    ];
    let kept = bin(BinaryOp::BitAnd, l(2), u(0x807F_FFFF));
    let mantissa = E::Bitcast(b(bin(BinaryOp::BitOr, kept, u(0x3F00_0000))), F32);
    let field = bin(BinaryOp::BitAnd, bin(BinaryOp::Shr, l(2), u(23)), u(0xFF));
    let bias = select(subnormal(), c(150.0), c(126.0));
    let exponent = sub(cast(field, F32), bias);
    let results = [
        select(ordinary(), mantissa, l(0)),
        select(ordinary(), exponent, c(0.0)),
    ];
    (prelude, results)
}

#[test]
fn frexp_returns_a_mantissa_below_one_and_its_power_of_two() {
    let rows = [
        [8.0f32],
        [-0.75],
        [f32::MAX],
        [f32::MIN_POSITIVE],
        [f32::from_bits(1)],
        [0.0],
        [f32::INFINITY],
    ];
    let (prelude, results) = frexp();
    let got = run(&rows, &[F32, U32], prelude, results);
    let below_one = f32::from_bits(0x3F7F_FFFF);
    assert_bits(
        &got,
        &[
            [0.5, 4.0],
            [-0.75, 0.0],
            [below_one, 128.0],
            [0.5, -125.0],
            [0.5, -148.0],
            [0.0, 0.0],
            [f32::INFINITY, 0.0],
        ],
    );
}

#[test]
fn sincos_is_two_results_from_one_operand() {
    let rows = [[0.0f32], [1.0], [-2.5]];
    let got = run(
        &rows,
        &[],
        vec![],
        [un(UnaryOp::Sin, l(0)), un(UnaryOp::Cos, l(0))],
    );
    for ([x], [s, co]) in rows.into_iter().zip(got) {
        assert!((s - x.sin()).abs() <= 1e-6, "sin {x}: {s}");
        assert!((co - x.cos()).abs() <= 1e-6, "cos {x}: {co}");
    }
}
