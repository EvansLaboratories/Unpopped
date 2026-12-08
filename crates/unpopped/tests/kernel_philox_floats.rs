// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Random words to floats** (the `rand` / `randn` conversions that follow a counter-based generator; the generator itself
//! is `kernel_philox.rs`). Uniform: the top 24 bits of a `u32` times `2^-24`, so `[0, 1)` and exact. Normal: Box-Muller,
//! `sqrt(-2 ln(1 - u0)) * cos(2 pi u1)`; `1 - u0` is never zero. The uniform reference is bit-exact; the normal one is
//! computed in `f64` and compared within a tolerance. Mutants (shift 7, sine for cosine) must fail by value.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr, UnaryOp};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const F32: ElementKind = ElementKind::F32;
const U32: ElementKind = ElementKind::U32;
/// Word pairs, one thread per pair. Zero, all ones, and the smallest word that is not zero after the shift.
const WORDS: [u32; 8] = [
    0,
    0,
    0xFFFF_FFFF,
    0x4000_0000,
    0x100,
    0xC000_0001,
    0x6627_E8D5,
    0xE169_C58D,
];
const N: usize = WORDS.len() / 2;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mutant {
    None,
    ShiftSeven,
    SineForCosine,
}

fn l(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
}
fn cf(v: f64) -> ScalarExpr {
    ScalarExpr::Const(v)
}
fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Mul(Box::new(a), Box::new(b))
}
fn un(op: UnaryOp, a: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Unary(op, Box::new(a))
}

/// The uniform float of the `u32` local `word`.
fn uniform(word: u32, shift: i128) -> ScalarExpr {
    let top = ScalarExpr::Binary(
        BinaryOp::Shr,
        Box::new(l(word)),
        Box::new(ScalarExpr::ConstInt(shift, U32)),
    );
    let float = ScalarExpr::Cast(
        Box::new(top),
        CastSpec {
            to: F32,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    );
    mul(float, cf(1.0 / 16_777_216.0))
}

/// Element `2 * thread + j` of `buffer`.
fn at(buffer: u32, j: i128) -> Place {
    let thread = ScalarExpr::Exec(ExecId::ThreadIdx(0));
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::Add(
            Box::new(mul(thread, ScalarExpr::ConstInt(2, U32))),
            Box::new(ScalarExpr::ConstInt(j, U32)),
        )],
    }
}

/// Buffers: `words` `[2N]`, `uniforms` `[2N]`, `normals` `[2N]` (element `2i` used). Locals: 0, 1 words; 2, 3 uniforms.
fn kernel(mutant: Mutant) -> KernelFn {
    let shift = if mutant == Mutant::ShiftSeven { 7 } else { 8 };
    let trig = if mutant == Mutant::SineForCosine {
        UnaryOp::Sin
    } else {
        UnaryOp::Cos
    };
    let one_minus = ScalarExpr::Sub(Box::new(cf(1.0)), Box::new(l(2)));
    let radius = un(UnaryOp::Sqrt, mul(cf(-2.0), un(UnaryOp::Log, one_minus)));
    let angle = un(trig, mul(cf(std::f64::consts::TAU), l(3)));
    let mut body: Vec<Stmt> = (0..2)
        .map(|j| Stmt::Load {
            local: j,
            place: at(0, i128::from(j)),
        })
        .collect();
    body.extend((0..2).map(|j| Stmt::Let {
        local: 2 + j,
        init: uniform(j, shift),
    }));
    body.extend((0..2).map(|j| Stmt::Store {
        place: at(1, i128::from(j)),
        value: l(2 + j),
    }));
    body.push(Stmt::Store {
        place: at(2, 0),
        value: mul(radius, angle),
    });
    let mut locals = vec![LocalDecl::scalar(U32); 2];
    locals.extend(vec![LocalDecl::scalar(F32); 2]);
    KernelFn::new(
        "philox_floats",
        F32,
        vec![
            Param::buffer("words", U32, BufferRole::Read, Some(1)),
            Param::buffer("uniforms", F32, BufferRole::Write, Some(1)),
            Param::buffer("normals", F32, BufferRole::Write, Some(1)),
        ],
        locals,
        Block(body),
    )
    .with_launch(LaunchShape::new([N as u32, 1, 1], [1, 1, 1]))
}

fn floats(arg: &KernelArg) -> Vec<f32> {
    let KernelArg::Buffer(b) = arg else {
        unreachable!("a buffer")
    };
    b.bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// `(uniforms, normals)`, one normal per pair.
fn run(mutant: Mutant) -> (Vec<f32>, Vec<f32>) {
    let k = kernel(mutant);
    check_kernel(&k).expect("well formed");
    let zeros = || KernelArg::Buffer(TypedBuffer::from_f32(&[2 * N as i64], &[0.0; 2 * N]));
    let words = TypedBuffer::new(
        U32,
        vec![WORDS.len() as i64],
        vec![1],
        WORDS.iter().flat_map(|w| w.to_le_bytes()).collect(),
    );
    let mut args = vec![KernelArg::Buffer(words), zeros(), zeros()];
    run_launch(&k, &mut args).expect("runs");
    let normals = floats(&args[2]).into_iter().step_by(2).collect();
    (floats(&args[1]), normals)
}

fn reference_uniform(word: u32) -> f64 {
    f64::from(word / 256) / 16_777_216.0
}

fn reference_normal(pair: usize) -> f64 {
    let u0 = reference_uniform(WORDS[2 * pair]);
    let u1 = reference_uniform(WORDS[2 * pair + 1]);
    (-2.0 * (1.0 - u0).ln()).sqrt() * (std::f64::consts::TAU * u1).cos()
}

fn close(got: f32, want: f64) -> bool {
    (f64::from(got) - want).abs() <= 1e-5 * want.abs().max(1.0)
}

#[test]
fn the_uniforms_are_bit_exact_and_below_one() {
    let (got, _) = run(Mutant::None);
    for (g, word) in got.iter().zip(WORDS) {
        assert_eq!(f64::from(*g), reference_uniform(word), "{word:#x}");
        assert!((0.0..1.0).contains(g), "{word:#x}");
    }
}

#[test]
fn the_normals_match_box_muller() {
    let (_, got) = run(Mutant::None);
    for (i, g) in got.iter().enumerate() {
        assert!(close(*g, reference_normal(i)), "pair {i}: {g}");
    }
}

#[test]
fn each_mutant_fails_by_value() {
    let (shifted, _) = run(Mutant::ShiftSeven);
    assert_ne!(f64::from(shifted[2]), reference_uniform(WORDS[2]));
    let (_, sine) = run(Mutant::SineForCosine);
    assert!((1..N).any(|i| !close(sine[i], reference_normal(i))));
}
