// SPDX-License-Identifier: MIT OR Apache-2.0
//! The bit complement `~x` in C's promoted type, and a constant integer cast evaluated at its own width, also in a loop the walker
//! unrolls. Oracle runs.

use unpopped::exec::LaunchShape;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, LiftContext, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn run(body: &str, outn: usize) -> Vec<f64> {
    let src = format!("void k(int* out, int n) {{ {body} }}");
    let ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    let k = lift_kernel_in(&C, &src, "k", &ctx).expect("lifts");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_i32(&[outn as i64], &vec![0; outn])),
        KernelArg::Int(5),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

#[test]
fn the_complement_is_taken_in_the_promoted_type() {
    let got = run(
        "unsigned u = (unsigned)n; unsigned long long w = (unsigned long long)n; short s = (short)n;          out[0] = ~n; out[1] = (int)(~u >> 28); out[2] = (int)(~w >> 60); out[3] = ~s; out[4] = (int)(~0u >> 30);",
        5,
    );
    assert_eq!(got, vec![-6.0, 15.0, 15.0, -6.0, 3.0]);
}

#[test]
fn a_constant_cast_folds_at_its_own_width() {
    let got = run(
        "int a = 0; for (int i = (unsigned char)257; i < 8; i <<= 1) { a += i; } out[0] = a;          int b = 0; for (int j = (int)(~(unsigned long long)0 >> 62); j > 0; j >>= 1) { b += j; } out[1] = b;",
        2,
    );
    assert_eq!(got, vec![7.0, 4.0]);
}
