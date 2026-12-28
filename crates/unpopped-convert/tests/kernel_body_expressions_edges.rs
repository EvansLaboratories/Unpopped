// SPDX-License-Identifier: MIT OR Apache-2.0
//! Expression edges (U19): null checks, decided `&&`/`||`, promotions, remainders and braced scalars. Oracle runs.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, LiftContext, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(src: &str) -> Result<KernelFn, KernelLiftError> {
    let ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    lift_kernel_in(&C, src, "k", &ctx)
}

/// The first `count` elements of `out` after `body` runs; all start at 9.
fn run(body: &str, count: i64) -> Vec<f64> {
    let src = format!("void k(float* out) {{ {body} }}");
    let k = lift(&src).unwrap_or_else(|e| panic!("{src}: {e:?}"));
    let start = vec![9.0; count as usize];
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[count], &start))];
    run_launch(&k, &mut args).unwrap_or_else(|e| panic!("{src}: {e:?}"));
    match &args[0] {
        KernelArg::Buffer(b) => b.to_f64_vec(),
        other => panic!("not a buffer: {other:?}"),
    }
}

fn declines(body: &str, words: &str) {
    let src = format!("void k(float* out) {{ {body} }}");
    let message = lift(&src).expect_err(&src).to_string();
    assert!(message.contains(words), "{src}: {message}");
}

#[test]
fn a_macro_past_int_keeps_its_value() {
    let src = "#define BIG 5000000000\n\
        void k(float* out) { long long x = BIG; out[0] = x / 1000000000; }";
    let k = lift(src).unwrap_or_else(|e| panic!("{e:?}"));
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[9.0]))];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(b) = &args[0] else {
        panic!("not a buffer")
    };
    assert_eq!(b.to_f64_vec(), [5.0]);
}

#[test]
fn a_present_pointer_compared_with_null_is_a_c_int() {
    let body = "float* p = out; int a = p == nullptr; int b = NULL != p; int c = nullptr == p; \
        int d = p != NULL; out[0] = a; out[1] = b; out[2] = c; out[3] = d;";
    assert_eq!(run(body, 4), [0.0, 1.0, 0.0, 1.0]);
}

#[test]
fn an_integer_compared_with_null_is_not_a_pointer_check() {
    declines("int n = 0; out[0] = n != NULL;", "`null` expression");
}

#[test]
fn a_decided_left_operand_never_reads_the_right() {
    let body = "int a = 0 && out[100]; int b = 1 || out[100]; out[0] = a; out[1] = b;";
    assert_eq!(run(body, 2), [0.0, 1.0]);
}

#[test]
fn a_remainder_by_zero_is_zero_and_floats_have_none() {
    assert_eq!(run("int z = 0; out[0] = 7 % z;", 1), [0.0]);
    declines("float f = 2.0f; out[0] = f % 2.0f;", "floating-point");
}

#[test]
fn an_integer_meets_a_float_as_a_float() {
    let body = "int i = 3; out[0] = i * 0.5f; out[1] = 0.5f * i;";
    assert_eq!(run(body, 2), [1.5, 1.5]);
}

#[test]
fn unary_plus_and_minus_promote_a_narrow_operand() {
    let body = "unsigned char c = 200; auto x = +c; x += 100; out[0] = x; \
        unsigned char d = 1; out[1] = -d;";
    assert_eq!(run(body, 2), [300.0, -1.0]);
}

#[test]
fn a_wide_unsigned_complement_sets_every_bit() {
    let body = "unsigned long long x = 0; out[0] = (~x) >> 40;";
    assert_eq!(run(body, 1), [16_777_215.0]);
}

#[test]
fn only_the_arm_taken_reads_memory() {
    let body = "out[1] = 4.0f; int t = 0; out[0] = t ? 1.0f : out[1]; \
        int u = 1; out[2] = u ? 2.0f : out[100];";
    assert_eq!(run(body, 3), [4.0, 4.0, 2.0]);
}

#[test]
fn braces_hold_one_value_and_a_comment_is_not_one() {
    assert_eq!(run("out[0] = float{ /* two */ 2.0f };", 1), [2.0]);
    declines("out[0] = int{{1}};", "compound_literal_expression");
}
