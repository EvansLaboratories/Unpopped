// SPDX-License-Identifier: MIT OR Apache-2.0
//! Edges of the constant-loop unroller (round 72): the trip limit, updates by subtraction and decrement, the type an update
//! is done in, narrow counters, and the loops it must leave alone. The visit order is read back as digits.

use unpopped::exec::LaunchShape;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

/// `out[0]` after `for (head) { body }` starting from `a` = 0, or the decline.
fn run(head: &str, body: &str) -> Result<f64, KernelLiftError> {
    let src =
        format!("void k(float* out) {{ float a = 0.0f; for ({head}) {{ {body} }} out[0] = a; }}");
    let k = lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))?;
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0]))];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    Ok(o.to_f64_vec()[0])
}

const DIGITS: &str = "a = a * 10.0f + (float)s;";

fn digits(head: &str) -> f64 {
    run(head, DIGITS).unwrap_or_else(|e| panic!("{head}: {e}"))
}

fn declines(head: &str) -> String {
    match run(head, DIGITS) {
        Err(e) => e.to_string(),
        Ok(v) => panic!("{head} ran, giving {v}"),
    }
}

#[test]
fn a_loop_of_sixty_four_trips_unrolls_and_one_more_declines() {
    let count = "a = a + 1.0f;";
    let ran = run("int s = 0; s != 64; ++s", count).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(ran, 64.0);
    let why = run("int s = 0; s != 65; ++s", count)
        .expect_err("65 trips")
        .to_string();
    assert!(why.contains("more than 64 trips"), "{why}");
}

#[test]
fn decrements_and_subtractions_step_the_counter() {
    assert_eq!(digits("int s = 3; s != 0; --s"), 321.0);
    assert_eq!(digits("int s = 1; s != 4; ++s"), 123.0);
    assert_eq!(digits("int s = 4; s != 0; s -= 2"), 42.0);
}

#[test]
fn an_update_is_done_in_the_common_type_and_a_shift_in_the_counters() {
    // `-1` is the largest unsigned, so one division reaches zero
    assert_eq!(digits("unsigned s = 16; s != 0; s /= -1"), 16.0);
    // the count's type does not make the shift unsigned
    assert_eq!(digits("int s = -8; s != -1; s >>= 1u"), -842.0);
}

#[test]
fn a_narrow_counter_unrolls() {
    assert_eq!(digits("short s = 1; s < 8; s <<= 1"), 124.0);
}

#[test]
fn an_update_that_cannot_be_done_declines() {
    declines("int s = 8; s > 0; s /= 0");
    declines("int s = 1; s < 8; s <<= -1");
    let why = declines("unsigned char s = 1; s < 300; s <<= 1");
    assert!(why.contains("outside the range"), "{why}");
}

#[test]
fn a_condition_the_unroller_does_not_model_is_not_run_as_no_trips() {
    for (head, want) in [
        ("int s = 1; s == 1; s <<= 1", 1.0),
        ("int t = 100, s = 1; t < 8; s <<= 1", 0.0),
    ] {
        if let Ok(got) = run(head, DIGITS) {
            assert_eq!(got, want, "{head}");
        }
    }
}
