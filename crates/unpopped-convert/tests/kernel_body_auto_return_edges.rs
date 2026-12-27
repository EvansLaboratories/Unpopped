// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Edges of `auto` return deduction** (`kernel_body/auto_return.rs`, U77): every integer width the deduction names, mixed
//! operands, a nameless parameter, a comment in a `return`, a lambda's own returns and a bare `return;` among others.

use unpopped::exec::LaunchShape;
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

/// The `int` that `body` leaves in `out[0]` with `helpers` defined first, or why it did not lift.
fn run(helpers: &str, body: &str) -> Result<i32, KernelLiftError> {
    let kernel = lift_kernel_in(
        &C,
        &format!("{helpers}\nvoid k(int* out, const float* in) {{ {body} }}"),
        "k",
        &LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])),
    )?;
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_i32(&[1], &[0])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[2], &[0.5, 1.0])),
    ];
    run_launch(&kernel, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    Ok(o.to_f64_vec()[0] as i32)
}

fn declines(helpers: &str, body: &str) {
    assert!(
        matches!(
            run(helpers, body),
            Err(KernelLiftError::NotYetLifted { .. })
        ),
        "{helpers}"
    );
}

fn check(cases: &[(&str, &str, i32)]) {
    for (helpers, body, want) in cases {
        assert_eq!(
            run(helpers, body).unwrap_or_else(|e| panic!("{helpers}: {e:?}")),
            *want,
            "{helpers} {body}"
        );
    }
}

#[test]
fn every_integer_width_is_a_deduced_return_type() {
    check(&[
        (
            "auto f(unsigned u) { return u / 2u; }",
            "out[0] = f(4294967294u);",
            2147483647,
        ),
        (
            "auto f(long long x) { return x * x; }",
            "out[0] = f(65536ll) / 1000000;",
            4294,
        ),
        (
            "auto f(unsigned long long x) { return x * x; }",
            "out[0] = f(65536ull) / 1000000;",
            4294,
        ),
        ("auto f(int x) { return x / 2; }", "out[0] = f(5);", 2),
        (
            "auto f(float x) { return x / 2.0f; }",
            "out[0] = f(5.0f) * 10;",
            25,
        ),
    ]);
}

#[test]
fn mixed_operands_take_the_arithmetic_type() {
    check(&[
        (
            "auto f(int a, float b) { return a * b; }",
            "out[0] = f(3, 0.5f) * 10;",
            15,
        ),
        (
            "auto f(float a, int b) { return a * b; }",
            "out[0] = f(0.5f, 3) * 10;",
            15,
        ),
        (
            "auto f(int a, int b) { return (a + b) / 2; }",
            "out[0] = f(3, 4);",
            3,
        ),
    ]);
}

#[test]
fn a_nameless_parameter_and_a_commented_return_are_read() {
    check(&[
        (
            "auto f(int, int y) { return y * 2; }",
            "out[0] = f(1, 4);",
            8,
        ),
        (
            "auto f(int x) { return x * 2; /* done */ }",
            "out[0] = f(4);",
            8,
        ),
    ]);
}

#[test]
fn a_lambda_inside_has_its_own_return_type() {
    check(&[(
        "auto f(int x) { auto g = [](float v) -> float { return v * 0.5f; }; return x * 2; }",
        "out[0] = f(4);",
        8,
    )]);
}

#[test]
fn a_bare_return_among_valued_ones_declines() {
    declines(
        "auto f(int x) { if (x > 0) { return; } return x; }",
        "out[0] = 1; f(1);",
    );
    declines(
        "auto f(int x) { if (x > 0) { return x; } return; }",
        "out[0] = 1; f(1);",
    );
}

#[test]
fn a_comment_in_place_of_the_value_is_no_value() {
    let e = run(
        "auto f(int x) { return /* the value */ x * 2; }",
        "out[0] = f(4);",
    )
    .expect_err("declines");
    assert!(format!("{e:?}").contains("carries no value"), "{e:?}");
}
