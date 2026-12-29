// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A function declared `auto`** (`unpopped_convert`): its return type is deduced from the `return` statements when every
//! one is certain from the parameters' declared types, run by `unpopped`'s launch oracle.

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
        "{helpers} | {body}"
    );
}

#[test]
fn an_auto_return_is_deduced_from_its_returns() {
    for (helpers, body, want) in [
        (
            "auto twice(int x) { return x * 2; }",
            "out[0] = twice(4);",
            8,
        ),
        (
            "auto half(float x) { return x * 0.5f; }",
            "out[0] = half(5.0f) * 10;",
            25,
        ),
        (
            "auto sum(int a, int b) { return (a + b); }",
            "out[0] = sum(3, 4);",
            7,
        ),
        (
            "auto pick(int x) { if (x > 0) { return x; } return 0 - x; }",
            "out[0] = pick(5) + pick(0 - 3);",
            8,
        ),
        ("auto one() { return 1; }", "out[0] = one() + 2;", 3),
        // a local's declared type is as certain as a parameter's
        (
            "auto f(int x) { float y = x; return y * 0.5f; }",
            "out[0] = f(5) * 10;",
            25,
        ),
        // the range of a block's local ends with the block
        (
            "auto f(float x) { if (x > 0) { int y = 1; x = y; } return x; }",
            "out[0] = f(3.0f) * 10;",
            10,
        ),
        // the deduced type decides the arithmetic: an `int` quotient truncates, a `float` one does not
        (
            "auto q(int a, int b) { return a / b; }",
            "out[0] = q(7, 2) * 10;",
            30,
        ),
        (
            "auto q(float a, int b) { return a / b; }",
            "out[0] = q(7.0f, 2) * 10;",
            35,
        ),
        (
            "template <class T> auto dbl(T x) { return x + x; }",
            "out[0] = dbl(21);",
            42,
        ),
    ] {
        assert_eq!(
            run(helpers, body).unwrap_or_else(|e| panic!("{helpers}: {e:?}")),
            want,
            "{helpers} {body}"
        );
    }
}

#[test]
fn an_auto_return_that_is_not_certain_declines() {
    for (helpers, body) in [
        // returns of different types
        (
            "auto f(int x) { if (x > 0) { return 1; } return 1.0f; }",
            "out[0] = f(1);",
        ),
        // a type narrower than `int`
        ("auto f(short s) { return s; }", "out[0] = f(1);"),
        // a comparison, a call and an `auto` local are not certain
        ("auto f(int x) { return x < 2; }", "out[0] = f(1);"),
        ("auto f(int x) { auto y = x; return y; }", "out[0] = f(1);"),
        (
            "int g(int x) { return x; } auto f(int x) { return g(x); }",
            "out[0] = f(1);",
        ),
        // a `return` with no value
        ("auto f(int x) { return; }", "out[0] = 1; f(1);"),
    ] {
        declines(helpers, body);
    }
}

/// A lambda with no `-> T`: the type comes from its parameters, its own locals and what it captured by reference.
#[test]
fn a_lambdas_return_is_deduced_from_parameters_locals_and_captures() {
    for (body, want) in [
        (
            "int d = 8; auto f = [&](int i) { int row = i / d; return d * row + (i % d) ^ row; }; out[0] = f(27);",
            24,
        ),
        ("auto f = [](int i) { return i * 2; }; out[0] = f(21);", 42),
        (
            "int s = 5; auto f = [&]() { return s; }; s = 7; out[0] = f();",
            7,
        ),
        (
            "int s = 1; auto f = [&]() { float s = 2.5f; return s + s; }; out[0] = f();",
            5,
        ),
        (
            "auto f = [](unsigned a) { return a << 3; }; out[0] = f(2u);",
            16,
        ),
    ] {
        assert_eq!(run("", body).expect(body), want, "{body}");
    }
}

#[test]
fn a_lambda_whose_return_type_is_not_certain_declines() {
    for body in [
        "auto f = [&](int i) { if (i) return 1; return 2.0f; }; out[0] = f(0);",
        "auto f = [&](int i) { return in[i]; }; out[0] = f(0);",
        "int s = 1; auto f = [&]() { auto s = in[0]; return s; }; out[0] = f();",
        "int s = 1; auto f = [&](auto s) { return s; }; out[0] = f(2.5f);",
        "int s = 1; auto f = [&](int i) { if (i) { float s = 2.5f; return s; } return s; }; out[0] = f(1);",
    ] {
        let got = run("", body);
        assert!(
            matches!(got, Err(KernelLiftError::NotYetLifted { .. })),
            "{body}: {got:?}"
        );
    }
}
