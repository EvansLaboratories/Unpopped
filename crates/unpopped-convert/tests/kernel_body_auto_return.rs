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
        "{helpers}"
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
        // a comparison, a call and a local are not certain from the parameters
        ("auto f(int x) { return x < 2; }", "out[0] = f(1);"),
        ("auto f(int x) { int y = x; return y; }", "out[0] = f(1);"),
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
