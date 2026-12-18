// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A template type deduced from a scalar argument** (`unpopped_convert`), run by `unpopped`'s launch oracle.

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

/// The `int` that `body` leaves in `out[0]`, or why it did not lift. `in` holds `{0.5, 1.0}`.
fn run(body: &str) -> Result<i32, KernelLiftError> {
    let kernel = lift_kernel_in(
        &C,
        &format!(
            "template<class T> T inc(T x) {{ return x + 1; }} template<class T> int size_of(T x) {{ return sizeof(x); }} template<class T> T add(const T& x, T y) {{ return x + y; }} template<class T> void bump(T& x) {{ x += 2; }}\nvoid k(int* out, const float* in) {{ {body} }}"
        ),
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

fn check(cases: &[(&str, i32)]) {
    for (body, want) in cases {
        assert_eq!(
            run(body).unwrap_or_else(|e| panic!("{body}: {e:?}")),
            *want,
            "{body}"
        );
    }
}

fn declines(bodies: &[&str]) {
    for body in bodies {
        assert!(
            matches!(run(body), Err(KernelLiftError::NotYetLifted { .. })),
            "{body}"
        );
    }
}

#[test]
fn a_type_is_deduced_from_a_name_or_a_literal() {
    check(&[
        ("out[0] = inc(2);", 3),
        ("int y = 4; out[0] = inc(y);", 5),
        ("float f = 1.5f; out[0] = inc(f) * 10;", 25),
        ("out[0] = size_of(1.0f) * 10 + size_of(1u);", 44),
        ("int y = 2; out[0] = add(y, 3);", 5),
        ("int y = 2; bump(y); out[0] = y;", 4),
        ("short s = 1; out[0] = inc(s);", 2),
        // the return converts back to `short`, which wraps as MSVC does
        ("short s = 32767; out[0] = inc(s);", -32768),
    ]);
}

#[test]
fn a_bool_is_deduced_from_a_literal_or_a_bool_name() {
    check(&[
        ("out[0] = size_of(true) * 10 + size_of(1);", 14),
        ("bool b = true; out[0] = inc(b);", 1),
        ("bool b = false; out[0] = inc(b);", 1),
        ("auto b = in[0] > 0.25f; out[0] = size_of(b);", 1),
    ]);
}

#[test]
fn a_computed_argument_of_certain_type_is_deduced() {
    check(&[
        ("int y = 2; out[0] = inc(y + 1);", 4),
        ("int y = 2; out[0] = inc((y * 3) - 1);", 6),
        (
            "float f = 1.5f; out[0] = size_of(f + 1) * 10 + size_of(f * 2.0f);",
            44,
        ),
        ("int y = 7; out[0] = inc(y % 4);", 4),
        ("int y = 2; out[0] = add(y + 1, 3);", 6),
        (
            "float f = 1.5f; double d = f; out[0] = size_of(d + 1) * 10 + size_of(f + d);",
            88,
        ),
        ("float f = 1.5f; double d = f; out[0] = size_of(f * d);", 8),
    ]);
}

#[test]
fn a_computed_argument_of_uncertain_type_declines() {
    declines(&[
        "short s = 1; out[0] = inc(s + s);",
        "bool b = true; out[0] = inc(b + b);",
        "int y = 1; unsigned u = 2u; out[0] = inc(y + u);",
        "float f = 1.5f; out[0] = inc(f % 2);",
        "float f = 1.5f; float g = 2.0f; out[0] = inc(f % g);",
        "bool b = true; float f = 1.5f; out[0] = inc(b + f);",
        "int y = 1; out[0] = inc(y < 2);",
    ]);
}

#[test]
fn conflicting_deductions_decline() {
    declines(&["float f = 1.0f; int y = 1; out[0] = add(f, y);"]);
}
