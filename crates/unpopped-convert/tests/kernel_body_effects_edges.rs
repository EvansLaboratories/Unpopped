// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Edges of `kernel_body/effects.rs`** (`unpopped_convert`), run by `unpopped`'s launch oracle: what counts as a write
//! (`may_write`), an assignment's stored value on an alias, and a call run for its effect inside a comma.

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

/// The `int` that `body` leaves in `out[0]`, with `pre` (helper functions) ahead of the kernel.
fn run(pre: &str, body: &str) -> Result<i32, KernelLiftError> {
    let kernel = lift_kernel_in(
        &C,
        &format!("{pre}\nvoid k(int* out, const float* in) {{ {body} }}"),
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

fn check(pre: &str, cases: &[(&str, i32)]) {
    for (body, want) in cases {
        assert_eq!(
            run(pre, body).unwrap_or_else(|e| panic!("{body}: {e:?}")),
            *want,
            "{body}"
        );
    }
}

/// A shift takes its left operand before a right operand that writes: `1 << (writes)` is 1 shifted, never the written value.
#[test]
fn a_shift_takes_its_left_value_before_a_write_on_the_right() {
    check(
        "",
        &[
            ("int i = 1; out[0] = i << (i = 2);", 4),
            ("int i = 1; out[0] = i << (i++);", 2),
            ("int i = 1; out[0] = i << ((i = 2) + 0);", 4),
            ("int i = 1; out[0] = i << (0 + (i++));", 2),
        ],
    );
}

#[test]
fn a_shift_over_a_read_only_right_is_unchanged() {
    check(
        "",
        &[
            ("int i = 1; out[0] = i << (i + 1);", 4),
            ("int i = 1; out[0] = i << static_cast<int>(i + 1);", 4),
        ],
    );
}

#[test]
fn a_shift_takes_its_left_value_before_a_call_that_writes() {
    check(
        "int bump(int& r) { r += 1; return r; }",
        &[("int i = 1; out[0] = i << bump(i);", 4)],
    );
}

#[test]
fn a_call_in_a_comma_runs_for_its_effect() {
    check(
        "void inc(int& r) { r += 5; }",
        &[
            ("int x = 1; int y = (inc(x), x); out[0] = y;", 6),
            ("int x = 1; inc(x), inc(x); out[0] = x;", 11),
        ],
    );
}

#[test]
fn an_assignment_through_a_reference_alias_has_the_stored_value() {
    check(
        "",
        &[
            (
                "int x = 0; int& r = x; int y = (r = 5); out[0] = y * 10 + x;",
                55,
            ),
            (
                "int x = 2; int& r = x; int y = (r += 3); out[0] = y * 10 + x;",
                55,
            ),
        ],
    );
}

#[test]
fn a_vector_target_is_not_a_named_scalar() {
    for body in [
        "int a[2] = {0, 0}; int y = (a = 3); out[0] = y;",
        "int a[1] = {0}; int y = (a = 3); out[0] = y;",
    ] {
        assert!(run("", body).is_err(), "{body}");
    }
}

#[test]
fn a_shift_takes_its_left_value_before_a_method_or_template_call_that_writes() {
    check(
        "struct S { int add(int& r) { r += 1; return r; } };",
        &[("S s; int i = 1; out[0] = i << s.add(i);", 4)],
    );
    check(
        "template <typename T> T inc(T& r) { r += 1; return r; }",
        &[("int i = 1; out[0] = i << inc<int>(i);", 4)],
    );
}

#[test]
fn an_assignment_through_an_element_alias_has_the_stored_value() {
    check(
        "",
        &[("int& r = out[0]; int y = (r = 5); out[0] = y * 10 + r;", 55)],
    );
}
