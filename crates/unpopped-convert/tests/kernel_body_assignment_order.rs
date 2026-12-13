// SPDX-License-Identifier: MIT OR Apache-2.0
//! **C++17 evaluation order of an assignment** (`unpopped_convert`): the right side is evaluated before the left, so an index
//! with a side effect is read by neither too early nor too late. The expected values are what a C++17 compiler prints.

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
            "struct S {{ int n; int a[2]; }};\nvoid k(int* out, const float* in) {{ {body} }}"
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
fn the_right_side_is_evaluated_first() {
    check(&[
        (
            "int a[4] = {0}; int i = 1; a[i++] = i; out[0] = a[1] * 100 + a[2] * 10 + i;",
            102,
        ),
        (
            "int a[4] = {0}; int i = 1; a[i] = i++; out[0] = a[1] * 100 + a[2] * 10 + i;",
            12,
        ),
        (
            "int a[4] = {0}; int i = 1; a[i++] += i; out[0] = a[1] * 100 + a[2] * 10 + i;",
            102,
        ),
        (
            "int a[4] = {0}; int i = 1; a[i] = (i = 3); out[0] = a[1] * 100 + a[3] * 10 + i;",
            33,
        ),
        (
            "int a[4] = {0}; int i = 1; a[i++] = i++; out[0] = a[1] * 1000 + a[2] * 100 + i;",
            103,
        ),
        (
            "int a[4] = {0}; int i = 0; a[++i] = i + 10; out[0] = a[1] * 100 + i;",
            1001,
        ),
        (
            "int a[4] = {0}; int b[1] = {0}; a[b[0]] = ++b[0]; out[0] = a[1] * 10 + a[0];",
            10,
        ),
        (
            "int a[4] = {0}; int i = 0; auto f = [&]() -> int { i++; return 7; }; a[i] = f(); out[0] = a[1] * 10 + a[0];",
            70,
        ),
    ]);
}

#[test]
fn a_member_of_a_target_with_a_side_effect_declines() {
    declines(&["int2 d[4]; int i = 0; d[i++].x = i; out[0] = i;"]);
}

#[test]
fn a_shift_evaluates_its_left_operand_first() {
    check(&[
        ("int i = 1; int y = i << i++; out[0] = y * 10 + i;", 22),
        ("int i = 8; int y = i >> (i = 1); out[0] = y * 10 + i;", 41),
    ]);
}
