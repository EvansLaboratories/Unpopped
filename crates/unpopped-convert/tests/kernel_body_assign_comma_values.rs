// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Assignment and the comma operator as values** (`unpopped_convert`), run by `unpopped`'s launch oracle.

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
fn an_assignment_has_the_stored_value() {
    check(&[
        ("int x = 0; int y = (x = 5) + 1; out[0] = y * 10 + x;", 65),
        ("int x = 3; int y = (x += 4); out[0] = y * 10 + x;", 77),
        (
            "unsigned char c = 0; int y = (c = 300); out[0] = y * 1000 + c;",
            44_044,
        ),
        (
            "int a[4] = {3, 2, 1, 0}; int i = 0; int x = 0; int s = 0; while ((x = a[i++]) != 0) s += x; out[0] = s * 10 + i;",
            64,
        ),
        (
            "int x = 0; int* p = &x; int y = (x = 9); out[0] = y * 10 + *p;",
            99,
        ),
        ("bool b = false; int y = (b = 7); out[0] = y * 10 + b;", 11),
    ]);
}

#[test]
fn a_guarded_assignment_runs_only_when_reached() {
    check(&[
        (
            "int x = 0; bool t = false; bool r = t && (x = 1) == 1; out[0] = x + 10 * r;",
            0,
        ),
        (
            "int x = 0; int y = in[0] > 1.0f ? (x = 4) : 2; out[0] = y * 10 + x;",
            20,
        ),
    ]);
}

#[test]
fn a_comma_runs_its_left_side_first() {
    check(&[
        (
            "int i = 0; int c = 0; while (i++, i < 4) c++; out[0] = c * 10 + i;",
            34,
        ),
        ("int i = 0, j = 10; i++, j--; out[0] = i * 100 + j;", 109),
        (
            "int s = 0; int j = 9; for (int i = 0; i < 3; i++, j--) s += j; out[0] = s * 10 + j;",
            246,
        ),
        (
            "int c = 0; int i = 0; for (; i < 3; c += i, i++) {} out[0] = c * 10 + i;",
            33,
        ),
    ]);
}

#[test]
fn a_parenthesised_effect_is_a_statement() {
    check(&[("int x = 1; (x = 5); (x++); out[0] = x;", 6)]);
}

#[test]
fn what_has_no_one_value_declines() {
    declines(&[
        "int a[2] = {0, 0}; int i = 0; int y = (a[i++] = 3); out[0] = y;",
        "int x = 1; int y = (x + 1, 2); out[0] = y;",
    ]);
}
