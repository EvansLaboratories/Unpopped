// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Local references** (`unpopped_convert`), run by `unpopped`'s launch oracle.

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
fn a_reference_is_its_referent() {
    check(&[
        ("int y = 1; int& r = y; r = 4; out[0] = y;", 4),
        ("int y = 1; int& r = y; y = 7; out[0] = r;", 7),
        ("int y = 1; auto& r = y; r++; out[0] = y * 10 + r;", 22),
        (
            "int a[2] = {1, 2}; int& r = a[1]; r += 4; r++; out[0] = a[1] * 10 + r;",
            77,
        ),
        (
            "int a[2] = {1, 2}; int i = 0; int& r = a[i++]; a[0] = 9; out[0] = r * 10 + i;",
            91,
        ),
        ("S s; s.n = 3; int& r = s.n; r++; out[0] = s.n;", 4),
        ("int x = 2; int* p = &x; int& r = x; r = 5; out[0] = *p;", 5),
        ("out[0] = 3; auto& o = out[0]; o *= 5;", 15),
    ]);
}

#[test]
fn a_const_reference_sees_later_writes_or_holds_a_temporary() {
    check(&[
        ("int y = 1; const int& r = y; y = 6; out[0] = r;", 6),
        ("const int& r = 3; out[0] = r;", 3),
        ("float f = 2.5f; const int& r = f; f = 9.0f; out[0] = r;", 2),
    ]);
}

#[test]
fn a_loop_bound_reached_through_a_reference_is_seen() {
    declines(&[
        "int n = 3; int& r = n; for (int i = 0; i < n; i++) { r--; } out[0] = n;",
        "int n = 3; int& r = n; for (int i = 0; i < r; i++) { n--; } out[0] = n;",
    ]);
}

#[test]
fn a_reference_with_no_referent_of_its_type_declines() {
    declines(&[
        "float f = 1.0f; int& r = f; out[0] = r;",
        "int y = 1; int& r = y + 1; out[0] = r;",
        "int y = 1; int& r = y, z = 2; out[0] = r + z;",
    ]);
}
