// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`++`/`--` on an element, a member, a lane or a scalar kept in memory** (`unpopped_convert`), run by `unpopped`'s launch
//! oracle. The target is named once, so an index with its own side effect runs once.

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
fn an_element_increment_yields_the_old_or_new_value() {
    check(&[
        (
            "int a[2] = {5, 9}; a[0]++; ++a[1]; out[0] = a[0] * 100 + a[1];",
            610,
        ),
        (
            "int a[1] = {5}; int x = a[0]++; int y = ++a[0]; int z = a[0]--; out[0] = x * 1000 + y * 100 + z * 10 + a[0];",
            5776,
        ),
        (
            "out[0] = 7; out[0]++; int old = out[0]--; out[0] += old * 10;",
            87,
        ),
        (
            "int a[2] = {1, 2}; int i = 0; a[i++]++; out[0] = i * 100 + a[0] * 10 + a[1];",
            122,
        ),
        ("int a[2][2]; a[1][0] = 3; a[1][0]++; out[0] = a[1][0];", 4),
        (
            "int a[2] = {1, 2}; int* p = a; (*p)++; ++*(p + 1); p[1]++; out[0] = a[0] * 10 + a[1];",
            24,
        ),
        (
            "int x = 4; int* p = &x; x++; int old = x++; out[0] = old * 100 + *p;",
            506,
        ),
    ]);
}

#[test]
fn a_narrow_element_wraps_at_its_own_width() {
    check(&[
        ("uint8_t a[1] = {255}; a[0]++; out[0] = a[0];", 0),
        ("short a[1] = {32767}; int x = ++a[0]; out[0] = x;", -32768),
        (
            "signed char a[1] = {-128}; int x = a[0]--; out[0] = x * 1000 + a[0];",
            -127_873,
        ),
    ]);
}

#[test]
fn a_member_and_a_lane_step_like_a_local() {
    check(&[
        (
            "S s; s.n = 3; s.n++; int x = s.n--; s.a[1]++; out[0] = x * 100 + s.n * 10 + s.a[1];",
            431,
        ),
        (
            "int2 v = make_int2(1, 2); v.x++; int y = ++v.y; out[0] = v.x * 100 + v.y * 10 + y;",
            233,
        ),
        (
            "int2 d[1]; d[0].x = 4; int o = d[0].x++; out[0] = o * 10 + d[0].x;",
            45,
        ),
    ]);
}

#[test]
fn an_increment_in_a_guarded_operand_runs_only_when_reached() {
    check(&[
        (
            "int a[1] = {0}; bool t = false; bool r = t && a[0]++ == 0; out[0] = a[0] + 10 * r;",
            0,
        ),
        (
            "int a[1] = {0}; int x = in[0] > 1.0f ? a[0]++ : 7; out[0] = x * 10 + a[0];",
            70,
        ),
        (
            "int a[1] = {0}; int c = 0; while (a[0]++ < 3) c++; out[0] = c * 10 + a[0];",
            34,
        ),
        (
            "int a[1] = {0}; for (int i = 0; i < 3; a[0]++) { i++; } out[0] = a[0];",
            3,
        ),
    ]);
}

#[test]
fn a_loop_bound_that_the_body_steps_declines() {
    // a counted `For` reads its bound once, C reads it again: none of these may lift as one
    declines(&[
        "int a[1] = {3}; int c = 0; for (int i = 0; i < a[0]; i++) { a[0]--; c++; } out[0] = c;",
        "S s; s.n = 3; int c = 0; for (int i = 0; i < s.n; i++) { s.n--; c++; } out[0] = c;",
        "int2 v = make_int2(3, 0); int c = 0; for (int i = 0; i < v.x; i++) { v.x--; c++; } out[0] = c;",
    ]);
}

#[test]
fn what_cannot_be_stepped_declines() {
    declines(&[
        "float a[1]; a[0]++; out[0] = 0;",
        "bool a[1]; a[0]++; out[0] = 0;",
        "int2 d[1]; d[0]++; out[0] = 0;",
        "int* ps[1]; ps[0] = out; ps[0]++; out[0] = 0;",
        "S s; s++; out[0] = 0;",
    ]);
}
