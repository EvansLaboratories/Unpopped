// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Loops that are not counted** (`unpopped_convert`): a `for` with an assignment, several names or nothing in any of its three
//! parts, and `continue` in a `do`. Every expected value is what MSVC (`/std:c++17`) printed for the same statements (ROADMAP
//! U19).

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

#[test]
fn a_for_takes_any_header() {
    check(&[
        (
            "int s = 0; for (int i = 16; i > 0; i >>= 1) s += i; out[0] = s;",
            31,
        ),
        (
            "int s = 0; int i; for (i = 0; i < 3; ++i) s += i; out[0] = s * 10 + i;",
            33,
        ),
        (
            "int s = 0; for (unsigned i = 3; i-- > 0;) s = s * 10 + i; out[0] = s;",
            210,
        ),
        (
            "int s = 0; for (int i = 0, j = 5; i < j; ++i, --j) s += j - i; out[0] = s;",
            9,
        ),
        (
            "int i = 0; int s = 0; for (;;) { if (i == 3) break; s = s * 10 + ++i; } out[0] = s;",
            123,
        ),
        (
            "int i = 0; int s = 0; for (; i < 3;) s = s * 10 + ++i; out[0] = s;",
            123,
        ),
        (
            "int s = 0; for (float x = 0.0f; x < 3.0f; x += 0.5f) s++; out[0] = s;",
            6,
        ),
        (
            "int s = 0; int i = 7; for (i = 0; i < 3; i++) { if (i == 1) continue; s = s * 10 + i + 1; } out[0] = s * 10 + i;",
            133,
        ),
        (
            "int s = 0; int i = 100; for (int i = 0, j = 5; i < j; ++i, --j) s += j - i; out[0] = s * 1000 + i;",
            9100,
        ),
        (
            "int s = 0; int i = 0, j = 0; for (i = 0, j = 10; i < j; i += 2, j -= 1) s = s + j - i; out[0] = s * 100 + i * 10 + j;",
            2286,
        ),
        (
            "int a[3] = {1,2,3}; int s = 0; for (int k = a[0]; k <= a[2]; k = k + a[0]) { a[0] = 1; s = s * 10 + k; } out[0] = s;",
            123,
        ),
    ]);
}

#[test]
fn a_continue_in_a_do_reaches_the_test() {
    check(&[
        (
            "int i = 0; int s = 0; do { i++; if (i == 2) continue; s = s * 10 + i; } while (i < 4); out[0] = s;",
            134,
        ),
        (
            "int i = 0; int s = 0; do { i++; if (i == 2) break; s += i; if (i == 1) continue; s += 100; } while (i < 4); out[0] = s;",
            1,
        ),
    ]);
}

#[test]
fn nested_and_switched_loops_leave_the_right_one() {
    check(&[
        (
            "int s = 0; for (int i = 0; i <= 2; i++) { int i2 = i * i; { int i = 100; s += i; } s += i2 + i; } out[0] = s;",
            308,
        ),
        (
            "int s = 0; int x = 2; switch (x) { case 1: s = 1; break; case 2: for (int i = 0; i < 3; i++) { if (i == 1) break; s += 10; } s += 1; break; default: s = 9; } out[0] = s;",
            11,
        ),
        (
            "int s = 0; for (int i = 0; i < 3; i++) { switch (i) { case 0: continue; case 1: s += 5; break; default: s += 7; } s += 100; } out[0] = s;",
            212,
        ),
    ]);
}
