// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Arrays sized by their initialiser** (`unpopped_convert`): `T a[] = {..}` in a function or at file scope, and the
//! `sizeof(a) / sizeof(a[0])` count. Every expected value is what MSVC (`/std:c++17`) printed for the same code (ROADMAP U19).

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
            "const int ARR[] = {{4, 5, 6}}; \
             static constexpr unsigned char BYTES[] = {{250, 5, 10}}; \
             const int COUNT = sizeof(ARR) / sizeof(ARR[0]);\nvoid k(int* out, const float* in) {{ {body} }}"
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
fn an_array_is_as_long_as_its_brace_list() {
    check(&[
        ("out[0] = BYTES[0] + BYTES[2];", 260),
        ("int a[] = {1, 2, 3, 4}; out[0] = a[0] * 10 + a[3];", 14),
        (
            "int a[] = {1, 2, 3, 4}; out[0] = sizeof(a) / sizeof(a[0]);",
            4,
        ),
        (
            "int a[] = {1, 2, 3, 4}; out[0] = sizeof(a) / sizeof(int) + sizeof a;",
            20,
        ),
        ("int a[5] = {1}; out[0] = sizeof(a) + a[4];", 20),
        (
            "int s = 0; int a[] = {3, 1, 2,}; for (int i = 0; i < sizeof(a) / sizeof(a[0]); i++) s = s * 10 + a[i]; out[0] = s;",
            312,
        ),
        ("out[0] = COUNT * 10 + ARR[2];", 36),
        ("out[0] = sizeof(ARR) / sizeof(ARR[0]);", 3),
        (
            "int n = 7; int a[] = {n, n++, n}; out[0] = a[0] * 100 + a[1] * 10 + a[2];",
            778,
        ),
    ]);
}
