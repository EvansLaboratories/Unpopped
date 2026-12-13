// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`++` and `--` on floating targets** (`unpopped_convert`): a local, an array element, a vector lane. Every expected value is
//! what MSVC (`/std:c++17`) printed for the same statements (ROADMAP U19).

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
fn a_floating_target_steps_by_one() {
    check(&[
        ("float f = 2.0f; f++; out[0] = (int)(f * 10.0f);", 30),
        (
            "float f = 2.5f; float g = f++; out[0] = (int)(g * 10.0f) * 1000 + (int)(f * 10.0f);",
            25035,
        ),
        (
            "float f = 2.5f; float g = --f; out[0] = (int)(g * 10.0f) * 1000 + (int)(f * 10.0f);",
            15015,
        ),
        ("float f = 16777216.0f; f++; out[0] = (int)f - 16777216;", 0),
        (
            "float a[2] = {1.5f, 3.0f}; a[0]++; a[1]--; out[0] = (int)(a[0] * 10.0f) * 1000 + (int)(a[1] * 10.0f);",
            25020,
        ),
        (
            "float a[2] = {1.5f, 3.0f}; int i = 0; float g = a[i++]++; out[0] = (int)(g * 10.0f) * 1000 + (int)(a[0] * 10.0f) * 10 + i;",
            15251,
        ),
        (
            "int2 v = make_int2(1, 2); v.x++; out[0] = v.x * 10 + v.y;",
            22,
        ),
    ]);
}
