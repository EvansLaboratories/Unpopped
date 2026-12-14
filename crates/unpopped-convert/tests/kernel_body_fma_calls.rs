// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`fmaf` and `fma`** (`unpopped_convert`): one rounding, in `float` or `double` as C++'s overloads choose. Every expected value
//! is what MSVC (`/std:c++17`) printed for the same statements (ROADMAP U19).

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
fn a_fused_multiply_add_rounds_once() {
    check(&[
        ("float f = 3.0f; out[0] = (int)fmaf(f, 2.0f, 1.0f);", 7),
        (
            "float a = 1.0f + 1.0f / 4096.0f; float b = 1.0f + 1.0f / 2048.0f; out[0] = (int)(fmaf(a, a, -b) * 16777216.0f);",
            1,
        ),
        (
            "float a = 1.0f + 1.0f / 4096.0f; float b = 1.0f + 1.0f / 2048.0f; out[0] = (int)(fma(a, a, -b) * 16777216.0f);",
            1,
        ),
        (
            "int i = 3; float f = 0.5f; out[0] = (int)(fmaf(i, f, i) * 10.0f);",
            45,
        ),
        ("double d = (double)7; out[0] = (int)fma(d, d, d);", 56),
    ]);
}
