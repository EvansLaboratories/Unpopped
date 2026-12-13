// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Macros that are a floating literal** (`unpopped_convert`): replaced where they are used, so `#undef` and redefinition work
//! as in C. Every expected value is what MSVC (`/std:c++17`) printed for the same code (ROADMAP U19).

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
            "#define HALF 0.5f\n#define EPS 1e-6f\n#define NEG -1.5f\n#define PAR (2.5f)\n#define TWICE_HALF(x) ((x) * HALF)\nvoid k(int* out, const float* in) {{\n{body}\n}}"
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
fn a_floating_literal_macro_is_replaced_where_it_is_used() {
    check(&[
        ("out[0] = HALF * 10;", 5),
        ("out[0] = (EPS > 0.0f) + (EPS < 0.001f) * 10;", 11),
        ("float x = 2.0f; out[0] = (int)((x-NEG) * 10.0f);", 35),
        (
            "out[0] = (int)(-NEG * 10.0f) + (int)(PAR * 100.0f) * 100;",
            25015,
        ),
        ("out[0] = (int)TWICE_HALF(9.0f);", 4),
        ("#ifdef HALF\nout[0] = 3;\n#endif", 3),
        (
            "float a = HALF;\n#undef HALF\n#define HALF 0.25f\nout[0] = (int)(a * 100.0f) + (int)(HALF * 10000.0f);",
            2550,
        ),
        ("#undef EPS\nint EPS = 4;\nout[0] = EPS;", 4),
    ]);
}
