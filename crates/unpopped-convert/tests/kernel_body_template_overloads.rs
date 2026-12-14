// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A function template beside plain overloads** (`unpopped_convert`): an exact plain overload is called first, else the
//! template that takes the arguments with no conversion. Every expected value is what MSVC (`/std:c++17`) printed for the same
//! statements (ROADMAP U19).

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
const HELPERS: &str = "\
template <typename T> int pick(T v) { return (int)(v * 2); }\n\
int pick(float v) { return (int)(v * 2) + 100; }\n\
template <typename T> T key(T v) { return v; }\n\
float key(double v) { return (float)v + 1.0f; }\n\
template <class A, class B> int both(A a, B b) { return (int)a * 10 + (int)b; }\n\
int both(int a, int b) { return a * 100 + b; }\n\
template <class T> int same(T a, T b) { return (int)(a + b); }\n\
int same(float a, int b) { return (int)a + b + 1000; }\n\
";

fn run(body: &str) -> Result<i32, KernelLiftError> {
    let kernel = lift_kernel_in(
        &C,
        &format!(
            "{HELPERS}\n\
             void k(int* out, const float* in) {{ {body} }}"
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
fn an_exact_plain_overload_beats_the_template_and_the_template_beats_a_conversion() {
    check(&[
        ("int a = 3; out[0] = pick(a);", 6),
        ("float a = 3.0f; out[0] = pick(a);", 106),
        ("out[0] = pick(3) * 1000 + pick(1.5f);", 6103),
        (
            "float x[2] = {1.5f, 2.5f}; int i = 0; out[0] = (int)(key(x[i + 1]) * 10.0f);",
            25,
        ),
        (
            "int a = 1; float b = 2.0f; out[0] = both(a, b) * 1000 + both(a, a);",
            12101,
        ),
        (
            "float a = 1.0f; int b = 2; out[0] = same(a, b) * 10 + same(a, a);",
            10032,
        ),
    ]);
}
