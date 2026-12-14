// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Deducing a template type from each element type** (`unpopped_convert`): a name or an element of any integer width. Every
//! value is what MSVC (`/std:c++17`) printed for the same statements (ROADMAP U19).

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
template <typename T> T key(T v) { return v; }\n\
template <typename T> int width(T v) { return sizeof(T); }\n\
";

fn run(body: &str) -> Result<i32, KernelLiftError> {
    let kernel = lift_kernel_in(
        &C,
        &format!("{HELPERS}void k(int* out, const float* in) {{ {body} }}"),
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
fn a_type_parameter_is_deduced_from_any_element_type() {
    check(&[
        (
            "int8_t x[1] = {7}; out[0] = (int)key(x[0]) * 100 + width(x[0]);",
            701,
        ),
        (
            "uint8_t x[1] = {7}; out[0] = (int)key(x[0]) * 100 + width(x[0]);",
            701,
        ),
        (
            "short x[1] = {7}; out[0] = (int)key(x[0]) * 100 + width(x[0]);",
            702,
        ),
        (
            "uint16_t x[1] = {7}; out[0] = (int)key(x[0]) * 100 + width(x[0]);",
            702,
        ),
        (
            "int64_t x[1] = {7}; out[0] = (int)key(x[0]) * 100 + width(x[0]);",
            708,
        ),
        (
            "uint64_t x[1] = {7}; out[0] = (int)key(x[0]) * 100 + width(x[0]);",
            708,
        ),
        (
            "long long x[1] = {7}; out[0] = (int)key(x[0]) * 100 + width(x[0]);",
            708,
        ),
        ("int8_t a = -3; out[0] = (int)key(a);", -3),
        (
            "uint8_t a = 200, b = 100; out[0] = (int)key(a) + (int)key(b);",
            300,
        ),
        (
            "int64_t a = 5000000000LL; out[0] = (int)(key(a) / 1000000);",
            5000,
        ),
    ]);
}
