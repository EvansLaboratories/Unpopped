// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A function declared `auto f(...) -> T`** (`unpopped_convert`), run by `unpopped`'s launch oracle.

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
            "auto half(int x) -> float {{ return x / 2.0f; }} static inline auto inc(int x) -> int {{ return x + 1; }} auto odd(int x) -> bool {{ return x & 1; }} auto put(int* p) -> void {{ *p = 4; }} auto ptr(int* p) -> int* {{ return p; }}\nvoid k(int* out, const float* in) {{ {body} }}"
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
fn a_trailing_return_type_is_the_return_type() {
    check(&[
        ("out[0] = half(5) * 10;", 25),
        ("out[0] = inc(2);", 3),
        ("out[0] = odd(6) * 10 + odd(7);", 1),
        ("put(out);", 4),
    ]);
}

#[test]
fn a_trailing_pointer_return_declines() {
    declines(&["out[0] = *ptr(out);"]);
}
