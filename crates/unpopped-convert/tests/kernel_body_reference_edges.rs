// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Edges of local references** (`kernel_body/references.rs`, U19): a reference declared with a value is refused, a reference
//! to a loop counter is refused unless it is `const`, a `const bool&` binds a normalised copy, and a `__shared__` reference
//! declines. Run by `unpopped`'s launch oracle.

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
        &format!("void k(int* out, const float* in) {{ {body} }}"),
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
fn a_const_bool_reference_binds_a_normalised_copy() {
    check(&[
        ("const bool& b = 5; out[0] = b * 10 + b;", 11),
        ("const bool& b = in[0] > 0.25f; out[0] = b * 10 + b;", 11),
        ("const bool& b = in[0] > 2.0f; out[0] = b * 10 + b;", 0),
    ]);
}

#[test]
fn a_const_reference_to_a_counter_reads_it_and_a_plain_one_declines() {
    check(&[(
        "int s = 0; for (int i = 0; i < 3; i++) { const int& c = i; s += c * 10; } out[0] = s;",
        30,
    )]);
    for body in [
        "for (int i = 0; i < 3; i++) { int& r = i; out[0] = r; }",
        "int s = 0; for (int i = 0; i < 3; ++i) { int& r = i; s += r; } out[0] = s;",
    ] {
        assert!(run(body).is_err(), "{body}");
    }
}

#[test]
fn a_reference_declared_with_a_value_declines() {
    for body in [
        "int a = 1; int& r = a, v = 2; out[0] = r + v;",
        "int a = 1; int v = 2, &r = a; out[0] = r + v;",
        "__shared__ int s[2]; int& r = s[0]; out[0] = r;",
    ] {
        assert!(run(body).is_err(), "{body}");
    }
}
