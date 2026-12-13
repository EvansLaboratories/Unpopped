// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`++`/`--` on integers narrower than `int`, narrow loop counters, and `sizeof` of a value.** C steps a narrow operand in
//! `int` and converts back; `sizeof` does not evaluate its operand. Run by `unpopped`'s launch oracle.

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

fn declines(bodies: &[&str]) {
    for body in bodies {
        assert!(
            matches!(run(body), Err(KernelLiftError::NotYetLifted { .. })),
            "{body}"
        );
    }
}

#[test]
fn a_narrow_increment_wraps_at_its_own_width() {
    check(&[
        ("unsigned char c = 255; c++; out[0] = c;", 0),
        ("short c = 32767; ++c; out[0] = c;", -32768),
        (
            "signed char c = -128; int d = c--; out[0] = d * 1000 + c;",
            -127_873,
        ),
        ("unsigned short c = 0; int d = --c; out[0] = d;", 65_535),
    ]);
}

#[test]
fn a_narrow_loop_counter_steps_as_c_does() {
    check(&[
        (
            "int c = 0; for (uint8_t i = 0; i < 3; i++) c += i; out[0] = c;",
            3,
        ),
        (
            "int c = 0; for (short i = 3; i > 0; --i) c += i; out[0] = c;",
            6,
        ),
        (
            "int c = 0; for (uint8_t i = 250; i != 4; i++) c += 1; out[0] = c;",
            10,
        ),
        (
            "int c = 0; for (signed char i = -128; i < -125; ++i) c += i; out[0] = c;",
            -381,
        ),
        (
            "int c = 0; for (uint8_t i = 0; i < 200; i += 100) c += i; out[0] = c;",
            100,
        ),
        // the bound reads memory, so this is not a constant loop
        (
            "int c = 0; for (uint8_t i = 0; i < (int)(in[1] + 2); i++) c += i; out[0] = c;",
            3,
        ),
        (
            "int c = 0; for (short i = 0; i < (int)(in[1] + 4); i += 2) { if (i == 2) continue; c += i; } out[0] = c;",
            4,
        ),
    ]);
}

#[test]
fn sizeof_a_value_is_the_size_of_its_c_type() {
    check(&[
        ("bool b = true; out[0] = sizeof(b) + 10 * sizeof b;", 11),
        ("float4 v; out[0] = sizeof(v);", 16),
        ("int a[4]; out[0] = sizeof(a) / sizeof(a[0]);", 4),
        (
            "short a[2][3]; out[0] = sizeof(a) * 1000 + sizeof(a[1][0]);",
            12_002,
        ),
        ("float4 d[4]; out[0] = sizeof(d[0]);", 16),
        (
            "const float* p = in; out[0] = sizeof(*p) + 10 * sizeof(p[1]) + 100 * sizeof(in[0]);",
            444,
        ),
    ]);
}

#[test]
fn a_size_the_walker_cannot_be_sure_of_declines() {
    declines(&[
        // a row of a two-dimensional array
        "short a[2][3]; out[0] = sizeof(a[1]);",
        // an array of vectors is held as a pointer, so a pointer's own name has no certain size
        "float4 d[4]; out[0] = sizeof(d);",
        "const float* p = in; out[0] = sizeof(p);",
        // C++ types an expression differently from the walker (`a < b` is `bool`)
        "out[0] = sizeof(1.0f + 1);",
        // C++17 has no `++` on a `bool`
        "bool b = false; b++; out[0] = b;",
    ]);
}
