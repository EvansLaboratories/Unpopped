// SPDX-License-Identifier: MIT OR Apache-2.0
//! **C's integer conversions at run time** (`unpopped_convert`), run by `unpopped`'s launch oracle. Every expected value is
//! what MSVC (`/std:c++17`) printed for the same statements (ROADMAP U77).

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
fn integer_conversions_follow_c() {
    check(&[
        (
            "unsigned char k = 255; int c = 0; switch (k) { case -1: c = 1; break; case 255: c = 2; break; } out[0] = c;",
            2,
        ),
        (
            "unsigned k = 4294967295u; int c = 0; switch (k) { case -1: c = 1; break; default: c = 2; } out[0] = c;",
            1,
        ),
        ("short s = 30000; s += 30000; out[0] = s;", -5536),
        (
            "unsigned char a = 200, b = 100; out[0] = (a + b) * 10 + (unsigned char)(a + b);",
            3044,
        ),
        ("int x = -1; unsigned y = 1; out[0] = x < y;", 0),
        ("short x = -1; unsigned short y = 1; out[0] = x < y;", 1),
        (
            "int x = -7; out[0] = (x >> 1) * 100 + x / 2 * 10 + x % 2;",
            -431,
        ),
        ("unsigned x = 0; x--; out[0] = x / 1000000;", 4294),
        (
            "int x = 5; unsigned y = 10; out[0] = (x - y) / 1000000;",
            4294,
        ),
        ("long long x = 1; out[0] = (x << 40) >> 38;", 4),
        ("signed char c = 127; c++; out[0] = c;", -128),
        ("int x = 3; out[0] = -x / 2 + (~x) * 100;", -401),
        ("unsigned char c = 1; out[0] = (c << 9) >> 8;", 2),
        ("int c = 0; bool b = 5; c = b + b; out[0] = c;", 2),
        (
            "float f = 2.9f; int i = f; int j = -f; out[0] = i * 10 + j;",
            18,
        ),
        ("int y = 0 ? 1u : -1; out[0] = y < 0;", 1),
        ("unsigned u = (true ? -1 : 0u); out[0] = u > 5;", 1),
        (
            "int i = 100000; long long p = (long long)i * i; out[0] = p / 10000000;",
            1000,
        ),
    ]);
}
