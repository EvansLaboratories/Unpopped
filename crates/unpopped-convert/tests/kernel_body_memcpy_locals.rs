// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`memcpy` between two scalar locals** (`unpopped_convert`): the bits of one read as the other's type. The integer and float
//! values are what MSVC (`/std:c++17`) printed for the same statements; the half ones are the IEEE binary16 encodings of the
//! numbers named (ROADMAP U19).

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
fn bits_move_from_one_local_to_another() {
    check(&[
        (
            "float f = 1.0f; unsigned u = 0; memcpy(&u, &f, sizeof(f)); out[0] = (int)(u >> 16);",
            16256,
        ),
        (
            "unsigned u = 0x40000000u; float f = 0.0f; memcpy(&f, &u, sizeof(u)); out[0] = (int)(f * 10.0f);",
            20,
        ),
        (
            "float f = -2.0f; int i = 0; memcpy(&i, &f, 4); out[0] = i >> 20;",
            -1024,
        ),
        (
            "unsigned short u = 0xffff; short s = 0; memcpy(&s, &u, sizeof(s)); out[0] = s;",
            -1,
        ),
        (
            "short s = -2; unsigned short u = 0; memcpy(&u, &s, sizeof(u)); out[0] = u;",
            65534,
        ),
        (
            "int a = -1; unsigned b = 0; memcpy(&b, &a, sizeof(a)); out[0] = (int)(b >> 28);",
            15,
        ),
        (
            "double d = (double)1; unsigned long long q = 0; memcpy(&q, &d, sizeof(d)); out[0] = (int)(q >> 52);",
            1023,
        ),
        (
            "__half h = __float2half(1.0f); uint16_t bits; memcpy(&bits, &h, sizeof(h)); out[0] = bits;",
            15360,
        ),
        (
            "uint16_t bits = 0x4000; __half h; memcpy(&h, &bits, sizeof(bits)); out[0] = (int)__half2float(h);",
            2,
        ),
    ]);
}

#[test]
fn a_size_that_is_neither_local_s_declines() {
    assert!(run("float f = 1.0f; unsigned u = 0; memcpy(&u, &f, 2); out[0] = u;").is_err());
}

#[test]
fn a_local_whose_address_is_taken_can_be_written_and_read() {
    // `&h` elsewhere puts `h` in memory; `sizeof h` without parentheses is its size. 0x3c00 is 1.0 in binary16.
    check(&[
        (
            "unsigned short u = 0x4000; __half h; memcpy(&h, &u, sizeof h); out[0] = (int)(__half2float(h) * 10.0f);",
            20,
        ),
        (
            "float f = 1.0f; unsigned u = 0; memcpy(&f, &u, sizeof f); unsigned v = 0x40400000u; memcpy(&f, &v, sizeof(f)); memcpy(&u, &f, sizeof u); out[0] = (int)(u >> 16);",
            0x4040,
        ),
    ]);
}
