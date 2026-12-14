// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Half-precision bits** (`unpopped_convert`): CUDA's `__ushort_as_half` family and a two-byte `memcpy`. The expected values
//! are the IEEE binary16 and bfloat16 encodings of the numbers named (`0x3C00` is `1.0`, `0x3F80` is `1.0` in bfloat16), and
//! little-endian byte order (ROADMAP U19).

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
fn bits_move_between_half_types_and_integers() {
    check(&[
        (
            "__half h = __ushort_as_half((unsigned short)0x4000); out[0] = (int)(__half2float(h) * 10.0f);",
            20,
        ),
        (
            "unsigned short u = __half_as_ushort(__float2half(1.0f)); out[0] = u;",
            15360,
        ),
        (
            "short s = __half_as_short(__float2half(-2.0f)); out[0] = s;",
            -16384,
        ),
        (
            "__half h = __short_as_half((short)-16384); out[0] = (int)__half2float(h);",
            -2,
        ),
        (
            "out[0] = __bfloat16_as_ushort(__float2bfloat16(1.0f));",
            16256,
        ),
        (
            "out[0] = (int)__bfloat162float(__ushort_as_bfloat16((unsigned short)0xC000));",
            -2,
        ),
    ]);
}

#[test]
fn a_two_byte_memcpy_reads_little_endian() {
    check(&[
        (
            "unsigned short src[1] = {0x4200}; __half h; memcpy(&h, src, sizeof(h)); out[0] = (int)__half2float(h);",
            3,
        ),
        (
            "unsigned char b[3] = {9, 0x34, 0x12}; unsigned short v = 0; memcpy(&v, b + 1, 2); out[0] = v;",
            4660,
        ),
        (
            "unsigned char b[2] = {0xff, 0xff}; short v = 0; memcpy(&v, b, sizeof(v)); out[0] = v;",
            -1,
        ),
    ]);
}
