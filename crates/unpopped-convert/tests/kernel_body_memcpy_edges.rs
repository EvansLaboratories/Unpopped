// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Round 35: edges of the `memcpy` scalar lift** (`memcpy.rs`). Each test names what a seeded mutant of the lift got past the
//! existing suites: the other two spellings of the callee, the argument count, the 1-byte size, a 2-byte integer and a 2-byte float, a
//! destination that is a parameter, a pair of different widths, and a destination that is not `&x`. Each refusal has a control that
//! lifts. Oracle runs against Rust references on the bit patterns.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(src: &str) -> Result<KernelFn, KernelLiftError> {
    lift_kernel_launched(&C, src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

/// `short` at 0 is -32768, at 2 is -2; `half` at 4 is 1.0 (0x3C00); the rest are small counting bytes.
const BYTES: [u8; 12] = [0x00, 0x80, 0xFE, 0xFF, 0x00, 0x3C, 1, 2, 3, 4, 5, 6];

fn run(k: &KernelFn, n: usize) -> Vec<f64> {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[n as i64], &vec![0.0; n])),
        KernelArg::Buffer(TypedBuffer::from_u8(&[12], &BYTES)),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    o.to_f64_vec()
}

fn declines(src: &str) -> String {
    match lift(src) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("{src}: lifted"),
    }
}

#[test]
fn the_std_and_builtin_spellings_of_memcpy_lift_like_the_plain_one() {
    for callee in ["memcpy", "std::memcpy", "__builtin_memcpy"] {
        let src = format!(
            "void k(float* out, const unsigned char* in) {{ unsigned int q; {callee}(&q, in + 6, sizeof(q)); out[0] = (float)q; }}"
        );
        let k = lift(&src).unwrap_or_else(|e| panic!("{callee}: {e}"));
        let want = u32::from_le_bytes([BYTES[6], BYTES[7], BYTES[8], BYTES[9]]);
        assert_eq!(run(&k, 1), vec![f64::from(want as f32)], "{callee}");
    }
}

#[test]
fn a_memcpy_with_a_fourth_argument_or_of_one_byte_declines() {
    let m = declines(
        "void k(float* out, const unsigned char* in) { unsigned int q; memcpy(&q, in, sizeof(q), 0); out[0] = (float)q; }",
    );
    assert!(m.contains("three arguments"), "{m}");
    let m = declines(
        "void k(float* out, const unsigned char* in) { unsigned char b; memcpy(&b, in, 1); out[0] = (float)b; }",
    );
    assert!(m.contains("2, 4 and 8"), "{m}");
}

#[test]
fn a_two_byte_integer_is_the_low_half_with_its_own_sign_and_a_two_byte_float_keeps_its_bits() {
    let k = lift(
        "void k(float* out, const unsigned char* in) { short s; memcpy(&s, in, sizeof(s)); out[0] = (float)s; \
         unsigned short u; memcpy(&u, in, sizeof(u)); out[1] = (float)u; \
         short t; memcpy(&t, in + 2, sizeof(t)); out[2] = (float)t; \
         half h; memcpy(&h, in + 4, sizeof(h)); out[3] = __half2float(h); }",
    )
    .expect("lifts");
    assert_eq!(run(&k, 4), vec![-32768.0, 32768.0, -2.0, 1.0]);
}

#[test]
fn a_parameter_and_a_pair_of_different_widths_decline() {
    let m = declines(
        "void k(float* out, const unsigned char* in, int n) { memcpy(&n, in, sizeof(n)); out[0] = (float)n; }",
    );
    assert!(m.contains("parameter or counter"), "{m}");
    let m = declines(
        "void k(float* out, const unsigned char* in, int n) { int z = 1; memcpy(&n, &z, sizeof(z)); out[0] = (float)n; }",
    );
    assert!(!m.is_empty());
    let m = declines(
        "void k(float* out, const unsigned char* in) { int i = 7; double d = 0.0; memcpy(&d, &i, 4); out[0] = (float)d; }",
    );
    assert!(!m.is_empty());
    // control: two locals of one width lift
    lift("void k(float* out, const unsigned char* in) { int i = 7; unsigned int u; memcpy(&u, &i, 4); out[0] = (float)u; }")
        .expect("lifts");
}

#[test]
fn a_destination_that_is_not_the_address_of_a_scalar_declines_by_name() {
    for dst in ["*p", "&a[0]", "p"] {
        let src = format!(
            "void k(float* out, const unsigned char* in) {{ int a[2]; int* p = a; memcpy({dst}, in, 4); out[0] = 0.0f; }}"
        );
        let m = declines(&src);
        assert!(m.contains("destination is not"), "{dst}: {m}");
    }
}

#[test]
fn a_float_typed_source_pointer_is_read_a_byte_at_a_time() {
    let k = lift(
        "void k(float* out, const unsigned char* in) { const float* fp = reinterpret_cast<const float*>(in); \
         unsigned int q; memcpy(&q, fp + 1, sizeof(q)); out[0] = (float)q; }",
    )
    .expect("lifts");
    let want = u32::from_le_bytes([BYTES[4], BYTES[5], BYTES[6], BYTES[7]]);
    assert_eq!(run(&k, 1), vec![f64::from(want as f32)]);
}
