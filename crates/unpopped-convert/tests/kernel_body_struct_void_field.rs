// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A `void*` field of a by-value struct kernel parameter** is an untyped byte pointer, as a `void*` kernel parameter is: the
//! launch binds it to a named byte buffer and a byte offset (`KernelArg::Ptr`), and the kernel reads it through a cast. Oracle values
//! with a 2-byte and a sub-byte element; what the launch may not bind is refused by name.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};
use unpopped_vocab::ElementKind;

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(src: &str) -> Result<KernelFn, KernelLiftError> {
    lift_kernel_launched(&C, src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn bytes(data: &[u8]) -> TypedBuffer {
    TypedBuffer::new(
        ElementKind::U8,
        vec![i64::try_from(data.len()).unwrap()],
        vec![1],
        data.to_vec(),
    )
}

fn run(k: &KernelFn, field: KernelArg, data: &[u8]) -> Result<f64, KernelTrap> {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
        KernelArg::Buffer(bytes(data)),
        KernelArg::Struct(vec![field, KernelArg::Int(3)]),
    ];
    run_launch(k, &mut args)?;
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    Ok(o.to_f64_vec()[0])
}

#[test]
fn a_void_field_read_as_a_4_byte_element() {
    let k = lift(
        "struct S { const void* src; int n; };\n\
         void k(float* out, const unsigned char* data, S s) { const float* f = (const float*)s.src; out[0] = f[1] + (float)s.n; }",
    )
    .expect("lifts");
    let mut d = Vec::new();
    for v in [10.0f32, 20.0, 30.0, 40.0] {
        d.extend_from_slice(&v.to_le_bytes());
    }
    assert_eq!(run(&k, KernelArg::Ptr(1, 0), &d).expect("runs"), 23.0);
    assert_eq!(
        run(&k, KernelArg::Ptr(1, 8), &d).expect("runs"),
        43.0,
        "byte offset 8"
    );
}

const HEAD: &str =
    "struct S { const void* src; int n; };\nvoid k(float* out, const unsigned char* data, S s) { ";

fn data() -> Vec<u8> {
    (0u8..16).collect()
}

#[test]
fn a_void_field_read_as_a_2_byte_element() {
    let k = lift(&format!(
        "{HEAD}const unsigned short* h = (const unsigned short*)s.src; out[0] = (float)h[3] + (float)s.n; }}"
    ))
    .expect("lifts");
    // bytes 6 and 7 are 6 and 7: 0x0706 = 1798
    assert_eq!(
        run(&k, KernelArg::Ptr(1, 0), &data()).expect("runs"),
        1801.0
    );
    // the field names byte 2, so element 3 is bytes 8 and 9: 0x0908 = 2312
    assert_eq!(
        run(&k, KernelArg::Ptr(1, 2), &data()).expect("runs"),
        2315.0
    );
}

#[test]
fn a_nibble_of_a_wider_read_is_the_sub_byte_case() {
    let k = lift(&format!(
        "{HEAD}const unsigned int* w = (const unsigned int*)s.src; unsigned int v = w[1]; out[0] = (float)((v >> 12) & 15u); }}"
    ))
    .expect("lifts");
    // byte 5 is 0xA5, so word 1 is 0x0706A504 and bits 12..16 are that byte's high nibble, 0xA
    let mut d = data();
    d[5] = 0xA5;
    assert_eq!(run(&k, KernelArg::Ptr(1, 0), &d).expect("runs"), 10.0);
}

#[test]
fn a_misaligned_read_is_a_trap_not_a_rounded_offset() {
    let k = lift(&format!(
        "{HEAD}const unsigned int* w = (const unsigned int*)s.src; out[0] = (float)w[0]; }}"
    ))
    .expect("lifts");
    // control: byte 4 is a multiple of 4
    assert!(run(&k, KernelArg::Ptr(1, 4), &data()).is_ok());
    let r = run(&k, KernelArg::Ptr(1, 2), &data());
    assert!(r.is_err(), "a 4-byte read at byte 2 is misaligned: {r:?}");
}

#[test]
fn a_read_past_the_buffer_is_a_trap() {
    let k = lift(&format!(
        "{HEAD}const unsigned int* w = (const unsigned int*)s.src; out[0] = (float)w[4]; }}"
    ))
    .expect("lifts");
    assert!(
        run(&k, KernelArg::Ptr(1, 0), &data()).is_err(),
        "bytes 16..20 of 16"
    );
}

#[test]
fn a_store_through_the_cast_is_refused() {
    let r = lift(
        "struct S { void* dst; int n; };\nvoid k(float* out, unsigned char* data, S s) { float* f = (float*)s.dst; f[0] = 1.0f; out[0] = 0.0f; }",
    );
    assert!(
        r.is_err(),
        "a store through a byte pointer cast lifted: {r:?}"
    );
}
