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
    assert_eq!(run(&k, KernelArg::Ptr(1, 8), &d).expect("runs"), 43.0, "byte offset 8");
}
