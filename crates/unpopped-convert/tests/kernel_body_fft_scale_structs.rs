// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`scale_inplace_c32_kernel` and `scale_inplace_c64_kernel` of the Baracuda FFT header through the pointer-to-struct path**
//! (kernel text kept as it is, one launch thread): `Complex32 v = y[i]; v.x *= scale; v.y *= scale; y[i] = v;` over a caller-stated
//! layout. The `double` case is the one the float-only tests of `kernel_body_struct_pointer_param.rs` did not cover. Values by hand.

use unpopped::exec::LaunchShape;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{FieldLayout, Frontend, LiftContext, StructLayout, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

const SRC: &str = "struct Complex32 { float x; float y; };\n\
struct Complex64 { double x; double y; };\n\
void k32(Complex32* y, long long numel, float scale) {\n\
    long long tid = 0;\n    long long step = 1;\n\
    for (long long i = tid; i < numel; i += step) {\n\
        Complex32 v = y[i];\n        v.x *= scale;\n        v.y *= scale;\n        y[i] = v;\n    }\n}\n\
void k64(Complex64* y, long long numel, double scale) {\n\
    long long tid = 0;\n    long long step = 1;\n\
    for (long long i = tid; i < numel; i += step) {\n\
        Complex64 v = y[i];\n        v.x *= scale;\n        v.y *= scale;\n        y[i] = v;\n    }\n}";

fn layout(w: u32, ty: &str) -> StructLayout {
    StructLayout::new(
        2 * w,
        vec![
            FieldLayout::new("x", 0, ty, 1),
            FieldLayout::new("y", w, ty, 1),
        ],
    )
}

fn run(name: &str, sname: &str, l: StructLayout, data: Vec<u8>, scale: f64) -> Vec<u8> {
    let ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])).with_struct_layout(sname, l);
    let k = lift_kernel_in(&C, SRC, name, &ctx).expect("lifts");
    let n = (data.len() / (2 * if sname == "Complex32" { 4 } else { 8 })) as i128;
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_u8(&[data.len() as i64], &data)),
        KernelArg::Int(n),
        KernelArg::Float(scale),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.bytes.clone()
}

#[test]
fn a_single_precision_complex_buffer_is_scaled_in_place() {
    let data: Vec<u8> = [1.0f32, -2.0, 3.0, 4.0, 0.5, 8.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let got = run("k32", "Complex32", layout(4, "float"), data, 0.25);
    let want: Vec<u8> = [0.25f32, -0.5, 0.75, 1.0, 0.125, 2.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(got, want);
}

#[test]
fn a_double_precision_complex_buffer_is_scaled_in_place() {
    let data: Vec<u8> = [1.5f64, -2.0, 3.0, 0.25]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let got = run("k64", "Complex64", layout(8, "double"), data, 2.0);
    let want: Vec<u8> = [3.0f64, -4.0, 6.0, 0.5]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(got, want);
}
