// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Kernels the converter lifts from C (U19 walls #796 to #807), run by the serial C emitter and by the interpreter.**
//! The converter's own tests run the interpreter against hand-computed values; here the same source forms must also
//! lower, compile and leave the same bytes in every buffer: a vector local from `auto`, a helper returning a vector,
//! a braced scalar, a vector kernel parameter, a local array of structs and a keyword cast to a deduced template.

#[path = "../../unpopped-cpu-c/tests/support/cc.rs"]
mod cc;
#[allow(dead_code, reason = "shared helpers: each test file uses a subset")]
#[path = "../../unpopped-cpu-c/tests/support/kernel_run.rs"]
mod kernel_run;
#[allow(dead_code, reason = "shared helpers: each test file uses a subset")]
#[path = "../../unpopped-cpu-c/tests/support/launch_run.rs"]
mod launch_run;

use unpopped::backend::Backend;
use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped_convert::{Frontend, lift_kernel_launched};
use unpopped_cpu_c::CpuC;

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(src: &str) -> KernelFn {
    lift_kernel_launched(&C, src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1])).expect("lifts")
}

fn floats(n: usize) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::from_f32(&[n as i64], &vec![0.0; n]))
}

#[test]
fn an_auto_vector_local_agrees() {
    let k = lift(
        "void k(const float2 c0, const float2 beta, float* out) {
            auto c = c0;
            auto x = c;
            c.x = c.x * beta.x - c.y * beta.y;
            c.y = c.y * beta.x + x.x * beta.y;
            auto m = make_float2(x.y, x.x);
            out[0] = m.x; out[1] = m.y; out[2] = x.x; out[3] = c.x; out[4] = c.y;
        }",
    );
    let args = vec![
        KernelArg::Struct(vec![KernelArg::Float(3.0), KernelArg::Float(5.0)]),
        KernelArg::Struct(vec![KernelArg::Float(2.0), KernelArg::Float(1.0)]),
        floats(5),
    ];
    launch_run::agree_launch("auto_vector", &k, args);
}

/// A vector element of a pointer parameter (`c_ptr[1]`) lifts, but as a byte-offset access, which this emitter declines
/// by name (the C ABI carries no storage length to bound it). The control is the same kernel on a vector parameter.
#[test]
fn a_vector_element_of_a_pointer_is_declined_by_name() {
    let k = lift("void k(float2* c_ptr, float* out) { auto c = c_ptr[1]; out[0] = c.x; }");
    let err = CpuC.lower_kernel(&k).expect_err("a raw access is declined");
    assert!(format!("{err:?}").contains("Place::Raw"), "{err:?}");
}

#[test]
fn a_helper_returning_a_vector_agrees() {
    let k = lift(
        "static cuFloatComplex mul(cuFloatComplex a, cuFloatComplex b) { return cuCmulf(a, b); }
         void k(float* out, const float* in) {
            cuFloatComplex a = make_cuFloatComplex(in[0], in[1]);
            cuFloatComplex b = make_cuFloatComplex(in[2], in[3]);
            a = mul(b, a);
            cuFloatComplex v = (cuFloatComplex)a;
            out[0] = v.x; out[1] = v.y;
        }",
    );
    let args = vec![
        floats(2),
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[2.0, 3.0, 5.0, 7.0])),
    ];
    launch_run::agree_launch("helper_vector", &k, args);
}

#[test]
fn a_braced_scalar_agrees() {
    let k = lift(
        "using Acc = int;
         void k(float* out, const float* in) {
            out[0] = uint8_t{1};
            out[1] = (in[0] > 0.0f) ? uint8_t{1} : uint8_t{0};
            out[2] = float{};
            out[3] = float{in[1]};
            out[4] = (float)Acc{3};
         }",
    );
    let args = vec![
        floats(5),
        KernelArg::Buffer(TypedBuffer::from_f32(&[2], &[7.9, -2.5])),
    ];
    launch_run::agree_launch("braced_scalar", &k, args);
}

#[test]
fn a_vector_kernel_parameter_agrees() {
    let k = lift(
        "void k(float* out, float2 v, int2 n) {
            out[0] = v.x + (float)n.y;
            v.y = v.y * 2.0f;
            out[1] = v.y - (float)n.x;
        }",
    );
    let args = vec![
        floats(2),
        KernelArg::Struct(vec![KernelArg::Float(1.5), KernelArg::Float(4.0)]),
        KernelArg::Struct(vec![KernelArg::Int(3), KernelArg::Int(9)]),
    ];
    launch_run::agree_launch("vector_param", &k, args);
}

#[test]
fn a_local_array_of_structs_agrees() {
    let k = lift(
        "struct Axis { int start[3]; float w; int n; };
         void fill(int j, Axis& a) { for (int p = 0; p < 3; ++p) { a.start[p] = j + p; } a.w = j * 0.5f; a.n = j; }
         int last(const Axis& a) { return a.start[2] + a.n; }
         void k(float* out, const int* in) {
            Axis a[4];
            for (int d = 0; d < 4; ++d) { fill(in[d], a[d]); }
            a[1].n += 10; a[1].n++; a[2].start[in[0]] = 40; a[3].w *= 2.0f;
            out[0] = a[1].w; out[1] = (float)a[1].n; out[2] = (float)a[2].start[1]; out[3] = (float)a[2].start[2];
            out[4] = a[3].w; out[5] = (float)last(a[0]);
         }",
    );
    let args = vec![
        floats(6),
        KernelArg::Buffer(TypedBuffer::from_i32(&[4], &[1, 5, 7, 9])),
    ];
    launch_run::agree_launch("struct_array", &k, args);
}
