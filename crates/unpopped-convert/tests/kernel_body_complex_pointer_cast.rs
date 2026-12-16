// SPDX-License-Identifier: MIT OR Apache-2.0
//! A float buffer read and written through a `cuFloatComplex*` / `cuDoubleComplex*` (`reinterpret_cast` and a C cast): the pointer is
//! a pointer to the vector type `float2` / `double2`, so element `i` is the lane pair `(2i, 2i+1)` of the buffer. Census row: four
//! instantiations once declined at "a `reinterpret_cast` to `cuFloatComplex*`"; they lift, and this pins the values.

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

fn run(k: &KernelFn, out: TypedBuffer, input: TypedBuffer) -> Vec<f64> {
    let mut args = vec![KernelArg::Buffer(out), KernelArg::Buffer(input)];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

#[test]
fn a_float_buffer_written_through_a_complex_pointer_holds_the_lane_pairs() {
    for cast in [
        "reinterpret_cast<cuFloatComplex*>(out)",
        "(cuFloatComplex*)out",
    ] {
        let src = format!(
            "void k(float* out, const float* in) {{ cuFloatComplex* Q = {cast}; \
             Q[0] = make_cuFloatComplex(in[0], in[1]); Q[2] = make_cuFloatComplex(in[2], in[3]); }}"
        );
        let k = lift(&src).unwrap_or_else(|e| panic!("{cast}: {e:?}"));
        let r = run(
            &k,
            TypedBuffer::from_f32(&[6], &[9.0; 6]),
            TypedBuffer::from_f32(&[4], &[1.0, 2.0, 3.0, 4.0]),
        );
        // element 0 is lanes 0,1; element 2 is lanes 4,5; the pair between them is untouched
        assert_eq!(r, vec![1.0, 2.0, 9.0, 9.0, 3.0, 4.0], "{cast}");
    }
}

#[test]
fn a_double_buffer_through_a_double_complex_pointer_and_a_const_read() {
    let k = lift(
        "void k(double* out, const double* in) { cuDoubleComplex* Q = reinterpret_cast<cuDoubleComplex*>(out); \
         const cuDoubleComplex* P = reinterpret_cast<const cuDoubleComplex*>(in); Q[1] = P[0]; }",
    )
    .expect("lifts");
    let r = run(
        &k,
        TypedBuffer::from_f64(&[4], &[9.0; 4]),
        TypedBuffer::from_f64(&[2], &[5.5, -6.5]),
    );
    assert_eq!(r, vec![9.0, 9.0, 5.5, -6.5]);
}

#[test]
fn a_read_through_a_const_complex_pointer_gives_the_parts() {
    let k = lift(
        "void k(float* out, const float* in) { const cuFloatComplex* P = reinterpret_cast<const cuFloatComplex*>(in); \
         cuFloatComplex z = P[1]; out[0] = cuCrealf(z); out[1] = cuCimagf(z); }",
    )
    .expect("lifts");
    let r = run(
        &k,
        TypedBuffer::from_f32(&[2], &[0.0; 2]),
        TypedBuffer::from_f32(&[4], &[1.0, 2.0, 3.0, 4.0]),
    );
    assert_eq!(r, vec![3.0, 4.0], "element 1 is lanes 2,3");
}
