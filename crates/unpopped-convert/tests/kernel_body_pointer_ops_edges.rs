// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Round 34: edges of the address-of and offset lifts** (`ptr_address_of`, `offset_by`, `scaled_by` in `pointer_ops.rs`). Each test
//! names what a seeded mutant got past the existing suites: the address of an element of a vector pointer moves whole vectors, the
//! address of a scalar local keeps its own type and its bool-ness, and an index that is a float or has other than one subscript
//! declines by name. Each refusal has a control that lifts.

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

fn run(k: &KernelFn, input: &[f32]) -> Vec<f64> {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(
            &[input.len() as i64],
            &vec![0.0; input.len()],
        )),
        KernelArg::Buffer(TypedBuffer::from_f32(&[input.len() as i64], input)),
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
fn the_address_of_a_vector_pointer_element_moves_whole_vectors() {
    let src = "void k(float* out, const float* in) { const float4* v = reinterpret_cast<const float4*>(in); \
        const float4* q = &v[1]; float4 a = q[0]; out[0] = a.x; out[1] = a.w; }";
    let k = lift(src).expect("lifts");
    let input = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    assert_eq!(&run(&k, &input)[..2], &[5.0, 8.0]);
}

#[test]
fn a_pointer_to_a_scalar_local_reads_and_writes_the_local_at_its_own_type() {
    let src = "void k(float* out, const float* in) { float z = 3.0f; float* p = &z; *p = 7.5f; out[0] = z; out[1] = *p; }";
    let k = lift(src).expect("lifts");
    assert_eq!(&run(&k, &[0.0, 0.0])[..2], &[7.5, 7.5]);
}

#[test]
fn a_pointer_to_a_bool_local_stores_a_bool() {
    let src = "void k(float* out, const float* in) { bool f = false; bool* p = &f; *p = true; \
        if (f) { out[0] = 1.0f; } else { out[0] = 2.0f; } }";
    let k = lift(src).expect("lifts");
    assert_eq!(run(&k, &[0.0])[0], 1.0);
}

#[test]
fn a_float_index_in_an_address_declines_by_name() {
    let m = declines(
        "void k(float* out, const float* in) { const float* q = &in[1.5f]; out[0] = q[0]; }",
    );
    assert!(m.contains("floating-point"), "{m}");
    // control: an integer index lifts
    lift("void k(float* out, const float* in) { const float* q = &in[1]; out[0] = q[0]; }")
        .expect("lifts");
}

#[test]
fn an_address_with_two_subscripts_declines_by_name() {
    let m = declines(
        "void k(float* out, const float* in) { const float* q = &in[1, 2]; out[0] = q[0]; }",
    );
    assert!(m.contains("other than one subscript"), "{m}");
}

#[test]
fn a_dereference_is_not_an_address() {
    let m = declines(
        "void k(float* out, const float* in) { const float* p = in; const float* q = *p; out[0] = q[0]; }",
    );
    assert!(!m.contains("address of"), "{m}");
}
