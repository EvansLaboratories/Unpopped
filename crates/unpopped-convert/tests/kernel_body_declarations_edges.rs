// SPDX-License-Identifier: MIT OR Apache-2.0
//! Edges of local declarations (round 78): storage classes that decline, a `__shared__ bool`, a word address kept in a signed
//! variable, the zero of an uninitialised float in an integer kernel, and brace lists with comments or nothing in them.

use unpopped::exec::{Extent, LaunchShape};
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, LiftContext, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src.replace("__shared__", "volatile  "), None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(src: &str) -> Result<KernelFn, KernelLiftError> {
    let ctx =
        LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])).with_buffer_alignment("out", 8);
    lift_kernel_in(&C, src, "k", &ctx)
}

fn body(body: &str) -> Result<KernelFn, KernelLiftError> {
    lift(&format!("void k(float* out) {{ {body} }}"))
}

fn declines(src: &str, needle: &str) {
    let why = body(src).expect_err(src).to_string();
    assert!(why.contains(needle), "{src}: {why}");
}

fn extents(src: &str) -> Vec<Extent> {
    body(src)
        .unwrap_or_else(|e| panic!("{src}: {e}"))
        .allocs
        .iter()
        .map(|a| a.extent.clone())
        .collect()
}

#[test]
fn an_extern_array_that_is_not_shared_declines() {
    declines("extern float a[4]; out[0] = a[0];", "storage class");
}

#[test]
fn a_shared_array_takes_no_initialiser() {
    declines(
        "__shared__ float a[2] = {1.0f}; out[0] = a[0];",
        "with an initialiser",
    );
}

#[test]
fn a_comment_in_a_brace_list_is_not_an_element() {
    let sized = "float a[2] = {1.0f, /* b */ 2.0f}; out[0] = a[1];";
    assert_eq!(extents(sized), [Extent::Static(2)]);
    let unsized_ = "float a[] = {1.0f, /* b */ 2.0f}; out[0] = a[1];";
    assert_eq!(extents(unsized_), [Extent::Static(2)]);
}

#[test]
fn an_unsized_array_of_nothing_declines() {
    assert!(body("float a[] = {}; out[0] = 1.0f;").is_err());
}

#[test]
fn a_shared_bool_holds_one() {
    let k = body("__shared__ bool b; b = 5; out[0] = (float)b;").expect("lifts");
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0]))];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    assert_eq!(o.to_f64_vec(), [1.0]);
}

#[test]
fn a_word_address_may_be_kept_in_a_signed_variable() {
    let src = "void k(unsigned short* out) { unsigned short* q = out + 3; long long a = (long long)q; \
               unsigned int* w = (unsigned int*)(a & ~uintptr_t(3)); *w = (a & 2) != 0 ? 1u : 7u; }";
    let k = lift(src).expect("lifts");
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_u16(&[4], &[0; 4]))];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    assert_eq!(o.to_f64_vec(), [0.0, 0.0, 1.0, 0.0]);
}

#[test]
fn an_uninitialised_float_in_an_integer_kernel_is_zero() {
    let src = "void k(int* out) { float x; out[0] = (int)x + 3; }";
    let k = lift(src).expect("lifts");
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_i32(&[1], &[0]))];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    assert_eq!(o.to_f64_vec(), [3.0]);
}
