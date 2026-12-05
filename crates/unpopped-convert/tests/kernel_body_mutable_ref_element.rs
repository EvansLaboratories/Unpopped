// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`T&` bound to a memory element** (U19): reads and writes through the name are loads and stores of the element, at the
//! index the call saw. Oracle runs against hand-computed values.

use unpopped::exec::LaunchShape;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, LiftContext, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn run(src: &str) -> Vec<f64> {
    let k = lift_kernel_in(
        &C,
        src,
        "k",
        &LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])),
    )
    .expect("lifts and passes the checker");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[9.0; 4])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[1.5, -2.0, 4.0, 8.0])),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

#[test]
fn a_store_through_the_reference_writes_the_element_chosen_at_the_call() {
    let src = "void f(float& r, int& i) { i = 3; r = 5.0f; r += 2.0f; }\n\
        void k(float* out, const float* in) { int i = 1; f(out[i], i); out[0] = i; }";
    assert_eq!(run(src), vec![3.0, 7.0, 9.0, 9.0]);
}

#[test]
fn an_increment_and_a_forwarded_reference_reach_the_element() {
    let src = "void g(int& r) { r++; ++r; }\n\
        void h(int& r) { g(r); }\n\
        void k(float* out, const float* in) { int* p = (int*)out; p[2] = 4; h(p[2]); out[0] = p[2]; }";
    assert_eq!(run(src)[0], 6.0);
}

#[test]
fn a_chained_assignment_through_the_reference() {
    let src = "void f(float* out, float& r) { out[2] = r = 3.0f; out[3] = r; }\n\
        void k(float* out, const float* in) { f(out, out[1]); }";
    assert_eq!(run(src), vec![9.0, 3.0, 3.0, 3.0]);
}
