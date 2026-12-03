// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`const T&` bound to a memory element** (U19): the name is the element, so a store made in the callee is seen by a
//! later read, and the index is the one the call saw. Oracle runs against hand-computed values.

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
fn a_store_in_the_callee_is_seen_through_the_reference() {
    let src = "void f(float* out, const float& r) { out[1] = r; out[0] = 7.0f; out[2] = r; }\n\
        void k(float* out, const float* in) { f(out, out[0]); }";
    assert_eq!(run(src), vec![7.0, 9.0, 7.0, 9.0]);
}

#[test]
fn the_index_is_the_one_at_the_call() {
    let src = "void f(float* out, const float& r, int& i) { i = 3; out[0] = r; }\n\
        void k(float* out, const float* in) { int i = 1; f(out, in[i + 1], i); out[1] = i; }";
    assert_eq!(run(src), vec![4.0, 3.0, 9.0, 9.0]);
}

#[test]
fn a_dereference_a_pointer_index_and_a_forwarded_reference_alias() {
    let src = "float g(float* w, const float& r) { *w = 5.0f; return r; }\n\
        float h(float* w, const float& r) { return g(w, r); }\n\
        void k(float* out, const float* in) { float* p = out + 1; out[0] = h(p, *p); out[2] = g(out + 3, p[2]); }";
    assert_eq!(run(src), vec![5.0, 5.0, 5.0, 5.0]);
}

#[test]
fn an_element_of_another_type_binds_a_temporary() {
    let src = "void f(float* out, const int& r) { out[0] = 7.0f; out[1] = r; }\n\
        void k(float* out, const float* in) { f(out, out[0]); }";
    assert_eq!(run(src), vec![7.0, 9.0, 9.0, 9.0]);
}

#[test]
fn a_vector_in_memory_is_aliased_by_member_and_whole_reads() {
    let src = "float last(const float2& r) { return r.y; }\n\
        void f(float* out, const float2& r) { out[2] = r.x; out[0] = 7.0f; out[1] = 3.0f; float2 c = r; \
        out[2] = c.x + last(r); out[3] = r.x; }\n\
        void k(float* out, const float* in) { f(out, ((float2*)out)[0]); }";
    assert_eq!(run(src), vec![7.0, 3.0, 10.0, 7.0]);
}
