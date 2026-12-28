// SPDX-License-Identifier: MIT OR Apache-2.0
//! Edges of vectors in memory (round 75): a read at another vector type, and which `&name` text in a source puts that name
//! into memory (`&vv` and `&&v` do not take the address of `v`).

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(body: &str) -> Result<KernelFn, KernelLiftError> {
    let src = format!("void k(float* out, const int* p) {{ {body} }}");
    lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

/// How many allocations the lifted `body` declares.
fn allocs(body: &str) -> usize {
    lift(body)
        .unwrap_or_else(|e| panic!("{body}: {e}"))
        .allocs
        .len()
}

#[test]
fn a_vector_read_at_another_element_type_declines() {
    assert!(lift("int4 t = ((const int4*)p)[0]; out[0] = (float)t.x;").is_ok());
    let why = lift("float4 t = ((const int4*)p)[0]; out[0] = t.x;")
        .expect_err("declines")
        .to_string();
    assert!(why.contains("vector as a 4-lane F32 vector"), "{why}");
}

#[test]
fn the_address_of_a_longer_name_does_not_move_a_vector_to_memory() {
    let body = "float2 v = make_float2(1.0f, 0.0f); float2 v_two = make_float2(2.0f, 0.0f); \
        float* q = (float*)&v_two; out[0] = v.x + q[0];";
    assert_eq!(allocs(body), 1, "only `v_two` is in memory");
}

#[test]
fn a_logical_and_is_not_an_address() {
    let vector = "float2 v; v.x = 1.0f; bool c = p[0] > 0 &&v.x > 0.0f; out[0] = c ? v.x : 0.0f;";
    assert_eq!(allocs(vector), 0);
    let scalar = "float x = 1.0f; bool c = p[0] > 0 &&x > 0.0f; out[0] = c ? x : 0.0f;";
    assert_eq!(allocs(scalar), 0);
}

#[test]
fn the_address_of_a_longer_name_does_not_move_a_scalar_to_memory() {
    let body = "float x = 1.0f; float xx = 2.0f; float* q = &xx; out[0] = x + *q;";
    assert_eq!(allocs(body), 1, "only `xx` is in memory");
}
