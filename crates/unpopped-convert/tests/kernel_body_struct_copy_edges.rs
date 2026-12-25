// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Round 26 (U19): the edges of struct values** (`kernel_body/struct_copy.rs`): what a copy carries (a bool array's marking, a
//! two-dimensional array's shape), the guards on a copy between different types, a reference to a member struct, and a brace
//! initialiser's pointer, bool and array fields. Each test was written against a mutant that the earlier struct suites left alive.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut blanked = src.to_string();
    for q in ["__grid_constant__", "__device__", "__forceinline__"] {
        blanked = blanked.replace(q, &" ".repeat(q.len()));
    }
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(blanked, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(src: &str) -> Result<KernelFn, KernelLiftError> {
    lift_kernel_launched(&C, src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn run(k: &KernelFn, out: usize, extra: Vec<KernelArg>) -> Vec<f64> {
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(
        &[out as i64],
        &vec![0.0; out],
    ))];
    args.extend(extra);
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

fn declines(src: &str, needle: &str) {
    match lift(src) {
        Err(KernelLiftError::NotYetLifted { construct, .. }) => {
            assert!(construct.contains(needle), "`{construct}` lacks `{needle}`");
        }
        other => panic!("expected NotYetLifted({needle}), got {other:?}"),
    }
}

#[test]
fn a_copied_two_dimensional_array_field_keeps_its_shape() {
    let k = lift(
        "struct T { float g[2][3]; };\n\
         void k(float* out) { T a; a.g[1][2] = 7.0f; a.g[0][1] = 3.0f; T b = a; a.g[1][2] = 0.0f; out[0] = b.g[1][2]; out[1] = b.g[0][1]; }",
    )
    .unwrap();
    assert_eq!(run(&k, 2, vec![]), vec![7.0, 3.0]);
}

#[test]
fn a_copied_bool_array_field_still_stores_one_for_any_nonzero_value() {
    let k = lift(
        "struct B { bool f[3]; };\n\
         void k(float* out) { B a; a.f[0] = true; B b = a; b.f[1] = 5; b.f[2] = 0; out[0] = (float)b.f[0]; out[1] = (float)b.f[1]; out[2] = (float)b.f[2]; }",
    )
    .unwrap();
    assert_eq!(run(&k, 3, vec![]), vec![1.0, 1.0, 0.0]);
}

#[test]
fn a_struct_without_the_other_ones_fields_is_not_that_struct() {
    declines(
        "struct A { float x; };\nstruct B { float x; float y; };\n\
         void k(float* out) { B b; b.x = 1.0f; A a = b; out[0] = a.x; }",
        "not a struct local, parameter or member of that type",
    );
}

#[test]
fn a_copy_between_structs_with_the_same_field_names_but_different_kinds_is_refused() {
    match lift(
        "struct A { float x[2]; };\nstruct B { float x; };\n\
         void k(float* out) { A a; B b; b.x = 1.0f; a = b; out[0] = a.x[0]; }",
    ) {
        Err(_) => {}
        Ok(_) => panic!("a copy of a scalar field into an array field must not lift"),
    }
}

#[test]
fn a_reference_to_a_member_struct_writes_through() {
    let k = lift(
        "struct In { float w; };\nstruct Out { In in; float m; };\n\
         void k(float* out) { Out o; o.in.w = 1.0f; In& v = o.in; v.w = 9.0f; out[0] = o.in.w; }",
    )
    .unwrap();
    assert_eq!(run(&k, 1, vec![]), vec![9.0]);
}

#[test]
fn an_initialised_struct_array_declines_by_name() {
    declines(
        "struct In { float w; };\nvoid k(float* out) { In a[2] = {1.0f, 2.0f}; out[0] = a[0].w; }",
        "plain name",
    );
}

fn u32s(v: &[u32]) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::from_u32(&[v.len() as i64], v))
}

#[test]
fn a_pointer_field_from_a_pointer_of_another_type_declines() {
    declines(
        "struct P { float* p; };\n\
         void k(float* out, const unsigned int* in) { P s = { in }; out[0] = s.p[0]; }",
        "initialised from a",
    );
}

#[test]
fn a_pointer_field_keeps_the_offset_it_had_when_the_struct_was_made() {
    let k = lift(
        "struct P { const unsigned int* p; };\n\
         void k(float* out, const unsigned int* in) { unsigned int i = 1u; P s = { in + i }; i = 3u; out[0] = (float)s.p[0]; }",
    )
    .unwrap();
    assert_eq!(run(&k, 1, vec![u32s(&[10, 20, 30, 40])]), vec![20.0]);
}

#[test]
fn a_brace_list_longer_than_the_array_field_declines() {
    declines(
        "struct Q { float o[4]; float m; };\n\
         void k(float* out) { Q q = { {1.0f, 2.0f, 3.0f, 4.0f, 5.0f}, 2.0f }; out[0] = q.o[0]; }",
        "more elements than",
    );
}

#[test]
fn a_brace_list_for_a_two_dimensional_array_field_declines_by_name() {
    declines(
        "struct Q { float g[2][2]; };\n\
         void k(float* out) { Q q = { {1.0f, 2.0f, 3.0f, 4.0f} }; out[0] = q.g[0][0]; }",
        "only scalar, pointer and struct fields",
    );
}

#[test]
fn a_bool_field_and_a_bool_array_field_from_a_brace_list_hold_one_or_zero() {
    let k = lift(
        "struct Q { bool flag; bool f[2]; };\n\
         void k(float* out) { Q q = { 5, {3, 0} }; out[0] = (float)q.flag; out[1] = (float)q.f[0]; out[2] = (float)q.f[1]; \
         q.flag = 7; q.f[1] = 9; out[3] = (float)q.flag; out[4] = (float)q.f[1]; }",
    )
    .unwrap();
    assert_eq!(run(&k, 5, vec![]), vec![1.0, 1.0, 0.0, 1.0, 1.0]);
}

#[test]
fn a_struct_parameter_with_an_array_field_can_be_copied_into_a_local() {
    let k = lift(
        "struct Cfg { float s; float w[3]; };\n\
         void k(float* out, const __grid_constant__ Cfg cfg) { Cfg c = cfg; out[0] = c.s; out[1] = c.w[0] + c.w[2]; }",
    )
    .unwrap();
    let args = vec![KernelArg::Struct(vec![
        KernelArg::Float(2.0),
        KernelArg::Float(1.0),
        KernelArg::Float(5.0),
        KernelArg::Float(8.0),
    ])];
    assert_eq!(run(&k, 2, args), vec![2.0, 9.0]);
}
