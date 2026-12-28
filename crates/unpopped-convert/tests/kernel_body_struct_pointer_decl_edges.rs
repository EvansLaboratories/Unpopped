// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Round 31: edges of the struct-pointer declaration** (`const S* x = (const S*)vx + k;`, `layouts.rs`), the path a laid-out
//! struct takes when the source gives no definition for the pointer's own offset. Each test pins one thing a seeded mutant of that
//! lift survived: the offset is fixed at the declaration, a declaration in an inner scope stays in it, and each declarator that is
//! not `S* name = <pointer expression>` declines by the rule's own words.

use unpopped::exec::LaunchShape;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{
    FieldLayout, Frontend, KernelLiftError, LiftContext, StructLayout, lift_kernel_in,
};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);
const BLOCK: &str = "typedef struct { half d; uint8_t qs[4]; } block_q;\n";

fn ctx() -> LiftContext {
    LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])).with_struct_layout(
        "block_q",
        StructLayout::new(
            6,
            vec![
                FieldLayout::new("d", 0, "half", 1),
                FieldLayout::new("qs", 2, "uint8_t", 4),
            ],
        ),
    )
}

/// Two 6-byte blocks: d0 = 1.5, qs0 = 1..4; d1 = -2, qs1 = 5..8.
fn blocks() -> Vec<u8> {
    vec![0x00, 0x3e, 1, 2, 3, 4, 0x00, 0xc0, 5, 6, 7, 8]
}

fn run(body: &str, n: usize) -> Vec<f64> {
    let src = format!("{BLOCK}void k(float* out, const void* vx) {{ {body} }}");
    let k = lift_kernel_in(&C, &src, "k", &ctx()).expect("lifts");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[n as i64], &vec![0.0; n])),
        KernelArg::Buffer(TypedBuffer::from_u8(&[12], &blocks())),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    o.to_f64_vec()
}

fn declines(body: &str) -> String {
    let src = format!("{BLOCK}void k(float* out, const void* vx) {{ {body} }}");
    match lift_kernel_in(&C, &src, "k", &ctx()) {
        Err(KernelLiftError::NotYetLifted { construct, .. }) => construct,
        other => panic!("{body}: {other:?}"),
    }
}

#[test]
fn the_offset_is_fixed_where_the_pointer_is_declared() {
    // x starts at block 1 (k = 1); k is then reset, and x must still name block 1 (d = -2)
    let body = "int k = 1; const block_q* x = (const block_q*)vx + k; k = 0; out[0] = __half2float(x[0].d);";
    assert_eq!(run(body, 1), vec![-2.0]);
}

#[test]
fn a_pointer_declared_in_a_loop_body_stays_in_its_scope() {
    // inside the loop x is block 1; after it, the outer x is block 0 again
    let body = "const block_q* x = (const block_q*)vx; \
        for (int i = 0; i < 1; ++i) { const block_q* x = (const block_q*)vx + 1; out[0] = __half2float(x[0].d); } \
        out[1] = __half2float(x[0].d);";
    assert_eq!(run(body, 2), vec![-2.0, 1.5]);
}

#[test]
fn a_pointer_declared_in_a_loop_body_is_not_visible_after_it() {
    let inner = "for (int i = 0; i < 1; ++i) { const block_q* x = (const block_q*)vx; out[0] = __half2float(x[0].d); }";
    // control: without the later use it lifts
    run(inner, 1);
    let src = format!(
        "{BLOCK}void k(float* out, const void* vx) {{ {inner} out[1] = __half2float(x[0].d); }}"
    );
    assert!(lift_kernel_in(&C, &src, "k", &ctx()).is_err());
}

#[test]
fn a_declarator_that_is_not_a_pointer_with_a_pointer_value_declines_by_the_rules_words() {
    let rule = "not `S* name = <pointer expression>;`";
    // a pointer to a pointer
    assert!(declines("const block_q** x = (const block_q**)vx;").contains(rule));
    // a second declarator that is an array with an initialiser
    let m = declines("const block_q* x = (const block_q*)vx, a[1] = {0};");
    assert!(m.contains(rule), "{m}");
}

#[test]
fn a_pointer_initialised_from_a_non_pointer_declines_by_name() {
    let m = declines("const block_q* x = 0;");
    assert!(m.contains("not a pointer expression"), "{m}");
}

#[test]
fn a_whole_struct_read_through_an_element_with_a_side_effect_declines() {
    let named = "struct block_q { half d; uint8_t qs[4]; };\n";
    let body = "int k = 0; const block_q* x = (const block_q*)vx; block_q a = x[k++]; out[0] = (float)a.qs[0];";
    // control: the same read without the side effect lifts
    let ok = format!(
        "{named}void k(float* out, const void* vx) {{ int k = 0; const block_q* x = (const block_q*)vx; block_q a = x[k]; out[0] = (float)a.qs[0]; }}"
    );
    lift_kernel_in(&C, &ok, "k", &ctx()).expect("lifts without the side effect");
    let src = format!("{named}void k(float* out, const void* vx) {{ {body} }}");
    match lift_kernel_in(&C, &src, "k", &ctx()) {
        Err(KernelLiftError::NotYetLifted { .. }) => {}
        other => panic!("a side effect in the element must decline: {other:?}"),
    }
}
