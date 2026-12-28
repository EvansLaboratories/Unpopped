// SPDX-License-Identifier: MIT OR Apache-2.0
//! Edges of file-scope constants, `sizeof`, constant sizes, null checks and dynamic shared memory (round 62). Values are by
//! hand from C's rules, and each refusal sits beside a control that lifts.

use unpopped::exec::LaunchShape;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{
    FieldLayout, Frontend, LiftContext, StructLayout, lift_kernel, lift_kernel_in,
};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src.replace("__shared__", "static    "), None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn ctx() -> LiftContext {
    LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])).with_dynamic_shared_bytes(64)
}

/// `out[0]` after `body` runs in `k(float* out, const float* in)` with `in = [-1.0]`, under `prelude`.
fn value(prelude: &str, body: &str) -> f64 {
    let src = format!("{prelude}void k(float* out, const float* in) {{ {body} }}");
    let k = lift_kernel_in(&C, &src, "k", &ctx()).unwrap_or_else(|e| panic!("{body}: {e}"));
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[-1.0])),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    o.to_f64_vec()[0]
}

fn declines(body: &str, needle: &str) {
    let src = format!("void k(float* out, const float* in) {{ {body} }}");
    let e = lift_kernel_in(&C, &src, "k", &ctx())
        .map(|_| ())
        .expect_err(body)
        .to_string();
    assert!(e.contains(needle), "{body}: {e}");
}

#[test]
fn a_global_initialiser_does_not_see_the_kernels_locals() {
    let prelude = "constexpr int B = 2;\nconstexpr int A = B * 10;\n";
    assert_eq!(value(prelude, "int B = 7; out[0] = A + B;"), 27.0);
}

#[test]
fn a_pointer_into_an_array_and_a_parenthesised_buffer_are_not_null() {
    assert_eq!(
        value("", "float a[2]; float* p = a; out[0] = p ? 1.0f : 2.0f;"),
        1.0
    );
    assert_eq!(value("", "if ((in)) { out[0] = 1.0f; }"), 1.0);
}

#[test]
fn a_cast_of_a_non_bit_choice_is_truncated_before_it_is_tested() {
    // `in[0]` is -1, so the choice is 0.5, which `(int)` makes 0
    let body = "if ((int)(in[0] > 0.0f ? 1.0f : 0.5f)) { out[0] = 1.0f; } else { out[0] = 2.0f; }";
    assert_eq!(value("", body), 2.0);
}

#[test]
fn constant_array_sizes_fold_as_c_folds_them() {
    for (size, want) in [
        ("6 ^ 3", 5.0),
        ("(3 <= 3) + 1", 2.0),
        ("(3 >= 3) + 1", 2.0),
        ("(3u << 31) >> 31", 1.0),
    ] {
        let body = format!("float v[{size}]; out[0] = sizeof(v) / sizeof(float);");
        assert_eq!(value("", &body), want, "{size}");
    }
}

#[test]
fn a_nested_subscript_is_one_element_to_sizeof() {
    let body = "int b[1]; b[0] = 1; float a[2]; out[0] = sizeof(a[b[0]]);";
    assert_eq!(value("", body), 4.0);
}

#[test]
fn a_size_that_is_not_certain_declines() {
    declines(
        "for (int i = 0; i < 2; i++) { out[0] = sizeof(i); }",
        "sizeof",
    );
    declines("out[0] = sizeof(in);", "sizeof");
    declines("float v[0]; out[0] = 1.0f;", "");
}

#[test]
fn sizeof_a_laid_out_struct_element_is_not_the_size_of_a_byte() {
    let layout = StructLayout::new(
        8,
        vec![
            FieldLayout::new("x", 0, "float", 1),
            FieldLayout::new("y", 4, "float", 1),
        ],
    );
    let src = "struct C32 { float x; float y; };\n\
         void k(float* out, const C32* y) { out[0] = sizeof(y[0]); }";
    let ctx = ctx().with_struct_layout("C32", layout);
    let e = lift_kernel_in(&C, src, "k", &ctx)
        .map(|_| ())
        .expect_err("declines");
    assert!(e.to_string().contains("sizeof"), "{e}");
}

#[test]
fn dynamic_shared_memory_needs_a_launch() {
    let src = "void k(float* out) { extern __shared__ float s[]; out[0] = 1.0f; }";
    lift_kernel_in(&C, src, "k", &ctx()).expect("control: with a launch");
    let e = lift_kernel(&C, src, "k").map(|_| ()).expect_err("declines");
    assert!(e.to_string().contains("without a launch"), "{e}");
}

#[test]
fn a_bool_in_dynamic_shared_memory_stores_one() {
    let body = "extern __shared__ bool f[]; f[0] = 5; out[0] = (int)f[0];";
    assert_eq!(value("", body), 1.0);
}
