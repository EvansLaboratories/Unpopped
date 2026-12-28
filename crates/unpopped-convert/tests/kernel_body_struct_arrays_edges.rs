// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Edges of the local array-of-structs lift** (ROADMAP U19): the declines for a launchless lift, a pointer, nested or two-
//! dimensional field, a floating-point index and an oversize array; that a fresh array reads zero; and that a `bool` field
//! of an element normalises what is stored. Seeded mutants of `struct_arrays.rs` survived the struct-array suite. Each decline has a control
//! that lifts.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift_src(src: &str) -> Result<KernelFn, KernelLiftError> {
    lift_kernel_launched(&C, src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn declines(src: &str, needle: &str) {
    match lift_src(src) {
        Err(
            KernelLiftError::NotYetLifted { construct, .. }
            | KernelLiftError::OutsideIr { construct, .. },
        ) => {
            assert!(construct.contains(needle), "`{construct}` lacks `{needle}`");
        }
        other => panic!("expected a decline naming `{needle}`, got {other:?}"),
    }
}

fn run1(k: &KernelFn, n: i32) -> f64 {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[-1.0])),
        KernelArg::Int(i128::from(n)),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("out")
    };
    o.to_f64_vec()[0]
}

#[test]
fn a_fresh_array_reads_zero() {
    let k = lift_src("struct S { int a; float f; int r[2]; };\nvoid k(float* out, int n) { S s[2]; s[1].r[1] = n; out[0] = (float)s[1].a + s[1].f + (float)s[0].r[1] + (float)s[1].r[0] + (float)s[0].a; }")
        .expect("lifts");
    assert_eq!(run1(&k, 256), 0.0, "every element nothing wrote to is 0");
}

#[test]
fn a_bool_field_of_an_element_holds_one_for_any_nonzero_value() {
    let wrong: Vec<String> = [
        ("s[1].b = n;", 1.0),
        ("s[1].b = true; s[1].b = n;", 1.0),
        ("s[1].b = n; s[1].b = 0;", 0.0),
        ("s[1].b = 1; s[1].b += n;", 1.0),
    ]
    .iter()
    .filter_map(|(stores, want)| {
        let src = format!("struct S {{ int a; bool b; }};\nvoid k(float* out, int n) {{ S s[2]; {stores} out[0] = (float)s[1].b; }}");
        let got = run1(&lift_src(&src).expect("lifts"), 256);
        (got != *want).then(|| format!("{stores}: want {want}, got {got}"))
    })
    .collect();
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

#[test]
fn a_launchless_lift_declines() {
    let src = "struct S { int a; };\nvoid k(float* out, int n) { S s[2]; out[0] = (float)s[0].a; }";
    match lift_kernel(&C, src, "k") {
        Err(KernelLiftError::NotYetLifted { construct, .. }) => {
            assert!(construct.contains("without a launch"), "`{construct}`");
        }
        other => panic!("expected a decline, got {other:?}"),
    }
    lift_src(src).expect("the control lifts with a launch");
}

#[test]
fn a_field_that_is_not_a_scalar_or_a_flat_array_declines() {
    let ok = "struct S { int a; };\nvoid k(float* out, int n) { S s[2]; out[0] = (float)s[0].a; }";
    lift_src(ok).expect("the control lifts");
    for (fields, needle) in [
        ("int* p;", "only scalars and one-dimensional arrays"),
        ("int m[2][2];", "only scalars and one-dimensional arrays"),
        (
            "struct In { int q; } in;",
            "only scalars and one-dimensional arrays",
        ),
    ] {
        declines(
            &format!(
                "struct S {{ {fields} }};\nvoid k(float* out, int n) {{ S s[2]; out[0] = 0.0f; }}"
            ),
            needle,
        );
    }
}

#[test]
fn a_floating_point_index_and_an_oversize_array_decline() {
    declines(
        "struct S { int a; };\nvoid k(float* out, int n) { S s[2]; out[0] = (float)s[1.5f].a; }",
        "floating-point index",
    );
    declines(
        "struct S { int a[70000]; };\nvoid k(float* out, int n) { S s[70000]; out[0] = 0.0f; }",
        "too large",
    );
}
