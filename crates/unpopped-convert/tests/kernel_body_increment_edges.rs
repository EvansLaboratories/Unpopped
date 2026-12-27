// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Round 36: edges of the `++`/`--` lift on elements, members and lanes** (`increments.rs`). Each test names what a seeded mutant of
//! the lift got past the existing suites: a step through a reference alias, a member of a struct held in an array, a vector field
//! of a struct, an increment of a `double` element, and the refusals (a `half` element, a `bool` member, a pointer-array element)
//! by the rule's own words. Oracle runs against Rust references.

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
const DECLS: &str =
    "struct S { int n; int a[2]; };\nstruct T { int2 h; };\nstruct B { bool b; };\n";

fn lift(body: &str) -> Result<unpopped::kernel::KernelFn, String> {
    lift_kernel_in(
        &C,
        &format!("{DECLS}void k(int* out, const float* in) {{ {body} }}"),
        "k",
        &LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])),
    )
    .map_err(|e| e.to_string())
}

fn run(body: &str) -> i32 {
    let kernel = lift(body).unwrap_or_else(|e| panic!("{body}: {e}"));
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_i32(&[1], &[0])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[2], &[0.5, 1.0])),
    ];
    run_launch(&kernel, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    o.to_f64_vec()[0] as i32
}

fn declines(body: &str, needle: &str) {
    let m = lift(body).expect_err(body);
    assert!(m.contains(needle), "{body}: `{m}` lacks `{needle}`");
}

#[test]
fn a_reference_alias_steps_the_element_it_names() {
    assert_eq!(
        run("int& r = out[0]; r = 1; r++; ++r; int o = r--; out[0] = o * 10 + out[0];"),
        32
    );
}

#[test]
fn a_member_of_a_struct_in_an_array_steps_in_place() {
    assert_eq!(
        run("S arr[2]; arr[1].n = 5; arr[1].n++; out[0] = arr[1].n;"),
        6
    );
    assert_eq!(
        run("S arr[2]; arr[0].a[1] = 7; --arr[0].a[1]; out[0] = arr[0].a[1];"),
        6
    );
}

#[test]
fn a_vector_field_of_a_struct_steps_lane_by_lane() {
    assert_eq!(
        run(
            "T t; t.h.x = 1; t.h.y = 2; t.h.y++; int o = t.h.x--; out[0] = o * 100 + t.h.x * 10 + t.h.y;"
        ),
        103
    );
}

#[test]
fn a_double_element_steps_by_one() {
    assert_eq!(
        run("double a[1]; a[0] = in[1]; a[0]++; ++a[0]; out[0] = (int)a[0];"),
        3
    );
    assert_eq!(
        run(
            "double a[1]; a[0] = in[1]; int o = (int)a[0]--; out[0] = o * 10 + (int)(a[0] + in[1]);"
        ),
        11
    );
}

#[test]
fn what_is_not_a_number_or_is_a_bool_declines_by_the_rules_words() {
    declines("half h[1]; h[0]++; out[0] = 0;", "not a number");
    declines("B s; s.b++; out[0] = 0;", "bool");
    declines(
        "int* ps[1]; ps[0] = out; ps[0]++; out[0] = 0;",
        "pointer array element",
    );
    declines("int2 d[1]; d[0]++; out[0] = 0;", "vector in memory");
}
