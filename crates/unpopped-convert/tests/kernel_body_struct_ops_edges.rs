// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Edges of struct values through calls and operators** (ROADMAP U19): `auto x = f(..)` for a struct-returning function, whether
//! its return type is spelled through an alias or deduced by a template, `const auto`, and an
//! operator parameter that has a comment before it or is a pointer. Seeded mutants of `struct_ops.rs` survived the struct-operator
//! suite. Expected values are what C++ gives; each refusal is asserted by name.

use unpopped::exec::LaunchShape;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, LiftContext, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

const PRE: &str = "\
struct A { int v; \
  bool operator==(const A& o) const { return v == o.v; } \
  bool operator<(/* the other */ const A& o) const { return v < o.v; } }; \
struct P { int v; bool operator==(const P* o) const { return v == o->v; } }; \
using A2 = A; \
A make(int v) { A r; r.v = v; return r; } \
A2 make2(int v) { A r; r.v = v; return r; } \
template <typename T> T mk(int v) { T r; r.v = v; return r; } \
int plain(int v) { return v + 1; }\n";

fn run(body: &str) -> Result<i32, KernelLiftError> {
    let src = format!("{PRE}void k(int* out, const float* in) {{ {body} }}");
    let kernel = lift_kernel_in(
        &C,
        &src,
        "k",
        &LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])),
    )?;
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_i32(&[1], &[0])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[2], &[0.5, 1.0])),
    ];
    run_launch(&kernel, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    Ok(o.to_f64_vec()[0] as i32)
}

fn check(cases: &[(&str, i32)]) {
    for (body, want) in cases {
        assert_eq!(
            run(body).unwrap_or_else(|e| panic!("{body}: {e:?}")),
            *want,
            "{body}"
        );
    }
}

#[test]
fn an_auto_variable_takes_the_struct_a_call_returns() {
    check(&[
        ("auto x = make(3); out[0] = x.v;", 3),
        ("const auto x = make(4); out[0] = x.v;", 4),
        ("auto x = make2(5); out[0] = x.v;", 5),
        ("auto x = mk<A>(6); out[0] = x.v;", 6),
        ("auto x = plain(6); out[0] = x;", 7),
        (
            "auto x = make(2); auto y = make(2); out[0] = (x == y) * 2 + (x < y);",
            2,
        ),
    ]);
}

#[test]
fn an_operator_may_have_a_comment_before_its_parameter() {
    check(&[
        ("A a = {3}; A b = {3}; out[0] = (a == b) * 2 + (a < b);", 2),
        ("A a = {2}; A b = {3}; out[0] = (a == b) * 2 + (a < b);", 1),
    ]);
}

#[test]
fn an_operator_whose_parameter_is_a_pointer_is_refused_by_name() {
    match run("P a = {1}; P b = {1}; out[0] = a == b;") {
        Err(e) => {
            let why = e.to_string();
            assert!(why.contains("parameter"), "{why}");
        }
        Ok(v) => panic!("lifted and gave {v}"),
    }
}
