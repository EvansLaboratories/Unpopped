// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Round 25 (U19 slice 4e): the edges of member calls.** An unqualified call inside a method names a sibling method unless a
//! function of that name exists; a reference-returning or spaced `operator ()` keys like the plain one; a struct in a namespace
//! still has its methods collected. Each test was written against a mutant of `kernel_body/methods.rs` that the earlier suites
//! left alive.

use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, run_kernel};
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut blanked = src.to_string();
    for q in [
        "__host__",
        "__device__",
        "__forceinline__",
        "__grid_constant__",
    ] {
        blanked = blanked.replace(q, &" ".repeat(q.len()));
    }
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(blanked, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(src: &str) -> Result<KernelFn, KernelLiftError> {
    lift_kernel(&C, src, "k")
}

fn run_f32(k: &KernelFn, n: usize) -> Vec<f64> {
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(
        &[n as i64],
        &vec![0.0; n],
    ))];
    run_kernel(k, &mut args).expect("runs");
    let KernelArg::Buffer(b) = &args[0] else {
        panic!()
    };
    b.to_f64_vec()
}

const ACC: &str = "struct Acc { float s; unsigned int n;\n\
  void add(float v) { s += v; n += 1u; }\n\
  float total() const { return s; }\n\
  float mean() const { return total() / (float)n; }\n\
  void add_twice(float v) { add(v); add(v); }\n};\n";

#[test]
fn a_method_calls_a_sibling_without_naming_the_object() {
    let k = lift(&format!(
        "{ACC}void k(float* out) {{ Acc a; a.add_twice(2.0f); a.add(5.0f); out[0] = a.total(); out[1] = a.mean(); }}"
    ))
    .unwrap();
    assert_eq!(run_f32(&k, 2), vec![9.0, 3.0]);
}

#[test]
fn a_function_of_the_same_name_wins_over_a_sibling_method() {
    let k = lift(
        "__device__ float get(float x) { return x * 10.0f; }\n\
         struct S { float v; float get() const { return v; } float via() const { return get(2.0f); } };\n\
         void k(float* out) { S s; s.v = 3.0f; out[0] = s.via(); out[1] = s.get(); }",
    )
    .unwrap();
    assert_eq!(run_f32(&k, 2), vec![20.0, 3.0]);
}

#[test]
fn an_unqualified_name_that_is_no_method_is_not_called_as_one() {
    match lift(
        "struct S { float v; float f() const { return nope(v); } };\nvoid k(float* out) { S s; s.v = 1.0f; out[0] = s.f(); }",
    ) {
        Err(KernelLiftError::NotYetLifted { construct, .. }) => {
            assert!(!construct.contains("no such method"), "`{construct}`");
        }
        other => panic!("expected a decline, got {other:?}"),
    }
}

#[test]
fn an_unqualified_call_outside_any_method_does_not_find_a_method() {
    match lift(
        "struct S { float v; float f() const { return v; } };\nvoid k(float* out) { out[0] = f(); }",
    ) {
        Err(KernelLiftError::NotYetLifted { .. }) => {}
        other => panic!("expected a decline, got {other:?}"),
    }
}

#[test]
fn an_operator_call_spelled_with_a_space_or_returning_a_reference_is_still_the_functor_call() {
    let spaced = "struct F { float k; float operator ()(float x) const { return x * k; } };\n";
    let k = lift(&format!(
        "{spaced}void k(float* out) {{ F f; f.k = 3.0f; out[0] = f(2.0f); }}"
    ))
    .unwrap();
    assert_eq!(run_f32(&k, 1), vec![6.0]);
    let byref = "struct G { float v; float& operator()() { return v; } };\n";
    let k = lift(&format!(
        "{byref}void k(float* out) {{ G g; g.v = 4.0f; out[0] = g(); }}"
    ))
    .unwrap();
    assert_eq!(run_f32(&k, 1), vec![4.0]);
}

#[test]
fn a_struct_in_a_namespace_has_its_methods() {
    let k = lift(
        "namespace n { struct S { float v; float twice() const { return v * 2.0f; } }; }\n\
         void k(float* out) { n::S s; s.v = 4.0f; out[0] = s.twice(); }",
    )
    .unwrap();
    assert_eq!(run_f32(&k, 1), vec![8.0]);
}

#[test]
fn sibling_calls_in_one_expression_run_in_source_order() {
    let k = lift(
        "struct C { unsigned int n;\n\
         unsigned int next() { n += 1u; return n; }\n\
         unsigned int pair() { return next() * 10u + next(); } };\n\
         void k(float* out) { C c; c.n = 0u; out[0] = (float)c.pair(); out[1] = (float)c.n;\n\
         C d; d.n = 4u; out[2] = (float)(d.next() * 100u + d.pair()); }",
    )
    .unwrap();
    // pair: 1*10+2 = 12; d: next()=5 -> 500, pair = 6*10+7 = 67
    assert_eq!(run_f32(&k, 3), vec![12.0, 2.0, 567.0]);
}

#[test]
fn a_functor_call_after_a_value_call_with_effects_sees_them() {
    let k = lift(
        "struct F { unsigned int n; unsigned int operator()(unsigned int x) { n += x; return n; } };\n\
         void k(float* out) { F f; f.n = 1u; out[0] = (float)(f(2u) * 10u + f(3u)); out[1] = (float)f.n; }",
    )
    .unwrap();
    // f(2)=3 -> 30, f(3)=6
    assert_eq!(run_f32(&k, 2), vec![36.0, 6.0]);
}
