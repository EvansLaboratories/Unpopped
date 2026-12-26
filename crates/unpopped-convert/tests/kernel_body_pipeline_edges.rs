// SPDX-License-Identifier: MIT OR Apache-2.0
//! Edges of the pipeline lifts (round 29): `cuda::pipeline` declarations and calls written unusually or wrongly, a source's own
//! `__pipeline_*` function, counts that are not whole elements, and the element type the copy is lifted in.

use unpopped::exec::LaunchShape;
use unpopped::kernel::{CacheHint, KernelFn, Stmt};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch_with_subgroup;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    // the walker reads `__shared__` from the original text; the grammar sees a storage class of the same length
    p.parse(src.replace("__shared__", "static    "), None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift_in(prelude: &str, body: &str) -> Result<KernelFn, KernelLiftError> {
    let src = format!("{prelude}void k(float* out, const float* a) {{ {body} }}");
    lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn lift(body: &str) -> Result<KernelFn, KernelLiftError> {
    lift_in("", body)
}

fn declines(body: &str, needle: &str) {
    let e = lift(body).expect_err(body).to_string();
    assert!(e.contains(needle), "{body}: {e}");
}

fn run(k: &KernelFn) -> Vec<f64> {
    let a: Vec<f32> = (1u8..=8).map(f32::from).collect();
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[9.0; 4])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[8], &a)),
    ];
    run_launch_with_subgroup(k, &mut args, None).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("out is a buffer")
    };
    o.to_f64_vec()
}

const DECL: &str = "cuda::pipeline<cuda::thread_scope_thread> p = cuda::make_pipeline();";

fn copies(k: &KernelFn) -> Vec<(u32, bool)> {
    k.body
        .0
        .iter()
        .filter_map(|s| match s {
            Stmt::CopyAsync { elems, valid, .. } => Some((*elems, valid.is_some())),
            _ => None,
        })
        .collect()
}

fn count(k: &KernelFn, want: fn(&Stmt) -> bool) -> usize {
    k.body.0.iter().filter(|s| want(s)).count()
}

#[test]
fn one_declaration_of_two_pipelines_declines() {
    declines(
        "cuda::pipeline<cuda::thread_scope_thread> p = cuda::make_pipeline(), q = cuda::make_pipeline();",
        "several `cuda::pipeline` objects",
    );
}

#[test]
fn a_pipeline_method_with_an_argument_and_a_wrong_argument_count_decline() {
    declines(&format!("{DECL} p.producer_commit(1);"), "with arguments");
    declines(
        &format!("__shared__ float s[4]; {DECL} cuda::memcpy_async(&s[0], &a[4], 16, p, p);"),
        "with 5 arguments",
    );
    declines(
        &format!("{DECL} cuda::pipeline_consumer_wait_prior<0>(p, p);"),
        "without one pipeline",
    );
    declines(
        "cuda::pipeline_consumer_wait_prior<0>(out);",
        "not a thread-scope `cuda::pipeline`",
    );
}

#[test]
fn the_qualified_names_are_read_with_their_spaces_removed() {
    let k = lift(&format!(
        "__shared__ float s[4]; {DECL} cuda :: memcpy_async(&s[0], &a[4], 16, p); p.producer_commit(); \
         cuda :: pipeline_consumer_wait_prior < 0 > (p); out[0] = s[3];"
    ))
    .expect("lifts");
    assert_eq!(run(&k)[0], 8.0);
}

#[test]
fn a_size_that_is_some_other_call_is_not_an_aligned_size() {
    let e = lift_in(
        "int four(int x) { return 4; }\n",
        &format!("__shared__ float s[4]; {DECL} cuda::memcpy_async(&s[0], &a[4], four(16), p);"),
    )
    .map(|_| ())
    .expect_err("declines");
    assert!(!e.to_string().is_empty());
}

#[test]
fn a_source_s_own_pipeline_function_is_called_not_lifted() {
    let k = lift_in(
        "void __pipeline_commit() {}\n",
        "__pipeline_commit(); out[0] = a[0];",
    )
    .expect("lifts");
    assert_eq!(count(&k, |s| matches!(s, Stmt::AsyncCommit)), 0);
}

#[test]
fn counts_that_are_negative_or_not_whole_elements_decline() {
    declines("__pipeline_wait_prior(-1);", "not a constant");
    declines(
        "__shared__ float s[4]; __pipeline_memcpy_async(s, a, 16, -4);",
        "zero-fill count",
    );
    declines(
        "__shared__ float s[4]; __pipeline_memcpy_async(s, a, 2);",
        "4, 8 or 16",
    );
    declines(
        "__shared__ double d[2]; __pipeline_memcpy_async(d, a, 4);",
        "whole number of destination elements",
    );
    declines(
        "__shared__ float s[4]; __pipeline_memcpy_async(s, s, 16);",
        "shared-from-global",
    );
}

#[test]
fn a_copy_is_in_the_destination_s_own_element_type() {
    let into = |ty: &str, n: usize| {
        let body = format!("__shared__ {ty} s[{n}]; __pipeline_memcpy_async(s, a, 16);");
        copies(&lift(&body).unwrap_or_else(|e| panic!("{ty}: {e}")))
    };
    assert_eq!(into("float", 4), [(4, false)]);
    assert_eq!(into("double", 4), [(2, false)]);
    assert_eq!(into("short", 8), [(8, false)]);
    assert_eq!(into("unsigned char", 16), [(16, false)]);
}

#[test]
fn a_copy_whose_operands_need_a_helper_still_reads_them() {
    let k = lift_in(
        "int next(int i) { int j = i + 3; return j; }\n",
        "__shared__ float s[4]; for (int i = 0; i < 4; ++i) s[i] = 0.0f; \
         __pipeline_memcpy_async(&s[0], &a[next(1)], 4); __pipeline_commit(); __pipeline_wait_prior(0); out[0] = s[0];",
    )
    .expect("lifts");
    assert_eq!(run(&k)[0], 5.0);
}

#[test]
fn the_plain_pipeline_copy_hints_nothing_special() {
    let k = lift("__shared__ float s[4]; __pipeline_memcpy_async(s, a, 16);").expect("lifts");
    let hint = k.body.0.iter().find_map(|s| match s {
        Stmt::CopyAsync { cache, .. } => Some(*cache),
        _ => None,
    });
    assert_eq!(hint, Some(CacheHint::All));
}
