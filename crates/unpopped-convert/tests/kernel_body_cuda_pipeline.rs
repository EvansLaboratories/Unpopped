// SPDX-License-Identifier: MIT OR Apache-2.0
//! A thread-scope `cuda::pipeline` object: its `memcpy_async`, `producer_commit` and wait calls lift to `CopyAsync`, `AsyncCommit` and
//! `AsyncWait`; the values are checked on the oracle.

use unpopped::exec::LaunchShape;
use unpopped::kernel::{KernelFn, Stmt};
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

fn lift(body: &str) -> Result<KernelFn, KernelLiftError> {
    let src = format!("void k(float* out, const float* a) {{ {body} }}");
    lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

const DECL: &str = "cuda::pipeline<cuda::thread_scope_thread> pipe = cuda::make_pipeline();";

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

/// Four floats staged through shared memory (7.0 first) by one copy written as `copy`, then waited for as `wait`.
fn staged(copy: &str, wait: &str) -> String {
    format!(
        "__shared__ float s[4]; for (int i = 0; i < 4; ++i) s[i] = 7.0f; {DECL} \
         pipe.producer_acquire(); {copy} pipe.producer_commit(); {wait} pipe.consumer_release(); \
         for (int i = 0; i < 4; ++i) out[i] = s[i];"
    )
}

#[test]
fn the_object_calls_copy_commit_and_wait_like_the_pipeline_functions() {
    for (copy, wait, want) in [
        (
            "cuda::memcpy_async(&s[0], &a[4], 16, pipe);",
            "pipe.consumer_wait();",
            [5.0, 6.0, 7.0, 8.0],
        ),
        (
            "cuda::memcpy_async(&s[0], &a[4], 8, pipe);",
            "cuda::pipeline_consumer_wait_prior<0>(pipe);",
            [5.0, 6.0, 7.0, 7.0],
        ),
        (
            "cuda::memcpy_async(&s[0], &a[4], cuda::aligned_size_t<16>(sizeof(float) * 4), pipe);",
            "cuda::pipeline_consumer_wait_prior<0>(pipe);",
            [5.0, 6.0, 7.0, 8.0],
        ),
        (
            "cuda::memcpy_async(&s[1], &a[0], sizeof(float), pipe);",
            "pipe.consumer_wait();",
            [7.0, 1.0, 7.0, 7.0],
        ),
    ] {
        let k = lift(&staged(copy, wait)).unwrap_or_else(|e| panic!("{copy}: {e}"));
        assert_eq!(run(&k), want, "{copy}");
    }
}

#[test]
fn the_calls_are_the_three_statements() {
    let k = lift(&staged(
        "cuda::memcpy_async(&s[0], &a[4], 16, pipe);",
        "cuda::pipeline_consumer_wait_prior<0>(pipe);",
    ))
    .expect("lifts");
    let found: Vec<String> = k
        .body
        .0
        .iter()
        .filter_map(|s| match s {
            Stmt::CopyAsync { elems, valid, .. } => {
                assert!(valid.is_none());
                Some(format!("copy{elems}"))
            }
            Stmt::AsyncCommit => Some("commit".to_string()),
            Stmt::AsyncWait { pending } => Some(format!("wait{pending}")),
            _ => None,
        })
        .collect();
    assert_eq!(found, ["copy4", "commit", "wait0"]);
}

#[test]
fn a_wait_prior_count_keeps_its_copies_in_flight() {
    // two copies, one commit each: waiting for all but the last lands the first, and waiting for none lands both
    let body = format!(
        "__shared__ float s[8]; {DECL} \
         cuda::memcpy_async(&s[0], &a[0], 16, pipe); pipe.producer_commit(); \
         cuda::memcpy_async(&s[4], &a[4], 16, pipe); pipe.producer_commit(); \
         cuda::pipeline_consumer_wait_prior<1>(pipe); out[0] = s[0]; cuda::pipeline_consumer_wait_prior<0>(pipe); out[1] = s[4];"
    );
    let k = lift(&body).expect("lifts");
    assert_eq!(run(&k)[..2], [1.0, 5.0]);
}

#[test]
fn reading_a_copy_still_in_flight_is_a_race_on_the_oracle() {
    // the same two copies, but the second is read after waiting for all but the last: it has not landed
    let body = format!(
        "__shared__ float s[8]; {DECL} \\
         cuda::memcpy_async(&s[0], &a[0], 16, pipe); pipe.producer_commit(); \\
         cuda::memcpy_async(&s[4], &a[4], 16, pipe); pipe.producer_commit(); \\
         cuda::pipeline_consumer_wait_prior<1>(pipe); out[0] = s[4];"
    );
    let k = lift(&body).expect("lifts");
    let a: Vec<f32> = (1u8..=8).map(f32::from).collect();
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[9.0; 4])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[8], &a)),
    ];
    let e = run_launch_with_subgroup(&k, &mut args, None).expect_err("a race");
    assert!(format!("{e:?}").contains("AsyncRace"), "{e:?}");
}

#[test]
fn what_is_not_a_thread_scope_pipeline_declines_by_name() {
    for (body, needle) in [
        (
            "__shared__ float s[4]; cuda::pipeline<cuda::thread_scope_block> p = cuda::make_pipeline();",
            "not `cuda::pipeline<cuda::thread_scope_thread> p",
        ),
        (
            "__shared__ float s[4]; cuda::pipeline<cuda::thread_scope_thread> p = other();",
            "not `cuda::pipeline<cuda::thread_scope_thread> p",
        ),
        (
            "__shared__ float s[4]; cuda::memcpy_async(&s[0], &a[4], 16, out);",
            "not a thread-scope `cuda::pipeline`",
        ),
        (
            "__shared__ float s[4]; cuda::pipeline<cuda::thread_scope_thread> p = cuda::make_pipeline(); cuda::memcpy_async(&s[0], &a[4], 12, p);",
            "4, 8 or 16",
        ),
        (
            "cuda::pipeline<cuda::thread_scope_thread> p = cuda::make_pipeline(); p.quit();",
            "the pipeline method `quit`",
        ),
        (
            "cuda::pipeline<cuda::thread_scope_thread> p = cuda::make_pipeline(); int n = (int)a[0]; cuda::pipeline_consumer_wait_prior<n>(p);",
            "not a literal",
        ),
    ] {
        let e = lift(body).expect_err(body).to_string();
        assert!(e.contains(needle), "{body}: {e}");
    }
}
