// SPDX-License-Identifier: MIT OR Apache-2.0
//! `__pipeline_memcpy_async`, `__pipeline_commit` and `__pipeline_wait_prior` lift to `CopyAsync`, `AsyncCommit` and
//! `AsyncWait`; the values are checked on the oracle.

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

fn lift(body: &str) -> Result<KernelFn, KernelLiftError> {
    let src = format!("void k(float* out, const float* a) {{ {body} }}");
    lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

#[test]
fn a_const_local_is_a_count_and_a_runtime_count_is_not() {
    let k = lift(
        "__shared__ float s[4]; const int n = 16; __pipeline_memcpy_async(s, a, n); __pipeline_commit(); \
         __pipeline_wait_prior(n - 16); out[0] = s[3];",
    )
    .expect("lifts");
    assert_eq!(run(&k)[0], 4.0);
}

/// The kernel with four floats staged through shared memory by one copy of `bytes`.
fn staged(bytes: &str) -> String {
    format!(
        "__shared__ float s[4]; for (int i = 0; i < 4; ++i) s[i] = 0.0f; \
         __pipeline_memcpy_async(&s[0], &a[4], {bytes}); __pipeline_commit(); __pipeline_wait_prior(0); \
         for (int i = 0; i < 4; ++i) out[i] = s[i];"
    )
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

#[test]
fn each_width_copies_that_many_bytes() {
    for (bytes, want) in [
        ("4", [5.0, 0.0, 0.0, 0.0]),
        ("8", [5.0, 6.0, 0.0, 0.0]),
        ("16", [5.0, 6.0, 7.0, 8.0]),
        ("4 * sizeof(float)", [5.0, 6.0, 7.0, 8.0]),
        ("sizeof(float)", [5.0, 0.0, 0.0, 0.0]),
    ] {
        let k = lift(&staged(bytes)).unwrap_or_else(|e| panic!("{bytes}: {e}"));
        assert_eq!(run(&k), want, "{bytes}");
    }
}

#[test]
fn the_three_calls_are_the_three_statements() {
    let k = lift(&staged("16")).expect("lifts");
    let found: Vec<String> = k
        .body
        .0
        .iter()
        .filter_map(|s| match s {
            Stmt::CopyAsync {
                elems,
                valid,
                cache,
                l2_prefetch,
                ..
            } => {
                assert!(valid.is_none() && l2_prefetch.is_none());
                assert_eq!(*cache, CacheHint::All);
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
fn what_is_not_the_plain_form_declines_by_name() {
    for (body, needle) in [
        (
            "__shared__ float s[4]; __pipeline_memcpy_async(s, a, 12);",
            "4, 8 or 16",
        ),
        (
            "__shared__ float s[4]; __pipeline_memcpy_async(s, a, 16, 2);",
            "zero-fill count",
        ),
        (
            "__shared__ float s[4]; __pipeline_memcpy_async(s, a, 16, 20);",
            "zero-fill count",
        ),
        (
            "__shared__ float s[4]; int z = (int)a[0]; __pipeline_memcpy_async(s, a, 16, z);",
            "zero-fill count",
        ),
        (
            "__shared__ float s[4]; __pipeline_memcpy_async(s, a, 16, 4, 4);",
            "with 5 arguments",
        ),
        (
            "__shared__ float s[4]; __pipeline_memcpy_async(out, a, 16);",
            "shared-from-global",
        ),
        ("__pipeline_commit(1);", "with 1 arguments"),
        (
            "int n = (int)a[0]; __pipeline_wait_prior(n);",
            "not a constant",
        ),
    ] {
        let e = lift(body).expect_err(body).to_string();
        assert!(e.contains(needle), "{body}: {e}");
    }
}

/// The kernel with four floats, all 7.0 first, staged by one 16-byte copy whose trailing `zfill` bytes are zeroed.
fn zero_filled(zfill: &str) -> String {
    format!(
        "__shared__ float s[4]; for (int i = 0; i < 4; ++i) s[i] = 7.0f; \
         __pipeline_memcpy_async(&s[0], &a[4], 16, {zfill}); __pipeline_commit(); __pipeline_wait_prior(0); \
         for (int i = 0; i < 4; ++i) out[i] = s[i];"
    )
}

#[test]
fn a_constant_zero_fill_reads_the_rest_and_zeroes_the_tail() {
    for (zfill, want) in [
        ("0", [5.0, 6.0, 7.0, 8.0]),
        ("4", [5.0, 6.0, 7.0, 0.0]),
        ("8", [5.0, 6.0, 0.0, 0.0]),
        ("16", [0.0, 0.0, 0.0, 0.0]),
        ("2 * sizeof(float)", [5.0, 6.0, 0.0, 0.0]),
    ] {
        let k = lift(&zero_filled(zfill)).unwrap_or_else(|e| panic!("{zfill}: {e}"));
        assert_eq!(run(&k), want, "{zfill}");
    }
}
