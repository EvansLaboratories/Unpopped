// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Census wall: a `__shared__` scalar** (`__shared__ int total;`). One value per block: a one-element `Shared` allocation.
//! Also `__shared__` after another specifier (block-shared) and `__shared__` types not yet modelled (decline).
//! The test parser blanks `__shared__` to `static` of the same length, so the walker reads the original text.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let blanked = src.replace("__shared__", "static    ");
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(blanked, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn launched(src: &str) -> Result<KernelFn, KernelLiftError> {
    lift_kernel_launched(&C, src, "k", LaunchShape::new([4, 1, 1], [2, 1, 1]))
}

/// Runs `src` on two blocks of four threads and returns `out`.
fn run(src: &str) -> Result<Vec<f64>, KernelTrap> {
    let k = launched(src).expect("lifts");
    let x = [1.0f32, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[8], &[0.0; 8])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[8], &x)),
    ];
    run_launch(&k, &mut args)?;
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("out first")
    };
    Ok(o.to_f64_vec())
}

fn per_block(a: f64, b: f64) -> Vec<f64> {
    [[a; 4], [b; 4]].concat()
}

const HEAD: &str =
    "void k(float* out, const float* x) { int i = blockIdx.x * blockDim.x + threadIdx.x; ";

#[test]
fn a_shared_counter_is_one_value_per_block() {
    let src = format!(
        "{HEAD}__shared__ int total; if (threadIdx.x == 0) total = 0; __syncthreads(); atomicAdd(&total, (int)x[i]); __syncthreads(); out[i] = (float)total; }}"
    );
    assert_eq!(run(&src).expect("runs"), per_block(10.0, 100.0));
}

#[test]
fn one_thread_writes_and_every_thread_reads_after_the_barrier() {
    let src = format!(
        "{HEAD}__shared__ float s, t; if (threadIdx.x == 0) {{ s = x[i]; t = 1.0f; t += s; t++; }} __syncthreads(); out[i] = s * 100.0f + t; }}"
    );
    // `t++` on a float is not lifted; the integer form is below
    assert!(launched(&src).is_err());
    let src = format!(
        "{HEAD}__shared__ float s; __shared__ int t; if (threadIdx.x == 0) {{ s = x[i]; s += 0.5f; t = 1; t++; }} __syncthreads(); out[i] = s * 100.0f + (float)t; }}"
    );
    assert_eq!(run(&src).expect("runs"), per_block(152.0, 1052.0));
}

#[test]
fn a_read_before_any_write_traps() {
    let src = format!("{HEAD}__shared__ float s; out[i] = s; }}");
    let r = run(&src);
    assert!(
        matches!(r, Err(KernelTrap::UninitializedShared { .. })),
        "{r:?}"
    );
}

#[test]
fn a_specifier_may_precede_shared() {
    let src = format!(
        "{HEAD}alignas(16) __shared__ float t[4]; t[threadIdx.x] = x[i]; __syncthreads(); out[i] = t[3 - threadIdx.x]; }}"
    );
    assert_eq!(
        run(&src).expect("runs"),
        vec![4.0, 3.0, 2.0, 1.0, 40.0, 30.0, 20.0, 10.0]
    );
}

#[test]
fn shared_types_not_yet_modelled_decline() {
    for (decl, needle) in [
        ("__shared__ float2 v;", "vector that is not an array"),
        ("__shared__ P p;", "`__shared__` struct"),
        ("__shared__ auto a = 1.0f;", "`__shared__ auto`"),
    ] {
        let src = format!("struct P {{ float a; }}; {HEAD}{decl} out[i] = 0.0f; }}");
        match launched(&src) {
            Err(KernelLiftError::NotYetLifted { construct, .. }) => {
                assert!(construct.contains(needle), "{decl}: `{construct}`");
            }
            other => panic!("{decl}: expected a decline, got {other:?}"),
        }
    }
}
