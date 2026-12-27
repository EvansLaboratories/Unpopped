// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Edges of the `__shared__` struct lift** (ROADMAP U19): the declines for a struct whose field is a scalar, a pointer, an
//! array of struct or vector, or a too-large array; a non-name declarator; a launchless lift; and that bool and block-shared
//! semantics survive. Seeded mutants of `shared_structs.rs` survived the tile and scalar suites. Oracle runs.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel, lift_kernel_launched};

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

const HEAD: &str =
    "void k(float* out, const float* x) { int i = blockIdx.x * blockDim.x + threadIdx.x; ";

fn declines(structs: &str, decl: &str, needle: &str) {
    let src = format!("{structs} {HEAD}{decl} out[i] = 0.0f; }}");
    match launched(&src) {
        Err(KernelLiftError::NotYetLifted { construct, .. }) => {
            assert!(construct.contains(needle), "{decl}: `{construct}`");
        }
        other => panic!("{decl}: expected a decline naming `{needle}`, got {other:?}"),
    }
}

#[test]
fn a_shared_struct_that_lifts_is_the_control() {
    let src = format!(
        "struct P {{ float a[4]; }}; {HEAD}__shared__ P p; p.a[threadIdx.x] = x[i]; __syncthreads(); out[i] = p.a[3 - threadIdx.x]; }}"
    );
    assert_eq!(
        run(&src).expect("runs"),
        vec![4.0, 3.0, 2.0, 1.0, 40.0, 30.0, 20.0, 10.0]
    );
}

#[test]
fn a_scalar_field_declines_by_name() {
    declines(
        "struct P { float a; };",
        "__shared__ P p;",
        "which is not an array",
    );
}

#[test]
fn an_unsupported_field_declines_with_its_reason() {
    declines(
        "struct P { float* a[4]; };",
        "__shared__ P p;",
        "a pointer field that is not",
    );
}

#[test]
fn an_array_of_vectors_or_structs_declines() {
    declines(
        "struct P { float2 a[4]; };",
        "__shared__ P p;",
        "an array of a struct or vector type",
    );
    declines(
        "struct Q { float a; }; struct P { Q a[4]; };",
        "__shared__ P p;",
        "p.a",
    );
}

#[test]
fn a_declarator_that_is_not_a_plain_name_declines() {
    let s = "struct P { float a[4]; };";
    declines(s, "__shared__ P p[2];", "not a plain name");
    declines(s, "__shared__ P p = {};", "not a plain name");
}

#[test]
fn a_launchless_lift_declines() {
    let src = format!("struct P {{ float a[4]; }}; {HEAD}__shared__ P p; out[i] = 0.0f; }}");
    match lift_kernel(&C, &src, "k") {
        Err(KernelLiftError::NotYetLifted { construct, .. }) => {
            assert!(construct.contains("without a launch"), "`{construct}`");
        }
        other => panic!("expected a decline, got {other:?}"),
    }
}

#[test]
fn an_array_too_large_for_u32_declines() {
    declines(
        "struct P { float a[70000][70000]; };",
        "__shared__ P p;",
        "p.a",
    );
}

#[test]
fn a_bool_field_normalises_what_is_stored() {
    let src = format!(
        "struct P {{ bool f[4]; }}; {HEAD}__shared__ P p; p.f[threadIdx.x] = x[i]; __syncthreads(); out[i] = p.f[threadIdx.x]; }}"
    );
    assert_eq!(run(&src).expect("runs"), vec![1.0; 8]);
}

#[test]
fn the_fields_are_block_shared_not_launch_wide() {
    // block 1 reads what block 0 wrote only if the storage is not per block
    let src = format!(
        "struct P {{ float a[4]; }}; {HEAD}__shared__ P p; if (blockIdx.x == 0) {{ p.a[threadIdx.x] = x[i]; }} __syncthreads(); out[i] = p.a[threadIdx.x]; }}"
    );
    assert!(run(&src).is_err());
}
