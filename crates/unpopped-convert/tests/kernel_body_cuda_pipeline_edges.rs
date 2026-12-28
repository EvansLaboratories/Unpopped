// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Edges of the thread-scope `cuda::pipeline` declaration** (ROADMAP U19): the initialiser written with spaces, a pipeline
//! pointer, and a type that merely starts with `pipeline`. Seeded mutants of `cuda_pipeline.rs` survived the pipeline suites.
//! Each decline has a control that lifts.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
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

const DECL: &str = "cuda::pipeline<cuda::thread_scope_thread> p = cuda::make_pipeline();";

#[test]
fn the_initialiser_is_read_with_its_spaces_removed() {
    lift(&format!("{DECL} p.producer_commit(); out[0] = a[0];")).expect("the control lifts");
    lift("cuda::pipeline<cuda::thread_scope_thread> p = cuda :: make_pipeline ( ); p.producer_commit(); out[0] = a[0];")
        .expect("a spaced initialiser lifts");
}

#[test]
fn a_pipeline_pointer_declines_by_name() {
    let e = lift(
        "cuda::pipeline<cuda::thread_scope_thread> *p = cuda::make_pipeline(); out[0] = a[0];",
    )
    .map(|_| ())
    .expect_err("declines");
    assert!(
        e.to_string().contains("`cuda::pipeline` that is not"),
        "{e}"
    );
}

#[test]
fn a_type_that_only_starts_with_pipeline_is_not_a_pipeline_declaration() {
    let e = lift("cuda::pipeline_shared_state<cuda::thread_scope_block, 2> st; out[0] = a[0];")
        .map(|_| ())
        .expect_err("declines or lifts differently");
    assert!(
        !e.to_string().contains("`cuda::pipeline` that is not"),
        "{e}"
    );
}
