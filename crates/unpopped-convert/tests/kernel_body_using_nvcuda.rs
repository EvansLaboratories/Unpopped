// SPDX-License-Identifier: MIT OR Apache-2.0
//! **U19**: `using namespace nvcuda;` inside a kernel body is no statement (nvcuda only wraps namespaces such as `wmma`).
//! Every other `using` directive or declaration can change name lookup and still declines.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch_with_subgroup;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(statement: &str) -> Result<KernelFn, KernelLiftError> {
    let src = format!(
        "void k(float* out, const float* in) {{ {statement} out[threadIdx.x] = in[threadIdx.x] + 1.0f; }}"
    );
    lift_kernel_launched(&C, &src, "k", LaunchShape::new([4, 1, 1], [1, 1, 1]))
}

#[test]
fn the_nvcuda_directive_changes_nothing() {
    let k = lift("using namespace nvcuda;").expect("lifts");
    assert_eq!(k, lift("").expect("lifts"));
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[0.0; 4])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[1.0, 2.0, 3.0, 4.0])),
    ];
    run_launch_with_subgroup(&k, &mut args, None).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    assert_eq!(o.to_f64_vec(), [2.0, 3.0, 4.0, 5.0]);
}

#[test]
fn any_other_using_declines_by_name() {
    for statement in [
        "using namespace mylib;",
        "using std::min;",
        "using nvcuda::wmma::fragment;",
    ] {
        match lift(statement) {
            Err(KernelLiftError::NotYetLifted { construct, .. }) => {
                assert!(
                    construct.contains("using_declaration"),
                    "{statement}: {construct}"
                );
            }
            other => panic!("{statement}: expected a decline, got {other:?}"),
        }
    }
}
