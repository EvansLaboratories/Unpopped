// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Edges of `kernel_body/global_arrays.rs`** (`unpopped_convert`; U19): a file-scope constant array whose initialiser cannot
//! be built is left unbound with nothing of it kept, so the arrays after it still read as in C.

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

/// The `int` that `body` leaves in `out[0]`, with `pre` at file scope.
fn run(pre: &str, body: &str) -> Result<i32, KernelLiftError> {
    let kernel = lift_kernel_in(
        &C,
        &format!("{pre}\nvoid k(int* out, const float* in) {{ {body} }}"),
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

/// A kernel that names `BAD` only as a local (so the walker reaches the file-scope `BAD`, which cannot be built) and reads `G`.
const BODY: &str = "int BAD = 1; out[0] = G[1] * 100 + G[0] * 10 + BAD;";

#[test]
fn an_array_that_cannot_be_built_leaves_the_next_one_intact() {
    for bad in [
        "const bool BAD[2] = {true, UNKNOWN};",
        "const int BAD[3] = {1, 2, UNKNOWN};",
        "const float BAD[2] = {0.5f, UNKNOWN};",
    ] {
        let pre = format!("{bad} const int G[2] = {{5, 6}};");
        assert_eq!(
            run(&pre, BODY).unwrap_or_else(|e| panic!("{bad}: {e:?}")),
            651,
            "{bad}"
        );
    }
}

#[test]
fn an_array_after_a_bad_one_keeps_its_own_type() {
    let pre = "const bool BAD[2] = {true, UNKNOWN}; const int G[2] = {5, 6}; const bool F[2] = {true, false};";
    let body = "int BAD = 1; out[0] = G[1] * 100 + G[0] * 10 + BAD + F[0] * 1000;";
    assert_eq!(run(pre, body).expect("lifts"), 1651);
}
