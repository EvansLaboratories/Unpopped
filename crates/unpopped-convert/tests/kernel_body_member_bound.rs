// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A loop bound or step that reads a struct or vector member** (U77): C reads it on every iteration and a `For` reads it
//! once, so a loop that assigns the member declines. A loop that assigns only another member lifts and runs.

use unpopped::exec::LaunchShape;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, LiftContext, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(body: &str) -> Result<unpopped::kernel::KernelFn, String> {
    let src = format!(
        "struct P {{ int n; int s; }}; void k(int* out) {{ P v; v.n = 4; v.s = 1; {body} }}"
    );
    let ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    lift_kernel_in(&C, &src, "k", &ctx).map_err(|e| format!("{e:?}"))
}

#[test]
fn a_bound_or_step_member_the_loop_assigns_declines() {
    for body in [
        "for (int i = 0; i < v.n; i++) { out[i] = 1; v.n = 2; }",
        "for (int i = 0; i < 4; i += v.s) { out[i] = 1; v.s = 2; }",
        "for (int i = 3; i >= 0; i -= v.s) { out[i] = 1; v . s = 2; }",
        "P w = v; for (int i = 0; i < v.n; i++) { out[i] = 1; v = w; }",
        "int2 u; u.x = 4; for (int i = 0; i < u.x; i++) { out[i] = 1; u.x = 2; }",
    ] {
        let e = lift(body).expect_err(body);
        assert!(e.contains("a variable the function assigns"), "{body}: {e}");
    }
}

#[test]
fn assigning_another_member_still_lifts_and_runs() {
    let k = lift("for (int i = 0; i < v.n; i += 1) { out[i] = v.s; v.s = 7; }").expect("lifts");
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_i32(&[4], &[0; 4]))];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    assert_eq!(o.to_f64_vec(), vec![1.0, 7.0, 7.0, 7.0]);
}
