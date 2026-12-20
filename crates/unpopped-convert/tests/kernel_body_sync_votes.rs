// SPDX-License-Identifier: MIT OR Apache-2.0
//! `__ballot_sync`, `__any_sync` and `__all_sync` lift to the IR's subgroup vote: a full-mask, 32-lane vote. A partial mask, a
//! wrong argument count and a subgroup that is not 32 decline by name. Oracle runs against Rust references.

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

fn lift(src: &str, sub: Option<u32>) -> Result<KernelFn, KernelLiftError> {
    let mut l = LaunchShape::new([32, 1, 1], [1, 1, 1]);
    if let Some(w) = sub {
        l = l.with_subgroup(w, w);
    }
    lift_kernel_launched(&C, src, "k", l)
}

fn run(k: &KernelFn, input: &[f32]) -> Vec<f64> {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[32], &[0.0; 32])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[32], input)),
    ];
    run_launch_with_subgroup(k, &mut args, Some(32)).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

fn body(call: &str) -> String {
    format!(
        "void k(float* out, const float* in) {{ bool p = in[threadIdx.x] > 0.5f; out[threadIdx.x] = (float){call}; }}"
    )
}

fn not_yet(r: Result<KernelFn, KernelLiftError>, needle: &str) {
    match r {
        Err(KernelLiftError::NotYetLifted { construct, .. }) => {
            assert!(construct.contains(needle), "`{construct}` lacks `{needle}`");
        }
        other => panic!("expected NotYetLifted({needle}), got {other:?}"),
    }
}

fn mixed() -> Vec<f32> {
    (0..32)
        .map(|i| if i % 3 == 0 && i < 24 { 1.0 } else { 0.0 })
        .collect()
}

#[test]
fn ballot_collects_one_bit_per_lane() {
    let k = lift(&body("__ballot_sync(0xffffffffu, p)"), Some(32)).unwrap();
    let want: u32 = (0..24).filter(|i| i % 3 == 0).map(|i| 1u32 << i).sum();
    assert_eq!(run(&k, &mixed()), vec![f64::from(want); 32]);
}

#[test]
fn any_and_all_fold_the_predicate() {
    let any = lift(&body("__any_sync(0xffffffffu, p)"), Some(32)).unwrap();
    let all = lift(&body("__all_sync(0xffffffffu, p)"), Some(32)).unwrap();
    assert_eq!(run(&any, &mixed()), vec![1.0; 32]);
    assert_eq!(run(&all, &mixed()), vec![0.0; 32]);
    assert_eq!(run(&any, &[0.0; 32]), vec![0.0; 32]);
    assert_eq!(run(&all, &[1.0; 32]), vec![1.0; 32]);
}

#[test]
fn a_partial_mask_a_bad_arity_and_a_wrong_subgroup_decline() {
    not_yet(
        lift(&body("__ballot_sync(0x0000ffffu, p)"), Some(32)),
        "member mask",
    );
    not_yet(lift(&body("__any_sync(p)"), Some(32)), "argument");
    not_yet(
        lift(&body("__all_sync(0xffffffffu, p)"), Some(16)),
        "subgroup",
    );
}
