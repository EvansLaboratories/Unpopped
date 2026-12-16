// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A shift evaluates its left operand first (C++17), also when its right operand is a call that writes the left operand's
//! variable.** `x << bump(x)` reads `x` before `bump` changes it. Oracle values; the call that writes nothing is the accepted control.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(src: &str) -> Result<KernelFn, KernelLiftError> {
    lift_kernel_launched(&C, src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn run(k: &KernelFn) -> f64 {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()[0]
}

#[test]
fn the_left_operand_is_read_before_a_call_in_the_right_one_writes_it() {
    for (op, want) in [("<<", 4.0), (">>", 0.0)] {
        // x = 1; the call sets x = 5 and returns 2: `1 << 2` = 4, `1 >> 2` = 0; the writes-first reading gives 20 and 1
        let src = format!(
            "int bump(int& v) {{ v = 5; return 2; }}\n\
             void k(float* out, const float* in) {{ int x = 1; int r = x {op} bump(x); out[0] = (float)r; }}"
        );
        let k = lift(&src).unwrap_or_else(|e| panic!("{op}: {e:?}"));
        assert_eq!(run(&k), want, "x {op} bump(x)");
    }
}

#[test]
fn a_call_that_writes_nothing_is_the_control() {
    let k = lift(
        "int two(int v) { return 2; }\n\
         void k(float* out, const float* in) { int x = 1; int r = x << two(x); out[0] = (float)r; }",
    )
    .expect("lifts");
    assert_eq!(run(&k), 4.0);
}
