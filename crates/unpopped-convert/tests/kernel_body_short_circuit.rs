// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Census wall: a memory read (or `i++`) in the right operand of `&&`/`||`.** It runs only when C runs it: the walker puts it
//! under an `If` on the left operand. Oracle runs; an out-of-bounds read in a skipped operand must not happen.

use unpopped::exec::LaunchShape;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

const IN: [f32; 4] = [1.0, 0.0, 3.0, -4.0];

fn run(body: &str, outs: usize) -> Vec<f64> {
    let src = format!("void k(float* out, const float* in) {{ {body} }}");
    let k = lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
        .expect("lifts (was a decline)");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[outs as i64], &vec![0.0; outs])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &IN)),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

#[test]
fn and_or_values_match_c_when_the_right_operand_reads() {
    // every (left, right) pair for both operators; a right value of 3 or -4 gives 1, not itself
    let got = run(
        "int w = 0; for (int a = 0; a < 2; ++a) { for (int j = 0; j < 4; ++j) { \
           out[w] = (float)(a != 0 && in[j]); out[w + 1] = (float)(a != 0 || in[j]); w += 2; } }",
        16,
    );
    let mut want = Vec::new();
    for a in [false, true] {
        for v in IN {
            let r = v != 0.0;
            want.push(f64::from(u8::from(a && r)));
            want.push(f64::from(u8::from(a || r)));
        }
    }
    assert_eq!(got, want);
}

#[test]
fn a_skipped_right_operand_reads_nothing() {
    // `in[100]` is out of bounds: the oracle would fail the run if either read happened
    let got = run(
        "int i = 100; if (i < 4 && in[i] > 0.0f) { out[0] = 1.0f; } else { out[0] = 2.0f; } \
         if (i >= 4 || in[i] > 0.0f) { out[1] = 3.0f; }",
        2,
    );
    assert_eq!(got, vec![2.0, 3.0]);
}

#[test]
fn an_update_in_the_right_operand_runs_only_when_c_runs_it() {
    let got = run(
        "int i = 0; int a = 0; bool x = a > 0 && i++ > 0; out[0] = (float)i; bool y = a == 0 && i++ > 0; \
         out[1] = (float)i; bool z = a == 0 || i++ > 0; out[2] = (float)i; bool w = a > 0 || i++ > 0; out[3] = (float)i; \
         out[4] = (float)x; out[5] = (float)y; out[6] = (float)z; out[7] = (float)w;",
        8,
    );
    assert_eq!(got, vec![0.0, 1.0, 1.0, 2.0, 0.0, 0.0, 1.0, 1.0]);
}

#[test]
fn nested_and_loop_condition_reads_stay_conditional() {
    let got = run(
        "int i = 0; while (i < 4 && (in[i] != 0.0f || in[i + 1] > 0.0f)) { ++i; } out[0] = (float)i; \
         int j = 0; while (j < 4 && in[j] >= -10.0f) { ++j; } out[1] = (float)j;",
        2,
    );
    // i: 0 true; 1: in[1] == 0 but in[2] > 0; 2, 3 true; 4 stops before any read. j stops at 4 without reading in[4].
    assert_eq!(got, vec![4.0, 4.0]);
}
