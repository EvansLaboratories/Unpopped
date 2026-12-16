// SPDX-License-Identifier: MIT OR Apache-2.0
//! A type alias declared in a block is in scope to the end of that block, in the shapes a block can take: an `if` branch, a loop
//! body, blocks nested three deep, and an alias that names a struct whose static members the alias calls. Oracle values, with
//! the outer meaning as the accepted control beside each; an alias with no outer meaning is unknown after its block.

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

fn run(k: &KernelFn, n: usize) -> Vec<f64> {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[n as i64], &vec![0.0; n])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

/// `float` is the outer meaning of `X`; each case's block gives `X` another meaning (`int`, which truncates `2.5f` to 2) and
/// then ends, so what is read after it is 2.5.
#[test]
fn an_alias_in_a_branch_a_loop_body_or_nested_blocks_ends_with_its_block() {
    let head = "typedef float X;\nvoid k(float* out, const float* in) {";
    for (what, body, want) in [
        (
            "if branch",
            "if (in[0] == 0.0f) { using X = int; X a = 2.5f; out[0] = (float)a; } X b = 2.5f; out[1] = b;",
            vec![2.0, 2.5],
        ),
        (
            "else branch",
            "if (in[0] != 0.0f) { out[0] = 0.0f; } else { using X = int; X a = 2.5f; out[0] = (float)a; } X b = 2.5f; out[1] = b;",
            vec![2.0, 2.5],
        ),
        (
            "loop body",
            "for (int i = 0; i < 2; ++i) { using X = int; X a = 2.5f; out[i] = (float)a; } X b = 2.5f; out[2] = b;",
            vec![2.0, 2.0, 2.5],
        ),
        (
            "three deep",
            "{ using X = unsigned short; { using X = int; X a = 2.5f; out[0] = (float)a; } X b = 70000; out[1] = (float)b; } X c = 2.5f; out[2] = c;",
            vec![2.0, 4464.0, 2.5],
        ),
        (
            "control: no alias in the block",
            "{ X a = 2.5f; out[0] = a; } X b = 2.5f; out[1] = b;",
            vec![2.5, 2.5],
        ),
    ] {
        let k = lift(&format!("{head} {body} }}")).unwrap_or_else(|e| panic!("{what}: {e:?}"));
        assert_eq!(run(&k, want.len()), want, "{what}");
    }
}

#[test]
fn an_alias_with_no_outer_meaning_is_unknown_after_its_block() {
    let inside =
        "void k(float* out, const float* in) { { using Y = int; Y a = 3; out[0] = (float)a; } }";
    assert_eq!(run(&lift(inside).expect("the control lifts"), 1), vec![3.0]);
    let after = "void k(float* out, const float* in) { { using Y = int; Y a = 3; out[0] = (float)a; } Y b = 3; out[1] = (float)b; }";
    assert!(
        lift(after).is_err(),
        "`Y` was a block alias and is not a type after it"
    );
}

#[test]
fn a_block_alias_of_a_struct_gives_the_outer_alias_its_static_members_back() {
    let src = "struct A { static float f(float x) { return x + 1.0f; } };\n\
               struct B { static float f(float x) { return x + 2.0f; } };\n\
               void k(float* out, const float* in) { using D = A; out[0] = D::f(10.0f); { using D = B; out[1] = D::f(10.0f); } out[2] = D::f(10.0f); }";
    let k = lift(src).expect("lifts");
    assert_eq!(run(&k, 3), vec![11.0, 12.0, 11.0]);
}

#[test]
fn a_callee_that_declares_an_alias_leaves_the_callers_alias_alone_on_every_call() {
    let src = "typedef float X;\n\
               void helper(float* o, int i) { using X = int; X a = 2.5f; o[i] = (float)a; }\n\
               void k(float* out, const float* in) { helper(out, 0); X b = 2.5f; out[1] = b; helper(out, 2); X c = 2.5f; out[3] = c; }";
    let k = lift(src).expect("lifts");
    assert_eq!(run(&k, 4), vec![2.0, 2.5, 2.0, 2.5]);
}
