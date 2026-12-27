// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Edges of `kernel_body/ref_call.rs`** (`unpopped_convert`; U19): an assignment through a call that returns a reference.
//! Run by `unpopped`'s launch oracle.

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

const PRE: &str = "struct Row { int d[4]; int& operator()(int i) { return d[i]; } };\n\
    struct Cmt { int d[4]; int& operator()(int i) { /* c */ return d[i]; } };\n\
    struct Dead { int d[4]; int& operator()(int i) { return d[i]; d[0] = 1; } };\n\
    struct Bare { int d[4]; int& operator()(int i) { d[i]; } };\n\
    struct Odd { int d[4]; int& operator()(int i) { int j = i; return d[j]; } };\n\
    int& at(int* p, int i) { return p[i]; }\n\
    int& pick(int* p, int i) { return at(p, i); }\n\
    int& spin(int* p, int i) { return spin(p, i); }\n\
    int& two(int* p, int i) { int j = i; return p[j]; }\n\
    int& cmt(int* p, int i) { /* c */ return p[i]; }\n";

/// `out` (4 ints, starting `{1, 2, 3, 4}`) after `body`, or why it did not lift.
fn run(body: &str) -> Result<Vec<i32>, KernelLiftError> {
    let kernel = lift_kernel_in(
        &C,
        &format!("{PRE}void k(int* out, const float* in) {{ {body} }}"),
        "k",
        &LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])),
    )?;
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_i32(&[4], &[1, 2, 3, 4])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[2], &[0.5, 1.0])),
    ];
    run_launch(&kernel, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    Ok(o.to_f64_vec().iter().map(|&v| v as i32).collect())
}

fn check(cases: &[(&str, [i32; 4])]) {
    for (body, want) in cases {
        let got = run(body).unwrap_or_else(|e| panic!("{body}: {e:?}"));
        assert_eq!(got, want, "{body}");
    }
}

#[test]
fn an_assignment_through_a_functor_call_stores_to_the_returned_element() {
    check(&[
        (
            "Row r; r.d[1] = 0; r.d[2] = 0; r(2) = 8; r(3) = 2; r(3) += 5; r(3) -= 1; out[0] = r.d[2]; out[1] = r.d[3];",
            [8, 6, 3, 4],
        ),
        (
            "Row a; Row b; a.d[1] = 0; b.d[1] = 0; a(1) = 3; b(1) = 4; out[0] = a.d[1] * 10 + b.d[1];",
            [34, 2, 3, 4],
        ),
        (
            "Row r; r.d[3] = 0; r(1 + 2) = 5; out[0] = r.d[3];",
            [5, 2, 3, 4],
        ),
        (
            "Cmt r; r.d[2] = 0; r(2) = 6; out[0] = r.d[2];",
            [6, 2, 3, 4],
        ),
        (
            "Row r; r.d[2] = 4; r(2) *= 3; out[0] = r.d[2];",
            [12, 2, 3, 4],
        ),
        (
            "Row r; r.d[2] = 4; r(2) <<= 2; out[0] = r.d[2];",
            [16, 2, 3, 4],
        ),
        (
            "Row r; r.d[2] = 4; r(2) = in[1] * 5.0f; out[0] = r.d[2];",
            [5, 2, 3, 4],
        ),
    ]);
}

/// The right side runs first, in the caller; the call's arguments after it.
#[test]
fn the_right_side_is_evaluated_before_the_call_arguments() {
    check(&[
        (
            "Row r; r.d[1] = 0; int i = 1; r(i) = i++; out[0] = r.d[1]; out[1] = r.d[2]; out[2] = i;",
            [0, 1, 2, 4],
        ),
        (
            "Row r; r.d[1] = 0; r.d[2] = 0; int i = 1; r(i++) = 7; out[0] = r.d[1]; out[1] = r.d[2]; out[2] = i;",
            [7, 0, 2, 4],
        ),
    ]);
}

#[test]
fn a_body_that_is_not_one_return_declines_by_name() {
    let e = run("Odd r; r(2) = 8; out[0] = r.d[2];").expect_err("declines");
    assert!(
        format!("{e:?}").contains("not one `return <element>;`"),
        "{e:?}"
    );
    let e = run("int k = 1; k(out) = 3;").expect_err("declines");
    assert!(
        format!("{e:?}").contains("not one `return <element>;`"),
        "{e:?}"
    );
}

#[test]
fn a_body_with_dead_code_after_the_return_or_no_return_declines() {
    for body in [
        "Dead r; r(2) = 8; out[0] = r.d[2];",
        "Bare r; r(2) = 8; out[0] = r.d[2];",
    ] {
        let e = run(body).expect_err(body);
        assert!(
            format!("{e:?}").contains("not one `return <element>;`"),
            "{body}: {e:?}"
        );
    }
}
