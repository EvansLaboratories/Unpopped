// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A vector stored through a named cast** (`unpopped_convert`): `*reinterpret_cast<int4*>(p) = v` writes the four elements
//! at `p`; a target that itself writes, such as `a[i++]`, still declines (ROADMAP U19).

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

/// The `int` that `body` leaves in `out[0]`, or why it did not lift. `in` holds `{0.5, 1.0}`.
fn run(body: &str) -> Result<i32, KernelLiftError> {
    let kernel = lift_kernel_in(
        &C,
        &format!(
            "struct S {{ int n; int a[2]; }};\nvoid k(int* out, const float* in) {{ {body} }}"
        ),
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

fn check(cases: &[(&str, i32)]) {
    for (body, want) in cases {
        assert_eq!(
            run(body).unwrap_or_else(|e| panic!("{body}: {e:?}")),
            *want,
            "{body}"
        );
    }
}

#[test]
fn a_vector_is_stored_through_a_reinterpret_cast() {
    check(&[
        (
            "int4 v = make_int4(1, 2, 3, 4); int a[8] = {0}; *reinterpret_cast<int4*>(a) = v; out[0] = a[0] * 1000 + a[3];",
            1004,
        ),
        (
            "int4 v = make_int4(1, 2, 3, 4); int a[8] = {0}; *reinterpret_cast<int4*>(a + 4) = v; out[0] = a[4] * 1000 + a[7];",
            1004,
        ),
        (
            "int4 v = make_int4(1, 2, 3, 4); int a[8] = {0}; reinterpret_cast<int4*>(a)[1] = v; out[0] = a[4] * 1000 + a[7];",
            1004,
        ),
    ]);
}

#[test]
fn a_target_that_writes_still_declines() {
    let body = "int4 v = make_int4(1, 2, 3, 4); int a[12] = {0}; int i = 0; reinterpret_cast<int4*>(a)[i++] = v; out[0] = i;";
    assert!(run(body).is_err());
}
