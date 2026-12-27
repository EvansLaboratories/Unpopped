// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Edges of `decltype` declarations** (`kernel_body/decltype.rs`, U77): the spaced form, `decltype(auto)` of a float or in a
//! list with a parenthesised value, and the `__shared__` refusal, run by `unpopped`'s launch oracle.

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
        &format!("void k(int* out, const float* in) {{ {body} }}"),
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
fn a_spaced_decltype_and_a_float_auto_keep_their_types() {
    check(&[
        (
            "float x = 1.5f; decltype( x ) y = 2.75f; out[0] = y * 100;",
            275,
        ),
        ("int x = 1; decltype( x ) y = 2.75f; out[0] = y * 100;", 200),
        ("decltype(auto) y = 2.75f; out[0] = y * 100;", 275),
    ]);
}

#[test]
fn a_parenthesised_value_anywhere_in_the_list_declines() {
    for body in [
        "decltype(auto) a = 1, b = (2); out[0] = a + b;",
        "decltype(auto) a = (1), b = 2; out[0] = a + b;",
        "int x = 1; decltype((x)) y = x; out[0] = y;",
    ] {
        assert!(run(body).is_err(), "{body}");
    }
}

#[test]
fn a_shared_decltype_auto_declines_by_name() {
    let e = run("__shared__ decltype(auto) y = 2; out[0] = y;").expect_err("declines");
    assert!(format!("{e:?}").contains("__shared__"), "{e:?}");
}
