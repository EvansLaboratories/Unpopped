// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Edges of `kernel_body/type_traits.rs`** (`unpopped_convert`; U19): `std::is_same` and `std::is_same_v` as constants, in
//! every spelling the lift reads, through aliases, and the types it declines by name. Oracle runs.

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

const PRE: &str =
    "struct P { float x; }; struct Q { float x; };\nusing F = float;\ntypedef int I;\n";

/// The `int` that `out[0] = <expr>;` leaves in `out[0]`, or why it did not lift.
fn run(expr: &str) -> Result<i32, KernelLiftError> {
    let kernel = lift_kernel_in(
        &C,
        &format!("{PRE}void k(int* out, const float* in) {{ out[0] = {expr}; }}"),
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

#[test]
fn is_same_is_a_constant_in_every_spelling() {
    for (e, want) in [
        ("std::is_same<float, float>::value", 1),
        ("std::is_same_v<float, float>", 1),
        ("std::is_same_v<float, int>", 0),
        ("std::is_same<float, int>::value", 0),
        ("::std::is_same_v<float, float>", 1),
        ("std::is_same< float , float >::value", 1),
        ("std::is_same_v<unsigned  int, unsigned int>", 1),
        ("std::is_same_v<F, float>", 1),
        ("std::is_same_v<I, int>", 1),
        ("std::is_same_v<I, float>", 0),
        ("std::is_same_v<P, P>", 1),
        ("std::is_same_v<P, Q>", 0),
        ("std::is_same_v<float2, float2>", 1),
        ("std::is_same_v<float2, float>", 0),
        ("std::is_same_v<float, float> + std::is_same_v<int, int>", 2),
        ("std::is_same<float, float>::value && 1", 1),
        (
            "std::is_same_v<float, float> * 5 + std::is_same_v<float, int>",
            5,
        ),
    ] {
        assert_eq!(run(e).unwrap_or_else(|x| panic!("{e}: {x:?}")), want, "{e}");
    }
}

#[test]
fn an_unknown_type_or_an_ambiguous_pair_declines_by_name() {
    for (e, name) in [
        ("std::is_same_v<char, signed char>", "char"),
        ("std::is_same_v<T, float>", "`T`"),
        ("std::is_same_v<float, T>", "`T`"),
        (
            "std::is_same_v<std::pair<int, int>, float>",
            "std::pair<int, int>",
        ),
        ("std::is_same_v<unsigned int, uint32_t>", "element type"),
    ] {
        let err = format!("{:?}", run(e).expect_err(e));
        assert!(
            err.contains("NotYetLifted") && err.contains(name),
            "{e}: {err}"
        );
    }
}

#[test]
fn text_that_is_not_an_is_same_is_not_one() {
    for e in [
        "std::is_same<float, float>::type",
        "std::is_same_v<float>",
        "std::is_same<float, float>",
        "std::is_same_v<float, float>::value",
    ] {
        assert!(run(e).is_err(), "{e}");
    }
}
