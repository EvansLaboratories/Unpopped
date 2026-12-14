// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`decltype(S::f())` as a type** (`unpopped_convert`): the declared return type of a static member function with no
//! argument, as in `using Acc = decltype(F::init());` (ROADMAP U19).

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
const HELPERS: &str = "\
struct Sum { static float init() { return 0.5f; } static int fin(int a) { return a; } };\n\
template <typename F> int fold(int x) { using Acc = decltype(F::init()); Acc a = F::init(); a += x; return a * 10; }\n\
";

fn run(body: &str) -> Result<i32, KernelLiftError> {
    let kernel = lift_kernel_in(
        &C,
        &format!("{HELPERS}void k(int* out, const float* in) {{ {body} }}"),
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
fn a_call_with_no_argument_names_its_return_type() {
    check(&[
        ("out[0] = fold<Sum>(2);", 25),
        (
            "using A = decltype(Sum::init()); A a = 2.75f; out[0] = a * 4;",
            11,
        ),
        ("decltype(Sum::init()) a = 2.75f; out[0] = a * 4;", 11),
    ]);
}

#[test]
fn a_call_with_an_argument_declines() {
    assert!(run("using A = decltype(Sum::fin(0)); A a = 2; out[0] = a;").is_err());
}
