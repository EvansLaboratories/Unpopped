// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A loop bound read through another name for the object the loop writes** (U77): two reference parameters, or a reference
//! and a pointer, on one local. C reads the bound on every iteration, so each loop here runs once or declines. Oracle runs.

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

fn lift(src: &str) -> Result<unpopped::kernel::KernelFn, String> {
    let ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    lift_kernel_in(&C, src, "k", &ctx).map_err(|e| format!("{e:?}"))
}

fn run(src: &str) -> Vec<f64> {
    let k = lift(src).unwrap_or_else(|e| panic!("{e}: {src}"));
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[9.0; 4]))];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

#[test]
fn a_bound_through_another_name_in_every_loop_form() {
    // (parameters, the caller's local, the arguments, the bound, the write)
    let cases = [
        ("int& a, int& b", "int n = 3;", "n, n", "a", "b = 1;"),
        ("const int& a, int& b", "int n = 3;", "n, n", "a", "b = 1;"),
        ("P& a, P& b", "P v; v.n = 3;", "v, v", "a.n", "b.n = 1;"),
        (
            "const P& a, P& b",
            "P v; v.n = 3;",
            "v, v",
            "a.n",
            "b.n = 1;",
        ),
        (
            "const int& a, P& b",
            "P v; v.n = 3;",
            "v.n, v",
            "a",
            "b.n = 1;",
        ),
        (
            "const int& a, int* b",
            "int n = 3;",
            "n, &n",
            "a",
            "*b = 1;",
        ),
        (
            "P& a, Q& b",
            "Q w; w.p.n = 3;",
            "w.p, w",
            "a.n",
            "b.p.n = 1;",
        ),
        (
            "Q& a, P& b",
            "Q w; w.p.n = 3;",
            "w, w.p",
            "a.p.n",
            "b.n = 1;",
        ),
        (
            "const int& a, int2& b",
            "int2 v; v.x = 3;",
            "v.x, v",
            "a",
            "b.x = 1;",
        ),
    ];
    for (params, local, args, bound, write) in cases {
        for (head, tail) in [
            ("for (int i = 0; i < B; ++i) {", "}"),
            ("#pragma unroll\n for (int i = 0; i < B; ++i) {", "}"),
            ("int i = 0; while (i < B) {", "++i; }"),
            ("int i = 0; do {", "++i; } while (i < B);"),
        ] {
            let (head, tail) = (head.replace('B', bound), tail.replace('B', bound));
            let src = format!(
                "struct P {{ int n; int s; }}; struct Q {{ P p; }};\n void f(float* out, {params}) {{ {head} {write} out[i] = 7.0f; {tail} }}\n void k(float* out) {{ {local} f(out, {args}); }}"
            );
            // a counted `for` declines a bound the loop assigns; with a pointer the bound is a load, which the general loop reads
            if head.contains("for (") && !params.contains('*') {
                let e = lift(&src).expect_err(&src);
                assert!(e.contains("a variable the function assigns"), "{src}: {e}");
            } else {
                assert_eq!(run(&src), vec![7.0, 9.0, 9.0, 9.0], "{src}");
            }
        }
    }
}

#[test]
fn a_reference_to_a_local_whose_address_is_taken_is_that_local() {
    for kind in ["const int&", "int&"] {
        let src = format!(
            "void f(float* out, {kind} a, int* b) {{ *b = 1; out[0] = (float)a; }}\n void k(float* out) {{ int n = 3; f(out, n, &n); out[1] = (float)n; }}"
        );
        assert_eq!(run(&src)[..2], [1.0, 1.0], "{src}");
    }
}

#[test]
fn a_reference_to_a_vector_lane_is_that_lane() {
    for (b, write, take) in [
        ("int2& b", "b.y = 1;", "v"),
        ("int* b", "b[1] = 1;", "(int*)&v"),
    ] {
        let src = format!(
            "void f(float* out, const int& a, {b}) {{ {write} out[0] = (float)a; }}
 void k(float* out) {{ int2 v = make_int2(5, 3); f(out, v.y, {take}); }}"
        );
        assert_eq!(run(&src)[..1], [1.0], "{src}");
    }
}
