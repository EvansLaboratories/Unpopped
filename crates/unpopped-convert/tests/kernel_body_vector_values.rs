// SPDX-License-Identifier: MIT OR Apache-2.0
//! Vector values from a helper that returns a vector, a cast to the same vector type, and `?:` between vectors.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src.replace("__shared__", "static    "), None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

const HELPERS: &str = "template <typename T> T one_T() { return (T)1; } \
    template <> cuFloatComplex one_T<cuFloatComplex>() { return make_cuFloatComplex(1.0f, 0.0f); } \
    static cuFloatComplex mul(cuFloatComplex a, cuFloatComplex b) { return cuCmulf(a, b); } ";

fn lift(body: &str) -> Result<KernelFn, KernelLiftError> {
    let src = format!("{HELPERS} void k(float* out, const float* in) {{ {body} }}");
    lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

/// The two lanes of `v` after `body`, with `in = [2, 3, 5, 7]`.
fn run(body: &str) -> Vec<f64> {
    run_with(HELPERS, body)
}

fn run_with(helpers: &str, body: &str) -> Vec<f64> {
    let src = format!(
        "{helpers} void k(float* out, const float* in) {{ {body} out[0] = v.x; out[1] = v.y; }}"
    );
    exec(&lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1])).unwrap())
}

/// `out` after a run of `k` with `in = [2, 3, 5, 7]`.
fn exec(k: &KernelFn) -> Vec<f64> {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[2], &[0.0; 2])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[2.0, 3.0, 5.0, 7.0])),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

const AB: &str = "cuFloatComplex a = make_cuFloatComplex(in[0], in[1]); cuFloatComplex b = make_cuFloatComplex(in[2], in[3]); ";

#[test]
fn a_helper_that_returns_a_vector() {
    assert_eq!(
        run("cuFloatComplex v = one_T<cuFloatComplex>();"),
        [1.0, 0.0]
    );
    // (2 + 3i)(5 + 7i) = -11 + 29i
    assert_eq!(
        run(&format!("{AB} cuFloatComplex v = mul(a, b);")),
        [-11.0, 29.0]
    );
    // the parameters are copies of the arguments, also when the result goes back into one of them
    assert_eq!(
        run(&format!("{AB} a = mul(b, a); cuFloatComplex v = a;")),
        [-11.0, 29.0]
    );
}

#[test]
fn a_cast_to_the_same_vector_type_is_the_value() {
    assert_eq!(
        run(&format!("{AB} cuFloatComplex v = (cuFloatComplex)b;")),
        [5.0, 7.0]
    );
}

#[test]
fn a_conditional_between_vectors_takes_one_arm() {
    for (flag, want) in [("in[0] > 0.0f", [2.0, 3.0]), ("in[0] < 0.0f", [5.0, 7.0])] {
        assert_eq!(
            run(&format!("{AB} cuFloatComplex v = ({flag}) ? a : b;")),
            want,
            "{flag}"
        );
    }
}

#[test]
fn a_helper_of_another_vector_type_declines() {
    for body in [
        "cuFloatComplex v = (cuDoubleComplex)make_cuFloatComplex(1.0f, 2.0f);",
        "cuDoubleComplex v = one_T<cuFloatComplex>();",
    ] {
        assert!(
            matches!(lift(body), Err(KernelLiftError::NotYetLifted { .. })),
            "{body}"
        );
    }
}

#[test]
fn a_helper_with_statements_that_returns_a_vector() {
    // two statements before the `return`: the parameters are copies, so writing one leaves the caller's vector alone
    let swap = "static cuFloatComplex swap(cuFloatComplex a) { float x = a.x; a.x = a.y; a.y = x; return a; }";
    let k = format!("{swap} {HELPERS}");
    for (body, want) in [
        ("cuFloatComplex v = swap(a);", [3.0, 2.0]),
        (
            "cuFloatComplex w = swap(a); cuFloatComplex v = a;",
            [2.0, 3.0],
        ),
        ("a = swap(swap(swap(a))); cuFloatComplex v = a;", [3.0, 2.0]),
    ] {
        assert_eq!(run_with(&k, &format!("{AB} {body}")), want, "{body}");
    }
}

#[test]
fn a_vector_return_from_a_branch_or_a_loop() {
    let pick = "static cuFloatComplex pick(cuFloatComplex a, cuFloatComplex b, float s) { \
        if (s > 0.0f) { return a; } return b; }";
    let first = "static cuFloatComplex first(cuFloatComplex a, cuFloatComplex b, int n) { \
        for (int i = 0; i < 4; ++i) { if (i == n) { return a; } } return b; }";
    let k = format!("{pick} {first} {HELPERS}");
    for (body, want) in [
        ("cuFloatComplex v = pick(a, b, in[0]);", [2.0, 3.0]),
        ("cuFloatComplex v = pick(a, b, -in[0]);", [5.0, 7.0]),
        ("cuFloatComplex v = first(a, b, (int)in[0]);", [2.0, 3.0]),
        ("cuFloatComplex v = first(a, b, (int)in[3]);", [5.0, 7.0]),
    ] {
        assert_eq!(run_with(&k, &format!("{AB} {body}")), want, "{body}");
    }
}

#[test]
fn a_templated_helper_that_reduces_vectors_in_shared_memory() {
    let reduce = "template <typename A> A add_T(A a, A b) { return a + b; } \
        template <> cuFloatComplex add_T<cuFloatComplex>(cuFloatComplex a, cuFloatComplex b) { return cuCaddf(a, b); } \
        template <typename A> A block_sum(A val, A* scratch, int tid, int n) { \
            scratch[tid] = val; __syncthreads(); \
            for (int stride = n / 2; stride > 0; stride >>= 1) { \
                if (tid < stride) { scratch[tid] = add_T<A>(scratch[tid], scratch[tid + stride]); } \
                __syncthreads(); } \
            return scratch[0]; }";
    let src = format!(
        "{reduce} void k(float* out, const float* in) {{ \
            __shared__ cuFloatComplex s[4]; int tid = threadIdx.x; \
            cuFloatComplex a = make_cuFloatComplex(in[tid], in[tid] + 1.0f); \
            cuFloatComplex v = block_sum<cuFloatComplex>(a, s, tid, 4); \
            if (tid == 0) {{ out[0] = v.x; out[1] = v.y; }} }}"
    );
    let k = lift_kernel_launched(&C, &src, "k", LaunchShape::new([4, 1, 1], [1, 1, 1])).unwrap();
    assert_eq!(exec(&k), [17.0, 21.0]);
}

#[test]
fn a_discarded_vector_result_and_a_pointer_of_another_lane_count() {
    let put =
        "static cuFloatComplex put(cuFloatComplex* s, cuFloatComplex a) { s[0] = a; return a; }";
    let k = format!("{put} {HELPERS}");
    let body = "__shared__ cuFloatComplex s[1]; put(s, a); cuFloatComplex v = s[0];";
    assert_eq!(run_with(&k, &format!("{AB} {body}")), [2.0, 3.0]);
    let src = format!(
        "{k} void k(float* out) {{ float s[2]; put(s, make_cuFloatComplex(1.0f, 2.0f)); out[0] = s[0]; }}"
    );
    let e = lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]));
    assert!(
        matches!(&e, Err(KernelLiftError::NotYetLifted { construct, .. }) if construct.contains("F32* to F32x2*")),
        "{e:?}"
    );
}
