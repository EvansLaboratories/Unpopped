// SPDX-License-Identifier: MIT OR Apache-2.0
//! Template deduction edges (U19): the C++ type a call deduces, and which definition it picks. Oracle runs.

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

fn lift(helpers: &str, body: &str) -> Result<KernelFn, KernelLiftError> {
    lift_kernel_launched(
        &C,
        &format!("{helpers} void k(float* out, const float* in) {{ {body} }}"),
        "k",
        LaunchShape::new([1, 1, 1], [1, 1, 1]),
    )
}

/// What `body` leaves in `out[0]`, with `in[0]` holding 5.
fn written(helpers: &str, body: &str) -> f64 {
    let k = lift(helpers, body).unwrap_or_else(|e| panic!("{helpers} {body}: {e:?}"));
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[5.0])),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("not a buffer")
    };
    o.to_f64_vec()[0]
}

#[test]
fn a_comment_in_the_formals_does_not_shift_the_arguments() {
    let h = "template <typename T> float f(/* first */ T x, T y) { return x - y; }";
    assert_eq!(written(h, "out[0] = f(in[0], 2.0f);"), 3.0);
}

/// `0 - x` in the deduced type: unsigned wraps, `int` does not.
const NEGATED: &str = "template <typename T> float f(T x) { T y = 0; y -= x; return y; }";

#[test]
fn an_unsigned_literal_deduces_unsigned() {
    assert_eq!(written(NEGATED, "out[0] = f(3u);"), 4_294_967_296.0);
    assert_eq!(written(NEGATED, "out[0] = f(3);"), -3.0);
}

#[test]
fn a_literal_past_int_is_not_deduced_as_int() {
    lift(NEGATED, "out[0] = f(3000000000);").expect_err("C++ deduces `long` here");
}

#[test]
fn a_written_value_has_the_type_of_its_parameter() {
    let h = "template <unsigned N> float f(float x) { return (0 - N) > 0 ? x : -x; }";
    assert_eq!(written(h, "out[0] = f<1>(in[0]);"), 5.0);
}

#[test]
fn a_vector_pointer_does_not_deduce_its_element() {
    let h = "template <typename T> float f(T* p) { return sizeof(T); }";
    lift(h, "out[0] = f((float4*)in);").expect_err("T is `float4`, not `float`");
}

#[test]
fn a_bool_element_is_not_deduced_as_a_byte() {
    let h = "template <typename T> float f(T x) { T y = 2; return y; }";
    let body = "volatile bool b[1]; b[0] = true; out[0] = f(b[0]);";
    if lift(h, body).is_ok() {
        assert_eq!(written(h, body), 1.0);
    }
}

#[test]
fn a_local_in_memory_and_a_reference_still_deduce() {
    let h = "template <typename T> float f(T x) { return x * 2; }";
    let body = "float v = in[0]; float* p = &v; out[0] = f(v);";
    assert_eq!(written(h, body), 10.0);
    let body = "const float& r = in[0]; out[0] = f(r);";
    assert_eq!(written(h, body), 10.0);
}

#[test]
fn is_same_of_the_deduced_type_is_read() {
    let h = "template <typename T> float f(T x) { return std::is_same<T, float>::value ? x : -x; }";
    assert_eq!(written(h, "out[0] = f(in[0]);"), 5.0);
    assert_eq!(written(h, "out[0] = f(3);"), -3.0);
}

/// In either order of definition: C++ picks by the arguments, not by which comes last.
#[test]
fn a_written_argument_list_passes_over_the_plain_function() {
    let plain = "float f(float x) { return 1.0f; }";
    let generic = "template <typename T> float f(T x) { return 2.0f; }";
    for h in [format!("{plain} {generic}"), format!("{generic} {plain}")] {
        assert_eq!(written(&h, "out[0] = f<float>(in[0]);"), 2.0, "{h}");
        assert_eq!(written(&h, "out[0] = f(in[0]);"), 1.0, "{h}");
    }
}

#[test]
fn written_arguments_pick_the_template_the_call_arguments_fit() {
    let int = "template <int N> float f(int x) { return 10.0f * N; }";
    let float = "template <int N> float f(float x) { return 20.0f * N; }";
    for h in [format!("{int} {float}"), format!("{float} {int}")] {
        assert_eq!(written(&h, "out[0] = f<1>(in[0]);"), 20.0, "{h}");
        assert_eq!(written(&h, "out[0] = f<2>(3);"), 20.0, "{h}");
        assert_eq!(
            written(&h, "f<1>(in[0]); out[0] = f<3>(in[0]);"),
            60.0,
            "{h}"
        );
    }
}

#[test]
fn one_type_parameter_does_not_take_a_scalar_and_a_struct() {
    let h = "struct S { float a; }; \
        template <typename T> float f(T x, T y) { return 1.0f; } \
        template <typename T, typename U> float f(T x, U y) { return 2.0f; }";
    let body = "S s; s.a = 1.0f; out[0] = f(in[0], s);";
    assert_eq!(written(h, body), 2.0);
}

#[test]
fn overloads_of_different_arity_keep_their_own_bodies() {
    let h = "template <int N> float f(float x) { return x * N; } \
        template <int N> float f(float x, float y) { return x + y + N; }";
    let body = "out[0] = f<2>(in[0]) + 100.0f * f<2>(in[0], 1.0f);";
    assert_eq!(written(h, body), 810.0);
}

#[test]
fn a_written_argument_list_passes_over_a_plain_member() {
    let h = "struct S { float f(float x) { return 1.0f; } \
        template <typename T> float f(T x) { return 2.0f; } };";
    assert_eq!(written(h, "S s; out[0] = s.f<float>(in[0]);"), 2.0);
    assert_eq!(written(h, "S s; out[0] = s.f(in[0]);"), 1.0);
}
