// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Edges of a source's own operators on CUDA vector types** (round 28): which definitions are free operators, how an operand's
//! type picks the overload, and which compound operators write their target. Run by `unpopped`'s launch oracle.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut b = src.to_string();
    for q in [
        "__host__",
        "__device__",
        "__forceinline__",
        "__global__",
        "__shared__",
    ] {
        b = b.replace(q, &" ".repeat(q.len()));
    }
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(b, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(src: &str) -> Result<KernelFn, KernelLiftError> {
    lift_kernel_launched(&C, src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

const IN: [f32; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

fn run(k: &KernelFn, outs: usize) -> Vec<f64> {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[outs as i64], &vec![0.0; outs])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[8], &IN)),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

fn pairs(want: &[(f32, f32)]) -> Vec<f64> {
    want.iter()
        .flat_map(|&(x, y)| [f64::from(x), f64::from(y)])
        .collect()
}

fn input(i: usize) -> (f32, f32) {
    (IN[2 * i], IN[2 * i + 1])
}

fn declined(src: &str) -> String {
    format!("{:?}", lift(src).expect_err("declines"))
}

const NO_OPERATOR: &str = "neither `make_<type>(...)` nor a vector local";
const ADD: &str = "__device__ float2 operator+(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }\n";
const SUM: &str = "void k(float2* out, const float2* in) { out[0] = in[0] + in[1]; }";

fn sum_of(src: &str) -> Vec<f64> {
    run(&lift(src).expect("lifts"), 8)
}

fn lane_sum() -> Vec<f64> {
    let (a, b) = (input(0), input(1));
    pairs(&[(a.0 + b.0, a.1 + b.1), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)])
}

#[test]
fn a_member_or_template_operator_is_not_a_free_one() {
    let member = format!("struct S {{ {ADD} }};\n{SUM}");
    assert!(declined(&member).contains(NO_OPERATOR));
    let template = format!("template <class T> {ADD}{SUM}");
    assert!(declined(&template).contains(NO_OPERATOR));
}

#[test]
fn an_operator_written_with_a_space_and_a_comment_in_its_parameters_is_read() {
    let spaced = ADD.replace("operator+", "operator +");
    assert_eq!(sum_of(&format!("{spaced}{SUM}")), lane_sum());
    let commented = ADD.replace("float2 a,", "float2 a /* first */,");
    assert_eq!(sum_of(&format!("{commented}{SUM}")), lane_sum());
}

#[test]
fn an_operator_returning_another_vector_type_is_not_the_one_for_a_float2() {
    let wide = "__device__ float4 operator+(float2 a, float2 b) { return make_float4(a.x, a.y, b.x, b.y); }\n";
    let e = declined(&format!("{wide}{SUM}"));
    assert!(e.contains(NO_OPERATOR), "{e}");
}

const COMPOUND_PRELUDE: &str = "\
__device__ float2 operator+(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
__device__ float2& operator+=(float2& a, const float2& b) { a.x += b.x; a.y += b.y; return a; }
";

#[test]
fn a_const_first_parameter_is_not_a_compound_operator() {
    let e = declined(
        "__device__ float2& operator+=(const float2& a, const float2& b) { return a; }\n\
         void k(float2* out, const float2* in) { float2 s = in[0]; s += in[1]; out[0] = s; }",
    );
    assert!(e.contains("a compound assignment to a whole vector"), "{e}");
}

#[test]
fn only_the_writing_overload_is_a_compound_operator_when_two_are_named() {
    let both = format!(
        "__device__ float2 operator+=(float2 a, float2 b) {{ return a; }}\n{COMPOUND_PRELUDE}\
         void k(float2* out, const float2* in) {{ float2 s = in[0]; s += in[1]; out[0] = s; }}"
    );
    assert_eq!(sum_of(&both), lane_sum());
}

#[test]
fn a_compound_assignment_takes_a_vector_sum_as_its_right_hand_side() {
    let k = lift(&format!(
        "{COMPOUND_PRELUDE}void k(float2* out, const float2* in) {{ float2 s = in[0]; s += in[1] + in[2]; out[0] = s; }}"
    ))
    .expect("lifts");
    let (a, b, c) = (input(0), input(1), input(2));
    let want = [
        (a.0 + (b.0 + c.0), a.1 + (b.1 + c.1)),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
    ];
    assert_eq!(run(&k, 8), pairs(&want));
}

#[test]
fn a_volatile_operator_declines_by_name() {
    let e = declined(&format!(
        "__device__ float2 operator+(float2 a, float2 b) {{ volatile float t = a.x; return make_float2(t + b.x, a.y + b.y); }}\n{SUM}"
    ));
    assert!(e.contains("volatile"), "{e}");
}

#[test]
fn division_and_both_minus_operators_are_read() {
    let k = lift(
        "__device__ float2 operator/(float2 a, float s) { return make_float2(a.x / s, a.y / s); }\n\
         __device__ float2 operator-(float2 a) { return make_float2(-a.y, -a.x); }\n\
         __device__ float2 operator-(float2 a, float2 b) { return make_float2(a.x - b.x, a.y - b.y); }\n\
         void k(float2* out, const float2* in) { out[0] = in[0] / 2.0f; out[1] = -in[1]; out[2] = in[2] - in[3]; }",
    )
    .expect("lifts");
    let (a, b, c, d) = (input(0), input(1), input(2), input(3));
    let want = [
        (a.0 / 2.0, a.1 / 2.0),
        (-b.1, -b.0),
        (c.0 - d.0, c.1 - d.1),
        (0.0, 0.0),
    ];
    assert_eq!(run(&k, 8), pairs(&want));
}

const TYPED: &str = "\
__device__ float2 operator*(float s, float2 a) { return make_float2(s * a.x, s * a.y); }
__device__ float2 operator*(float2 a, float s) { return make_float2(a.x * s + 1.0f, a.y * s + 1.0f); }
__device__ float2 operator*(float2 a, float2 b) { return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
__device__ float2 operator-(float2 a) { return make_float2(-a.y, -a.x); }
__device__ float2 twice(float2 v) { return make_float2(2.0f * v.x, 2.0f * v.y); }
";

fn typed(body: &str) -> Vec<f64> {
    run(
        &lift(&format!(
            "{TYPED}void k(float2* out, const float2* in) {{ {body} }}"
        ))
        .expect("lifts"),
        10,
    )
}

fn times(a: (f32, f32), b: (f32, f32)) -> (f32, f32) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

#[test]
fn a_literal_and_a_lane_are_scalars_when_the_overload_is_chosen() {
    let got = typed("out[0] = in[0] * 2.0f; out[1] = in[0] * in[1].x;");
    let (a, b) = (input(0), input(1));
    let want = [
        (a.0 * 2.0 + 1.0, a.1 * 2.0 + 1.0),
        (a.0 * b.0 + 1.0, a.1 * b.0 + 1.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
    ];
    assert_eq!(got, pairs(&want));
}

#[test]
fn a_helper_call_a_scalar_product_and_a_negation_each_have_the_type_of_their_value() {
    let got = typed(
        "out[0] = twice(in[0]) * in[1]; out[1] = (in[0].x * 2.0f) * in[1]; out[2] = (-in[0]) * in[1];",
    );
    let (a, b) = (input(0), input(1));
    let want = [
        times((2.0 * a.0, 2.0 * a.1), b),
        (a.0 * 2.0 * b.0, a.0 * 2.0 * b.1),
        times((-a.1, -a.0), b),
        (0.0, 0.0),
        (0.0, 0.0),
    ];
    assert_eq!(got, pairs(&want));
}
