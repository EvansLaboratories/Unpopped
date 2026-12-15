// SPDX-License-Identifier: MIT OR Apache-2.0
//! **U19**: a function template called without `<...>` whose type parameter a `T*` argument fixes.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch_with_subgroup;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

const ADD: &str = "template <typename T> void put(T* a, T v) { T w = v + v; *a = w; }";

fn lift(helpers: &str) -> Result<KernelFn, KernelLiftError> {
    let src = format!(
        "{helpers}
void k(float* out, const float* in) {{ put(out + threadIdx.x, in[threadIdx.x]); }}"
    );
    lift_kernel_launched(&C, &src, "k", LaunchShape::new([4, 1, 1], [1, 1, 1]))
}

fn declines(helpers: &str, why: &str) {
    match lift(helpers) {
        Err(KernelLiftError::NotYetLifted { construct, .. }) => {
            assert!(construct.contains(why), "{helpers}: {construct}");
        }
        other => panic!("{helpers}: expected a decline, got {other:?}"),
    }
}

#[test]
fn the_pointee_is_the_type() {
    // a specialisation for another type does not apply
    let k = lift(&format!(
        "{ADD}
template <> void put<double>(double* a, double v) {{ *a = v; }}"
    ))
    .expect("lifts");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[0.0; 4])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[1.5, 2.0, -3.0, 4.0])),
    ];
    run_launch_with_subgroup(&k, &mut args, None).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    assert_eq!(o.to_f64_vec(), [3.0, 4.0, -6.0, 8.0]);
}

#[test]
fn a_specialisation_for_the_deduced_type_is_the_function_called() {
    // the specialisation stores `v`, the template `v + v`; it also may come before or after the kernel's other helpers
    let k = lift(&format!(
        "{ADD}
template <> void put<float>(float* a, float v) {{ *a = v; }}"
    ))
    .expect("lifts");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[0.0; 4])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[1.5, 2.0, -3.0, 4.0])),
    ];
    run_launch_with_subgroup(&k, &mut args, None).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    assert_eq!(o.to_f64_vec(), [1.5, 2.0, -3.0, 4.0]);
}

#[test]
fn what_cpp_would_call_instead_declines() {
    declines(
        "template <typename T> void put(T* a, T v) { *a = v; }
namespace other { template <> void put<float>(float* a, float v) { *a = v + v; } }",
        "explicit specialisation",
    );
    declines(
        "template <typename T> void put(T* a, T v) { *a = same<T>(v); }",
        "naming the parameter",
    );
}

#[test]
fn a_plain_function_of_the_name_is_called_in_preference_to_the_template() {
    let k = lift(&format!(
        "{ADD}
void put(float* a, float v) {{ *a = v; }}"
    ))
    .expect("lifts");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[0.0; 4])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[1.5, 2.0, -3.0, 4.0])),
    ];
    run_launch_with_subgroup(&k, &mut args, None).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    assert_eq!(
        o.to_f64_vec(),
        [1.5, 2.0, -3.0, 4.0],
        "the template would double"
    );
}

#[test]
fn a_specialisation_for_a_type_with_two_cpp_spellings_declines() {
    // `long` and `long long` are one element type here and two types in C++, so which function is called is not known
    let src = format!(
        "{ADD}
template <> void put<long long>(long long* a, long long v) {{ *a = v; }}
void k(long long* out, const long long* in) {{ put(out + threadIdx.x, in[threadIdx.x]); }}"
    );
    let r = lift_kernel_launched(&C, &src, "k", LaunchShape::new([4, 1, 1], [1, 1, 1]));
    match r {
        Err(KernelLiftError::NotYetLifted { construct, .. }) => {
            assert!(construct.contains("explicit specialisation"), "{construct}");
        }
        other => panic!("expected a decline, got {other:?}"),
    }
}

#[test]
fn a_keyword_cast_to_the_parameter_lifts() {
    // `S` is deduced `int` and `G` `float`: the cast truncates, so a lost or wrong binding would show
    let src = "template <typename S, typename G> void put(S* a, G v) { *a = static_cast<S>(v); }
void k(int* out, const float* in) { put(out + threadIdx.x, in[threadIdx.x]); }";
    let k =
        lift_kernel_launched(&C, src, "k", LaunchShape::new([4, 1, 1], [1, 1, 1])).expect("lifts");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_i32(&[4], &[0; 4])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[1.5, 2.75, -3.5, 4.0])),
    ];
    run_launch_with_subgroup(&k, &mut args, None).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    assert_eq!(o.to_f64_vec(), [1.0, 2.0, -3.0, 4.0]);
}

#[test]
fn a_template_named_inside_a_keyword_cast_still_declines() {
    declines(
        "template <typename T> void put(T* a, T v) { *a = static_cast<wide<T>>(v); }",
        "naming the parameter",
    );
}
