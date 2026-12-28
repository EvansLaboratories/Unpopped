// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`v[i]` through a struct's `operator[]`** (U38b): a method of one `return <element>;` names the element, for a read, a write
//! and a compound assignment. Oracle runs against Rust references.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src.replace("__device__", "          "), None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(src: &str) -> Result<KernelFn, KernelLiftError> {
    lift_kernel_launched(&C, src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn run(src: &str) -> Vec<f64> {
    let k = lift(src).unwrap();
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[8], &[0.0; 8])),
        KernelArg::Buffer(TypedBuffer::from_f32(
            &[8],
            &[1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5],
        )),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

const VEC: &str = "template <typename T, int n> struct vec_t;\n\
    template <int n> struct vec_t<float, n> { float4 data[n / 4];\n\
      __device__ float& operator[](size_t i) { return ((float*)(data))[i]; }\n\
      __device__ void load(const float* p) { for (int i = 0; i < n / 4; ++i) data[i] = ((float4*)p)[i]; }\n\
      __device__ void store(float* p) const { for (int i = 0; i < n / 4; ++i) ((float4*)p)[i] = data[i]; } };\n";

#[test]
fn an_element_of_a_vector_array_struct_is_read_written_and_accumulated() {
    let src = format!(
        "{VEC}void k(float* out, const float* in) {{ vec_t<float, 8> v; v.load(in); \
         for (int i = 0; i < 8; ++i) v[i] = v[i] * 2.0f; v[5] += 1.0f; v.store(out); }}"
    );
    let want: Vec<f64> = (0..8)
        .map(|i| (f64::from(i) + 1.5) * 2.0 + f64::from(u8::from(i == 5)))
        .collect();
    assert_eq!(run(&src), want);
}

#[test]
fn a_method_body_that_is_not_one_element_declines_by_name() {
    let src = "struct V { float d[4]; __device__ float& operator[](int i) { i = 0; return d[i]; } };\n\
               void k(float* out, const float* in) { V v; v[1] = in[0]; out[0] = v[1]; }";
    let error = format!("{:?}", lift(src).expect_err("declines"));
    assert!(error.contains("V::operator[]"), "{error}");
}

#[test]
fn a_struct_without_the_operator_declines_by_name() {
    let src = "struct V { float d[4]; };\nvoid k(float* out, const float* in) { V v; v[1] = in[0]; out[0] = 1.0f; }";
    let error = format!("{:?}", lift(src).expect_err("declines"));
    assert!(error.contains("no `operator[]`"), "{error}");
}

#[test]
fn a_return_type_that_would_convert_the_element_declines_by_name() {
    let src = "struct V { float d[4]; __device__ int operator[](int i) { return d[i]; } };\n\
               void k(float* out, const float* in) { V v; v.d[1] = in[0]; out[0] = v[1]; }";
    let error = format!("{:?}", lift(src).expect_err("declines"));
    assert!(error.contains("return type"), "{error}");
}

#[test]
fn a_return_of_something_that_is_no_element_names_the_operator() {
    let src = "struct V { float d[4]; __device__ float operator[](int i) { return d[i] + 1.0f; } };\n\
               void k(float* out, const float* in) { V v; v.d[1] = in[0]; out[0] = v[1]; }";
    let error = format!("{:?}", lift(src).expect_err("declines"));
    assert!(error.contains("returned by `V::operator[]`"), "{error}");
}

#[test]
fn a_const_reference_or_auto_return_of_the_element_reads_it() {
    for head in [
        "const float& operator[](int i) const",
        "auto operator[](int i)",
        "float operator[](int i)",
    ] {
        let src = format!(
            "struct V {{ float d[4]; __device__ {head} {{ return d[i]; }} }};\n\
             void k(float* out, const float* in) {{ V v; v.d[1] = in[0]; out[0] = v[1]; }}"
        );
        assert_eq!(run(&src)[0], 1.5, "{head}");
    }
}
