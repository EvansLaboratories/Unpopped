// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Helpers that return a CUDA vector** (`float2 f(...)`, `cuFloatComplex f(...)`), including a function template whose `T` is
//! a vector deduced from its arguments (a vector local, an element of a vector pointer, `make_float2(...)`), and the batched
//! ormqr reduction over `cuFloatComplex`. Run by `unpopped`'s launch oracle against Rust references.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{
    Frontend, KernelLiftError, LiftContext, lift_kernel_in, lift_kernel_launched,
};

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

#[test]
fn a_helper_returning_float2_is_called_in_a_loop() {
    let k = lift(
        "__device__ float2 swap_add(float2 v, float a) { return make_float2(v.y, v.x + a); }\n\
         void k(float2* out, const float2* in) { for (int i = 0; i < 4; ++i) { out[i] = swap_add(in[i], 10.0f); } }",
    )
    .expect("lifts");
    let want: Vec<(f32, f32)> = (0..4).map(|i| (IN[2 * i + 1], IN[2 * i] + 10.0)).collect();
    assert_eq!(run(&k, 8), pairs(&want));
}

#[test]
fn a_helper_returning_a_complex_value() {
    let k = lift(
        "__device__ cuFloatComplex sq(cuFloatComplex a) { return cuCmulf(a, a); }\n\
         void k(cuFloatComplex* z, const cuFloatComplex* a) { for (int i = 0; i < 4; ++i) { z[i] = sq(a[i]); } }",
    )
    .expect("lifts");
    let want: Vec<(f32, f32)> = (0..4)
        .map(|i| {
            let (x, y) = (IN[2 * i], IN[2 * i + 1]);
            (x * x - y * y, 2.0 * x * y)
        })
        .collect();
    assert_eq!(run(&k, 8), pairs(&want));
}

#[test]
fn a_helper_with_a_local_vector_and_a_loop() {
    let k = lift(
        "__device__ float2 F(float2 a, float2 b) { float2 r = make_float2(0.0f, 0.0f); for (int i = 0; i < 3; ++i) { r.x += a.x; r.y += b.y; } return r; }\n\
         void k(float2* out, const float2* in) { out[0] = F(in[0], in[1]); }",
    )
    .expect("lifts");
    assert_eq!(&run(&k, 8)[..2], &[3.0, 12.0]);
}

/// The two-argument vector kernel with `helper` defined first; `out[0]` is the helper's result.
fn two(helper: &str, call: &str) -> Result<Vec<f64>, KernelLiftError> {
    let k = lift(&format!(
        "{helper}\nvoid k(float2* out, const float2* in) {{ float2 a = in[0]; {call} }}"
    ))?;
    Ok(run(&k, 8)[..2].to_vec())
}

#[test]
fn a_template_helper_deduces_a_vector_from_its_arguments() {
    let add = "template <typename T> __device__ T F(T a, T b) { return make_float2(a.x + b.x, a.y + b.y); }";
    let local = "template <typename T> __device__ T F(T a, T b) { T r; r.x = a.x + b.x; r.y = a.y + b.y; return r; }";
    for helper in [add, local] {
        // the arguments: two elements of a vector pointer, a vector local with a `make_float2`, a vector local with an element
        for (call, want) in [
            ("out[0] = F(in[0], in[1]);", [4.0, 6.0]),
            ("out[0] = F(a, make_float2(10.0f, 20.0f));", [11.0, 22.0]),
            ("out[0] = F(a, in[1]);", [4.0, 6.0]),
            (
                "out[0] = F(make_float2(1.0f, 2.0f), make_float2(10.0f, 20.0f));",
                [11.0, 22.0],
            ),
        ] {
            assert_eq!(two(helper, call).expect("lifts"), want, "{call}");
        }
    }
}

#[test]
fn a_template_that_deduces_two_types_declines() {
    let helper = "template <typename T> __device__ T F(T a, T b) { return a; }";
    let r = two(helper, "out[0] = F(a, 1.0f);");
    assert!(
        matches!(r, Err(KernelLiftError::NotYetLifted { .. })),
        "{r:?}"
    );
}

#[test]
fn a_scalar_template_still_deduces_a_scalar() {
    let k = lift(
        "template <typename T> __device__ T twice(T a) { return a + a; }\n\
         void k(float* out, const float* in) { out[0] = twice(in[0]); out[1] = twice(in[3]); }",
    )
    .expect("lifts");
    assert_eq!(&run(&k, 8)[..2], &[2.0, 8.0]);
}

#[test]
fn a_scalar_element_of_a_pointer_local_deduces_a_scalar() {
    let k = lift(
        "template <typename T> __device__ T twice(T a) { return a + a; }\n\
         void k(float* out, const float* in) { const float* p = in + 1; out[0] = twice(p[0]); out[1] = twice(p[2]); }",
    )
    .expect("lifts");
    assert_eq!(&run(&k, 8)[..2], &[4.0, 8.0]);
}

#[test]
fn the_ormqr_block_reduction_over_complex_values() {
    let src = "template <typename T> __device__ T add_T(T a, T b) { return a + b; }\n\
template <> __device__ cuFloatComplex add_T<cuFloatComplex>(cuFloatComplex a, cuFloatComplex b) { return cuCaddf(a, b); }\n\
template <typename T> __device__ T zero_T() { return (T)0; }\n\
template <> __device__ cuFloatComplex zero_T<cuFloatComplex>() { return make_cuFloatComplex(0.0f, 0.0f); }\n\
template <typename A> __device__ inline A block_sum_reduce(A val, A* scratch, int tid, int bs) {\n\
  scratch[tid] = val; __syncthreads();\n\
  for (int stride = bs / 2; stride > 0; stride >>= 1) { if (tid < stride) { scratch[tid] = add_T<A>(scratch[tid], scratch[tid + stride]); } __syncthreads(); }\n\
  return scratch[0];\n}\n\
template <typename T, typename A>\n__global__ void k(T* out, const T* in) {\n\
  extern __shared__ unsigned char shared_raw[];\n  A* red = reinterpret_cast<A*>(shared_raw);\n  int tid = threadIdx.x;\n\
  A partial = zero_T<A>();\n  partial = add_T<A>(partial, (A)in[tid]);\n\
  A s = block_sum_reduce<A>(partial, red, tid, 4);\n  if (tid == 0) { out[0] = s; }\n}";
    let mut ctx =
        LiftContext::new(LaunchShape::new([4, 1, 1], [1, 1, 1])).with_dynamic_shared_bytes(64);
    ctx.type_args.push(("T".into(), "cuFloatComplex".into()));
    ctx.type_args.push(("A".into(), "cuFloatComplex".into()));
    let k = lift_kernel_in(&C, src, "k", &ctx).expect("lifts");
    // four complex values (1+2i) ... (7+8i) sum to 16 + 20i, in thread 0
    assert_eq!(&run(&k, 2)[..2], &[16.0, 20.0]);
}

#[test]
fn a_qualified_call_of_a_helper_returning_a_vector() {
    let helpers = "namespace ns { namespace inner {\n\
__device__ float2 add2(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }\n\
} }\n";
    for call in [
        "ns::inner::add2(in[0], in[1])",
        "inner::add2(in[0], in[1])",
        "::ns::inner::add2(in[0], in[1])",
    ] {
        let k = lift(&format!(
            "{helpers}void k(float2* out, const float2* in) {{ out[0] = {call}; }}"
        ))
        .expect("lifts");
        assert_eq!(&run(&k, 8)[..2], &[4.0, 6.0], "{call}");
    }
}

/// Two `__half2` values, 1 and 2 in the first, 3 and 4 in the second, as half-precision bits.
fn halves() -> Vec<KernelArg> {
    let bits = [0x3C00u16, 0x4000, 0x4200, 0x4400];
    vec![
        KernelArg::Buffer(TypedBuffer::from_f16_bits(&[4], &[0; 4])),
        KernelArg::Buffer(TypedBuffer::from_f16_bits(&[4], &bits)),
    ]
}

#[test]
fn qualified_packed_half_helpers_lift() {
    let helpers = "namespace baracuda { namespace hmath {\n\
__device__ __half2 hadd2(__half2 a, __half2 b) { return __hadd2(a, b); }\n\
__device__ __half2 hmul2(__half2 a, __half2 b) { return __hmul2(a, b); }\n\
__device__ __half2 hfma2(__half2 a, __half2 b, __half2 c) { return __hfma2(a, b, c); }\n\
} }\n";
    let src = |body: &str| {
        format!(
            "{helpers}void k(__half2* y, const __half2* x) {{ namespace hm = baracuda::hmath; {body} }}"
        )
    };
    let k = lift(&src(
        "y[0] = hm::hadd2(x[0], x[1]); y[1] = baracuda::hmath::hmul2(x[0], x[1]);",
    ))
    .expect("lifts");
    let mut args = halves();
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    // (1, 2) + (3, 4) and (1, 2) * (3, 4)
    assert_eq!(o.to_f64_vec(), vec![4.0, 6.0, 3.0, 8.0]);
    let k = lift(&src("y[0] = hm::hfma2(x[0], x[1], x[0]);")).expect("lifts");
    let mut args = halves();
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    // (1, 2) * (3, 4) + (1, 2)
    assert_eq!(o.to_f64_vec()[..2], [4.0, 10.0]);
}
