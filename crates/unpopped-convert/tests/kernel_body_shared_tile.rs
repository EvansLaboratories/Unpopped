// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A padded shared-memory tile and the helpers that move data through it** (ROADMAP U19): a `__shared__` struct whose array
//! field is the tile, a class template named through a `using` alias, an `operator()` that returns a reference and is assigned
//! through, helpers called with their leading template arguments written (`load<8>(tile, src, stride)`) and the rest deduced,
//! a `constexpr` helper over `std::is_same` and a member type, and a `const Tile&` view of the tile. Oracle runs.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, LiftContext, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut b = src.to_string();
    for q in ["__device__", "__global__", "__forceinline__"] {
        b = b.replace(q, &" ".repeat(q.len()));
    }
    // the walker reads `__shared__` from the original text; the grammar sees a storage class of the same length
    b = b.replace("__shared__", "static    ");
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(b, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

const HELPERS: &str = "
namespace tl {
template <typename T, int R, int C, int P = 1>
struct PadTile {
    using value_type = T;
    T data[R][C + P];
    __device__ T& operator()(int r, int c) { return data[r][c]; }
    __device__ const T& operator()(int r, int c) const { return data[r][c]; }
    static constexpr int rows() { return R; }
    static constexpr int cols() { return C; }
};
template <typename TileT, typename X>
__device__ constexpr bool wide() {
    return std::is_same<X, float>::value && std::is_same<typename TileT::value_type, float>::value && (TileT::cols() % 4 == 0);
}
template <int B, typename TileT, typename S>
__device__ void load(TileT& tile, const S* src, int stride) {
    constexpr int R = TileT::rows();
    constexpr int C = TileT::cols();
    for (int i = threadIdx.x; i < R * C; i += B) {
        const int r = i / C;
        const int c = i % C;
        if constexpr (wide<TileT, S>()) {
            tile(r, c) = static_cast<typename TileT::value_type>(src[r * stride + c]) * 2.0f;
        } else {
            tile(r, c) = static_cast<typename TileT::value_type>(src[r * stride + c]);
        }
    }
    __syncthreads();
}
template <int B, typename TileT, typename D>
__device__ void store_transposed(D* dst, const TileT& tile, int stride) {
    constexpr int R = TileT::rows();
    constexpr int C = TileT::cols();
    for (int i = threadIdx.x; i < R * C; i += B) {
        const int r = i / C;
        const int c = i % C;
        dst[c * stride + r] = static_cast<D>(tile(r, c));
    }
}
}
";

fn kernel(body: &str) -> String {
    format!(
        "{HELPERS}
template <typename TT, typename G, int R, int C, int P>
__global__ void k(const G* in, G* out, int stride) {{
    using Tile = tl::PadTile<TT, R, C, P>;
    __shared__ Tile tile;
    {body}
}}"
    )
}

const STANDARD: &str = "tl::load<8>(tile, in, stride);\n const Tile& view = tile;\n tl::store_transposed<8>(out, view, stride);";

fn lift(src: &str, tt: &str, g: &str, pad: i64) -> Result<KernelFn, KernelLiftError> {
    let mut ctx = LiftContext::new(LaunchShape::new([8, 1, 1], [1, 1, 1]))
        .with_const("R", 4)
        .with_const("C", 4)
        .with_const("P", pad);
    ctx.type_args.push(("TT".into(), tt.into()));
    ctx.type_args.push(("G".into(), g.into()));
    lift_kernel_in(&C, src, "k", &ctx)
}

/// 4x4 matrix 1..16 in, the 4x4 result out, for the double or the float instantiation.
fn run(k: &KernelFn, double: bool) -> Vec<f64> {
    let input: Vec<f64> = (1..=16).map(f64::from).collect();
    let buffer = |data: &[f64]| {
        if double {
            TypedBuffer::from_f64(&[16], data)
        } else {
            let f: Vec<f32> = data.iter().map(|&v| v as f32).collect();
            TypedBuffer::from_f32(&[16], &f)
        }
    };
    let mut args = vec![
        KernelArg::Buffer(buffer(&input)),
        KernelArg::Buffer(buffer(&[0.0; 16])),
        KernelArg::Int(4),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[1] else {
        panic!("not a buffer")
    };
    o.to_f64_vec()
}

fn transposed(scale: f64) -> Vec<f64> {
    (0..16)
        .map(|i| {
            let (c, r) = (i / 4, i % 4);
            scale * f64::from(r * 4 + c + 1)
        })
        .collect()
}

#[test]
fn a_tile_filled_and_read_back_through_shared_struct_helpers_transposes() {
    // the double instantiation is not `float`, so `wide<..>()` is false and the plain arm runs
    let k = lift(&kernel(STANDARD), "double", "double", 1).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(run(&k, true), transposed(1.0));
}

#[test]
fn a_constexpr_over_is_same_and_a_member_type_picks_the_arm() {
    // `float` everywhere: `wide<..>()` is true, so the doubling arm runs
    let k = lift(&kernel(STANDARD), "float", "float", 1).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(run(&k, false), transposed(2.0));
}

#[test]
fn the_pad_column_changes_no_value() {
    for pad in [0, 1, 2] {
        let k = lift(&kernel(STANDARD), "double", "double", pad)
            .unwrap_or_else(|e| panic!("{pad}: {e:?}"));
        assert_eq!(run(&k, true), transposed(1.0), "pad {pad}");
    }
}

#[test]
fn a_tile_element_may_be_assigned_through_operator_call_and_a_compound_operator() {
    let body = "if (threadIdx.x == 0) { tile(1, 2) = in[0]; tile(1, 2) += in[1]; }\n __syncthreads();\n if (threadIdx.x == 0) { out[0] = tile(1, 2); }";
    let k = lift(&kernel(body), "double", "double", 1).unwrap_or_else(|e| panic!("{e:?}"));
    // in[0] + in[1] = 1 + 2
    assert_eq!(run(&k, true)[0], 3.0);
}

#[test]
fn the_tile_is_one_block_wide_allocation_not_a_per_thread_copy() {
    // thread 7 writes the element thread 0 reads after the barrier: only block-shared storage can show it
    let body = "if (threadIdx.x == 7) { tile(0, 0) = in[5]; }\n __syncthreads();\n if (threadIdx.x == 0) { out[0] = tile(0, 0); }";
    let k = lift(&kernel(body), "double", "double", 1).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(run(&k, true)[0], 6.0);
}

#[test]
fn a_scalar_field_in_a_shared_struct_declines_by_name() {
    let src = "struct P { float a; float d[4]; };
void k(float* out, const float* in) { __shared__ P t; t.d[0] = in[0]; __syncthreads(); out[0] = t.d[0]; }";
    let e = lift_kernel_in(
        &C,
        src,
        "k",
        &LiftContext::new(LaunchShape::new([4, 1, 1], [1, 1, 1])),
    )
    .expect_err("a scalar field is not shared storage here");
    assert!(format!("{e:?}").contains("which is not an array"), "{e:?}");
}

#[test]
fn an_assignment_through_a_call_that_is_not_one_returned_element_declines_by_name() {
    let src = "struct S { float d[4]; float& at(int i) { float x = 1.0f; return d[i]; } float& operator()(int i) { float x = 1.0f; return d[i]; } };
void k(float* out, const float* in) { S s; s(1) = in[0]; out[0] = s.d[1]; }";
    let e = lift_kernel_in(
        &C,
        src,
        "k",
        &LiftContext::new(LaunchShape::new([4, 1, 1], [1, 1, 1])),
    )
    .expect_err("a body of two statements is not one returned element");
    assert!(
        format!("{e:?}").contains("not one `return <element>;`"),
        "{e:?}"
    );
}
