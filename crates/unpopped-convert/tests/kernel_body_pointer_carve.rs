// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A dynamic shared allocation carved into regions held in an array of pointers** (ROADMAP U19): regions of the element type
//! lift; a byte buffer or allocation viewed as another type lifts as a `PtrExpr::ByteView` (a misaligned offset traps when the view is set;
//! a base that is not bytes declines by name). Oracle runs.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, LiftContext, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    // the grammar does not know the CUDA qualifier; the walker reads it from the original text
    let b = src.replace("__shared__", &" ".repeat("__shared__".len()));
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(b, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(src: &str) -> Result<KernelFn, KernelLiftError> {
    let ctx =
        LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])).with_dynamic_shared_bytes(64);
    lift_kernel_in(&C, src, "k", &ctx)
}

fn run(k: &KernelFn) -> Vec<f64> {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[0.0; 4])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[1.0, 2.0, 3.0, 4.0])),
        KernelArg::Int(4),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("not a buffer")
    };
    o.to_f64_vec()
}

const FILL: &str = "for (int i = 0; i < n; i++) { s[0][i] = in[i]; s[1][i] = in[i] * 10.0f; } \
    out[0] = s[0][1]; out[1] = s[1][1]; out[2] = s[0][3]; out[3] = s[1][3];";

#[test]
fn regions_carved_from_a_float_allocation_by_a_run_time_count_are_distinct() {
    // the same carve-up over an allocation of the element type: `sp += n` moves by `n` floats, whole by construction
    let k = lift(&format!(
        "void k(float* out, const float* in, int n) {{ extern __shared__ float smem[]; float* sp = smem; float* s[2]; \
         s[0] = sp; sp += n; s[1] = sp; sp += n; {FILL} }}"
    ))
    .unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(run(&k), vec![2.0, 20.0, 4.0, 40.0]);
}

#[test]
fn regions_carved_from_a_byte_allocation_are_typed_views() {
    // a byte allocation viewed as `float`: each region is a `ByteView` at the byte offset as written
    let k = lift(&format!(
        "void k(float* out, const float* in, int n) {{ extern __shared__ unsigned char smem[]; unsigned char* sp = smem; float* s[2]; \
         s[0] = reinterpret_cast<float*>(sp); sp += sizeof(float) * n; s[1] = reinterpret_cast<float*>(sp); sp += sizeof(float) * n; {FILL} }}"
    ))
    .unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(run(&k), vec![2.0, 20.0, 4.0, 40.0]);
}

#[test]
fn a_step_that_is_not_a_whole_number_of_elements_traps_when_the_view_is_made() {
    // n is 4 bytes here, so the second region starts 4 bytes in: whole floats, no trap; n = 3 bytes is not, and nothing rounds it
    let src = "void k(float* out, const float* in, int n) { extern __shared__ unsigned char smem[]; unsigned char* sp = smem; float* s[2]; \
         s[0] = reinterpret_cast<float*>(sp); sp += n; s[1] = reinterpret_cast<float*>(sp); s[1][0] = in[0]; out[0] = s[1][0]; }";
    let k = lift(src).unwrap_or_else(|e| panic!("{e:?}"));
    let go = |n: i128| {
        let mut args = vec![
            KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[0.0; 4])),
            KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[1.0; 4])),
            KernelArg::Int(n),
        ];
        run_launch(&k, &mut args)
    };
    assert!(go(4).is_ok(), "a whole float");
    assert!(go(3).is_err(), "3 bytes is not a whole float");
}

#[test]
fn a_constant_offset_into_a_byte_buffer_lifts_as_a_view() {
    lift(
        "void k(float* out, const float* in, int n, const unsigned char* raw) { const float* s[1]; \
         s[0] = reinterpret_cast<const float*>(raw + 8); out[0] = in[0]; }",
    )
    .unwrap_or_else(|e| panic!("{e:?}"));
}

#[test]
fn a_base_that_is_not_bytes_still_declines() {
    let e = lift(
        "void k(float* out, const float* in, int n, const unsigned short* raw) { const float* s[1]; \
         s[0] = reinterpret_cast<const float*>(raw + 4); out[0] = in[0]; }",
    )
    .expect_err("a 16-bit base viewed as floats has no view form");
    assert!(format!("{e:?}").contains("another element type"), "{e:?}");
}

#[test]
fn a_byte_pointer_moved_inside_a_loop_lifts_as_views() {
    // each pass stores a view at the byte offset reached so far; nothing assumes the offset stays aligned, the view's own trap does
    let k = lift(&format!(
        "void k(float* out, const float* in, int n) {{ extern __shared__ unsigned char smem[]; unsigned char* sp = smem; float* s[2]; \
         for (int j = 0; j < 2; j++) {{ s[j] = reinterpret_cast<float*>(sp); sp += sizeof(float) * n; }} {FILL} }}"
    ))
    .unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(run(&k), vec![2.0, 20.0, 4.0, 40.0]);
}
