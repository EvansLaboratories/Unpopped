// SPDX-License-Identifier: MIT OR Apache-2.0
//! **U104: arrays of pointers in C source**: `T* a[N];`, stores into it and pointers read back, lifted to the IR's pointer array
//! and run by the interpreter of `unpopped`. The values differ per element, so a wrong element, offset or scale shows.

use unpopped::exec::LaunchShape;
use unpopped::kernel::{KernelFn, Stmt};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, run_kernel};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(src: &str) -> Result<KernelFn, KernelLiftError> {
    lift_kernel(&C, src, "k")
}

const A: [f32; 8] = [1.5, -2.0, 3.25, 0.5, 7.0, -9.5, 2.75, 100.0];

fn run(k: &KernelFn, n: usize) -> Vec<f64> {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[n as i64], &vec![0.0; n])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[A.len() as i64], &A)),
    ];
    run_kernel(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("the first argument is a buffer")
    };
    o.to_f64_vec()
}

fn want(ix: &[usize]) -> Vec<f64> {
    ix.iter().map(|&i| f64::from(A[i])).collect()
}

fn has_pointer_array(k: &KernelFn) -> bool {
    k.locals.iter().any(|l| l.array.is_some())
}

#[test]
fn elements_are_stored_and_read_back() {
    let k = lift(
        "void k(float* out, const float* a) { const float* p[3]; p[0] = a + 4; p[1] = &a[1]; p[2] = a; \
         out[0] = p[0][1]; out[1] = *p[1]; out[2] = *(p[2] + 3); out[3] = p[0][-2]; }",
    )
    .unwrap();
    assert!(has_pointer_array(&k));
    assert!(k.body.0.iter().any(|s| matches!(s, Stmt::StorePtr { .. })));
    assert_eq!(run(&k, 4), want(&[5, 1, 3, 2]));
}

#[test]
fn an_initialiser_list_and_a_runtime_index() {
    let k = lift(
        "void k(float* out, const float* a) { const float* p[2] = { a + 1, a + 6 }; \
         for (int i = 0; i < 2; i++) { out[i] = p[i][0]; out[2 + i] = p[1 - i][1]; } }",
    )
    .unwrap();
    assert_eq!(run(&k, 4), want(&[1, 6, 7, 2]));
}

#[test]
fn a_pointer_local_read_from_the_array_keeps_its_value_and_moves() {
    // `q` was read before `p[0]` changes, and then moves by two elements
    let k = lift(
        "void k(float* out, const float* a) { const float* p[1]; p[0] = a + 1; const float* q = p[0]; p[0] = a + 5; \
         out[0] = q[0]; q += 2; out[1] = q[0]; out[2] = p[0][0]; }",
    )
    .unwrap();
    assert_eq!(run(&k, 3), want(&[1, 3, 5]));
}

#[test]
fn an_element_copied_to_an_element_with_and_without_an_offset() {
    let k = lift(
        "void k(float* out, const float* a) { const float* p[3]; p[0] = a + 2; p[1] = p[0]; p[2] = p[1] + 3; \
         out[0] = p[1][0]; out[1] = p[2][0]; }",
    )
    .unwrap();
    assert_eq!(run(&k, 2), want(&[2, 5]));
}

#[test]
fn a_store_through_a_loaded_pointer() {
    let k = lift(
        "void k(float* out, const float* a) { float* p[2]; p[0] = out; p[1] = out + 2; \
         p[0][0] = a[7]; p[1][0] = a[6]; *p[1] += a[0]; p[0][1] = a[5]; }",
    )
    .unwrap();
    assert_eq!(run(&k, 3), vec![100.0, -9.5, 4.25]);
}

#[test]
fn an_element_never_stored_traps() {
    let k = lift(
        "void k(float* out, const float* a) { const float* p[2]; p[0] = a; out[0] = p[1][0]; }",
    )
    .unwrap();
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[A.len() as i64], &A)),
    ];
    assert!(run_kernel(&k, &mut args).is_err());
}

fn declines(src: &str, why: &str) {
    let e = lift(src).expect_err("declines");
    assert!(e.to_string().contains(why), "{e}");
}

#[test]
fn what_is_not_a_whole_typed_pointer_declines() {
    declines(
        "void k(float* out, const float* a) { const float* p[1]; \
         p[0] = (const float*)((const unsigned short*)a + 1); out[0] = p[0][0]; }",
        "whole elements",
    );
    declines(
        "void k(float* out, const float* a) { const float* p[1]; p[0] = a; \
         out[0] = (float)((const unsigned int*)p[0])[0]; }",
        "another pointee type",
    );
    declines(
        "void k(float* out, const float* a) { const unsigned int* p[1]; p[0] = a; out[0] = 0; }",
        "another pointee type",
    );
    declines(
        "void k(float* out, const float* a) { const float* p[2][2]; out[0] = 0; }",
        "not `T* name[N]`",
    );
    declines(
        "void k(float* out, const float* a) { const float* p[1]; p[0] = a; p[0] += 1; out[0] = p[0][0]; }",
        "moved in place",
    );
}

#[test]
fn offsets_computed_at_run_time_and_through_pointer_locals() {
    // `n` is read from the buffer (A[3] is 0.5, so `n` is 1 after `+ 0.5`): no offset here is a lift-time constant
    let k = lift(
        "void k(float* out, const float* a) { int n = (int)(a[3] + 0.5f); const float* p[3]; \
         p[0] = a + n * 3; const float* q = a + n; p[1] = q + n; q += n; p[2] = q; \
         out[0] = p[0][n]; out[1] = p[1][0]; out[2] = p[2][n]; }",
    )
    .unwrap();
    assert_eq!(run(&k, 3), want(&[4, 2, 3]));
}

#[test]
fn a_loaded_pointer_passed_to_a_function() {
    let k = lift(
        "float second(const float* x) { return x[1]; } \
         void k(float* out, const float* a) { const float* p[2]; p[0] = a + 2; p[1] = a + 4; \
         out[0] = second(p[0]); out[1] = second(p[1] + 1); }",
    )
    .unwrap();
    assert_eq!(run(&k, 2), want(&[3, 6]));
}

/// Each block's thread `t` writes `s[t]`; every thread then reads its right neighbour through a pointer array into `s`.
#[test]
fn a_pointer_into_shared_memory_held_in_an_array() {
    let src = "void k(float* out, const float* a) { __shared__ float s[4]; s[threadIdx.x] = a[threadIdx.x]; \
         __syncthreads(); float* p[2]; p[0] = s; p[1] = s + 1; out[threadIdx.x] = p[threadIdx.x % 2][0]; }";
    let launch = LaunchShape::new([4, 1, 1], [1, 1, 1]);
    let blanked: Frontend = Frontend::new("c", "void", &[], "out", "in", parse_shared);
    let k = lift_kernel_launched(&blanked, src, "k", launch).expect("lifts and checks");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &[0.0; 4])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[A.len() as i64], &A)),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("the first argument is a buffer")
    };
    assert_eq!(o.to_f64_vec(), want(&[0, 1, 0, 1]));
}

// `__shared__` blanked to `static` of the same length, so the walker reads the original text
fn parse_shared(src: &str) -> Option<tree_sitter::Tree> {
    parse(&src.replace("__shared__", "static    "))
}

#[test]
fn a_pointer_through_an_integer_and_back() {
    // byte arithmetic on the integer: 4 bytes are one `float`; `uintptr_t`, a C cast, a functional and a C++ cast
    let k = lift(
        "void k(float* out, const float* a) { uintptr_t x = (uintptr_t)(a + 2); const float* p = (const float*)(x + 4); \
         out[0] = p[0]; out[1] = *reinterpret_cast<const float*>(x); \
         uint64_t y = reinterpret_cast<uint64_t>(a); out[2] = ((const float*)(y + 20))[0]; \
         out[3] = *(const float*)(uint64_t(a + 7)); }",
    )
    .unwrap();
    assert!(k.body.0.iter().any(|s| matches!(s, Stmt::PtrToInt { .. })));
    assert_eq!(run(&k, 4), want(&[3, 2, 5, 7]));
}

#[test]
fn an_odd_byte_offset_survives_the_integer_and_a_split_element_traps() {
    let k = lift(
        "void k(float* out, const float* a) { const unsigned short* h = (const unsigned short*)a; \
         uint64_t x = (uint64_t)(h + 1); x += 2; out[0] = *(const float*)x; }",
    )
    .unwrap();
    assert_eq!(run(&k, 1), want(&[1]));
    let split = lift(
        "void k(float* out, const float* a) { uint64_t x = (uint64_t)a + 2; out[0] = *(const float*)x; }",
    )
    .unwrap();
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[A.len() as i64], &A)),
    ];
    assert!(run_kernel(&split, &mut args).is_err());
}

#[test]
fn integer_conversions_that_decline() {
    declines(
        "void k(float* out, const float* a) { unsigned int x = (unsigned int)a; out[0] = x; }",
        "less than 64 bits",
    );
    declines(
        "void k(float* out, const float* a) { int x = 4; const float* p = (const float*)x; out[0] = p[0]; }",
        "64-bit integer",
    );
}
