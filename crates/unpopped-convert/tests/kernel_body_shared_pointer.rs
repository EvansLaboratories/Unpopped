// SPDX-License-Identifier: MIT OR Apache-2.0
//! A pointer declaration marked `__shared__` declines, except the initialised after-`*` form `nvcc` ignores.

use unpopped::exec::LaunchShape;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, lift_kernel_launched};

// the parser blanks `__shared__` to `static` of the same length, so the walker reads the original text
fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let blanked = src.replace("__shared__", "static    ");
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(blanked, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

#[test]
fn a_shared_pointer_declaration_declines() {
    for decl in ["__shared__ int* p = s;", "__shared__ int *p = s, *q = s;"] {
        let src = format!("void k(int* out) {{ __shared__ int s[4]; {decl} out[0] = p[0]; }}");
        let launch = LaunchShape::new([4, 1, 1], [1, 1, 1]);
        let got = lift_kernel_launched(&C, &src, "k", launch);
        let why = format!("{:?}", got.err());
        assert!(why.contains("pointer declaration"), "{decl}: {why}");
    }
}

/// In CUDA, with two blocks of four threads, `out` is `[2, 2, 2, 2, 20, 20, 20, 20]`; the declaration is refused by name.
#[test]
fn a_shared_pointer_assigned_by_one_thread_declines() {
    let src = "void k(int* out) { __shared__ int s[2]; int base = blockIdx.x == 0 ? 1 : 10;
        if (threadIdx.x == 0) { s[0] = base; s[1] = 2 * base; } __syncthreads();
        __shared__ int* p; if (threadIdx.x == 0) p = s; __syncthreads();
        if (threadIdx.x == 0) p += 1; __syncthreads();
        out[blockIdx.x * 4 + threadIdx.x] = p[0]; }";
    let launch = LaunchShape::new([4, 1, 1], [2, 1, 1]);
    let got = lift_kernel_launched(&C, src, "k", launch);
    let why = format!("{:?}", got.err());
    assert!(why.contains("`__shared__` pointer declaration"), "{why}");
}

/// `nvcc` 13.3 on an RTX 4070 prints `11 10 10 10` for this kernel: `p` is per-thread, so only thread 0's moves.
#[test]
fn shared_after_the_star_of_an_initialised_pointer_is_per_thread() {
    for decl in ["int* __shared__ p = s;", "int *__shared__ p=s;"] {
        let src = format!(
            "void k(int* out) {{ __shared__ int s[4];
            for (int i = 0; i < 4; i++) if (threadIdx.x == i) s[i] = 10 + i;
            {decl} __syncthreads(); if (threadIdx.x == 0) p += 1; __syncthreads();
            out[threadIdx.x] = p[0]; }}"
        );
        let launch = LaunchShape::new([4, 1, 1], [1, 1, 1]);
        let k = lift_kernel_launched(&C, &src, "k", launch).expect("lifts and passes the checker");
        let mut args = vec![KernelArg::Buffer(TypedBuffer::from_i32(&[4], &[0; 4]))];
        run_launch(&k, &mut args).expect("runs");
        let KernelArg::Buffer(o) = &args[0] else {
            panic!()
        };
        assert_eq!(o.to_f64_vec(), [11.0, 10.0, 10.0, 10.0], "{decl}");
    }
}

/// Positions `nvcc` was not shown to ignore stay refused. The uninitialised form does not parse.
#[test]
fn other_positions_of_shared_still_decline() {
    for (decl, reason) in [
        ("int* __shared__ p; p = s;", "SyntaxError"),
        ("__shared__ int* __shared__ p = s;", "pointer declaration"),
        ("int* const __shared__ p = s;", ""),
    ] {
        let src = format!("void k(int* out) {{ __shared__ int s[4]; {decl} out[0] = 1; }}");
        let launch = LaunchShape::new([4, 1, 1], [1, 1, 1]);
        let got = lift_kernel_launched(&C, &src, "k", launch);
        let why = format!("{:?}", got.expect_err(decl));
        assert!(why.contains(reason), "{decl}: {why}");
    }
}
