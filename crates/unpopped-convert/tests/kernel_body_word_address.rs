// SPDX-License-Identifier: MIT OR Apache-2.0
//! **U115: a 32-bit atomic over 16-bit elements, as C source writes it** (`docs/design-u115-word-atomics.md`): the address of
//! an element becomes an integer, is rounded down to its word and updated with `atomicCAS`. Run by the interpreter of
//! `unpopped`, and every other use of the integer declines.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, LiftContext, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

/// The half-atomic-add helper of Baracuda's `baracuda_atomic.cuh`, on `uint16_t` payloads (the add is an integer one).
const HELPER: &str = "
void add16(unsigned short* addr, unsigned short val) {
    uintptr_t addr_int = reinterpret_cast<uintptr_t>(addr);
    unsigned int* aligned = reinterpret_cast<unsigned int*>(addr_int & ~uintptr_t(3));
    bool is_high = (addr_int & 2) != 0;
    unsigned int old = *aligned;
    unsigned int assumed;
    do {
        assumed = old;
        unsigned short cur = is_high ? (unsigned short)((assumed >> 16) & 0xFFFFu) : (unsigned short)(assumed & 0xFFFFu);
        unsigned short sum = (unsigned short)(cur + val);
        unsigned int new_word = is_high
            ? ((assumed & 0x0000FFFFu) | ((unsigned int)sum << 16))
            : ((assumed & 0xFFFF0000u) | (unsigned int)sum);
        old = atomicCAS(aligned, assumed, new_word);
    } while (assumed != old);
}
void k(unsigned short* out, const int* at, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) add16(out + at[i], (unsigned short)(100 + i));
}
";

fn launch(threads: u32) -> LaunchShape {
    LaunchShape::new([1, 1, 1], [threads, 1, 1])
}

fn lift(src: &str, bytes: Option<u32>) -> Result<KernelFn, KernelLiftError> {
    let mut ctx = LiftContext::new(launch(4));
    if let Some(b) = bytes {
        ctx = ctx.with_buffer_alignment("out", b);
    }
    lift_kernel_in(&C, src, "k", &ctx)
}

fn run(k: &KernelFn, at: &[i32]) -> Vec<u16> {
    let start: Vec<u16> = (0..8).map(|i| 1000 * i).collect();
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_u16(&[8], &start)),
        KernelArg::Buffer(TypedBuffer::from_i32(&[at.len() as i64], at)),
        KernelArg::Int(at.len() as i128),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("the first argument is a buffer")
    };
    o.to_f64_vec().iter().map(|&v| v as u16).collect()
}

/// One thread per word (the helper's plain first read races with another thread's CAS on the same word), both halves.
#[test]
fn each_half_of_a_word_gets_its_own_sum() {
    let k = lift(HELPER, Some(4)).expect("lifts");
    assert!(
        k.body
            .0
            .iter()
            .any(|s| format!("{s:?}").contains("AtomicCas"))
    );
    assert!(!format!("{:?}", k.body).contains("PtrToInt"));
    let got = run(&k, &[1, 2, 5, 6]);
    assert_eq!(got, [0, 1100, 2101, 3000, 4000, 5102, 6103, 7000]);
}

#[test]
fn without_the_claim_or_with_a_smaller_one_it_declines_as_before() {
    for bytes in [None, Some(2), Some(6)] {
        let e = lift(HELPER, bytes).expect_err("declines");
        assert!(
            format!("{e:?}").contains("pointer from an integer"),
            "{bytes:?}: {e:?}"
        );
    }
}

#[test]
fn any_other_use_of_the_integer_declines() {
    let uses = [
        "out[1] = (unsigned short)a;",
        "bool odd = a == 0;",
        "uintptr_t b = a + 2;",
        "unsigned int* w = (unsigned int*)(a & ~uintptr_t(7));",
        "unsigned int* w = (unsigned int*)(a + 2);",
        "uintptr_t low = a & 1;",
    ];
    for u in uses {
        let src = format!(
            "void k(unsigned short* out) {{ uintptr_t a = reinterpret_cast<uintptr_t>(out); {u} }}"
        );
        let e = lift(&src, Some(4)).expect_err(u);
        assert!(format!("{e:?}").contains("the address `a`"), "{u}: {e:?}");
    }
}

#[test]
fn a_buffer_named_directly_is_rounded_down_too() {
    let src = "void k(unsigned short* out) { uintptr_t a = (uintptr_t)out; \
               unsigned int* w = (unsigned int*)(a & ~uintptr_t(3)); *w = (a & 2) != 0 ? 1u : 7u; }";
    let ctx = LiftContext::new(launch(1)).with_buffer_alignment("out", 8);
    let k = lift_kernel_in(&C, src, "k", &ctx).expect("lifts");
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_u16(&[2], &[0, 0]))];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("the first argument is a buffer")
    };
    assert_eq!(o.to_f64_vec(), [7.0, 0.0]);
}
