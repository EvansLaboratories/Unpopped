// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The half-precision atomic add helper** (`kernel_body/half_atomic.rs`): `add<__half>` and `add<__nv_bfloat16>` of the Baracuda
//! kernels, a 32-bit compare-and-swap loop on the containing word, lift as the one `AtomicRmw` `Add` on the 16-bit element. The
//! helper is the source oracle: a lifted call adds the value to the element it names and leaves its neighbour alone. A near miss
//! of the helper body is not recognised.

use unpopped::exec::LaunchShape;
use unpopped::kernel::{KernelFn, Stmt};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut blanked = src.to_string();
    for q in ["__device__", "__forceinline__"] {
        blanked = blanked.replace(q, &" ".repeat(q.len()));
    }
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(blanked, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

const HALF: &str = "template <>
__device__ __forceinline__ void add<__half>(__half* addr, __half val) {
    // Align down to the 32-bit slot containing this half.
    uintptr_t addr_int = reinterpret_cast<uintptr_t>(addr);
    unsigned int* aligned = reinterpret_cast<unsigned int*>(addr_int & ~uintptr_t(3));
    bool is_high = (addr_int & 2) != 0;

    unsigned int old = *aligned;
    unsigned int assumed;
    do {
        assumed = old;
        // Extract our 16-bit slot from the 32-bit word.
        unsigned short half_bits = is_high
            ? static_cast<unsigned short>((assumed >> 16) & 0xFFFFu)
            : static_cast<unsigned short>(assumed & 0xFFFFu);
        __half cur = __ushort_as_half(half_bits);
        // Sum in half (matches the native atomicAdd's semantics).
        __half sum = __hadd(cur, val);
        unsigned short sum_bits = __half_as_ushort(sum);
        // Reassemble the 32-bit word with our updated half.
        unsigned int new_word = is_high
            ? ((assumed & 0x0000FFFFu)
                  | (static_cast<unsigned int>(sum_bits) << 16))
            : ((assumed & 0xFFFF0000u)
                  | static_cast<unsigned int>(sum_bits));
        old = atomicCAS(aligned, assumed, new_word);
    } while (assumed != old);
}";
const BF16: &str = "template <>
__device__ __forceinline__ void add<__nv_bfloat16>(__nv_bfloat16* addr, __nv_bfloat16 val) {
    uintptr_t addr_int = reinterpret_cast<uintptr_t>(addr);
    unsigned int* aligned = reinterpret_cast<unsigned int*>(addr_int & ~uintptr_t(3));
    bool is_high = (addr_int & 2) != 0;

    float vf = __bfloat162float(val);
    unsigned int old = *aligned;
    unsigned int assumed;
    do {
        assumed = old;
        unsigned short bf_bits = is_high
            ? static_cast<unsigned short>((assumed >> 16) & 0xFFFFu)
            : static_cast<unsigned short>(assumed & 0xFFFFu);
        // Reinterpret the 16-bit pattern as a bf16, then promote to f32
        // for the add. `__ushort_as_bfloat16` exists in cuda_bf16.h on
        // CUDA 11.0+; if a future CUDA drops it, fall back to memcpy.
        __nv_bfloat16 cur;
        // Bit-cast 16-bit word into bf16. Avoid relying on
        // __ushort_as_bfloat16 (not always available) — use memcpy.
        unsigned short cur_bits_le = bf_bits;
        memcpy(&cur, &cur_bits_le, sizeof(cur));
        float sum_f = __bfloat162float(cur) + vf;
        __nv_bfloat16 sum = __float2bfloat16(sum_f);
        unsigned short sum_bits;
        memcpy(&sum_bits, &sum, sizeof(sum));
        unsigned int new_word = is_high
            ? ((assumed & 0x0000FFFFu)
                  | (static_cast<unsigned int>(sum_bits) << 16))
            : ((assumed & 0xFFFF0000u)
                  | static_cast<unsigned int>(sum_bits));
        old = atomicCAS(aligned, assumed, new_word);
    } while (assumed != old);
}";
const PRIMARY: &str = "template <typename T> void add(T* addr, T val) { atomicAdd(addr, val); }\n";

fn lift(helper: &str, ty: &str) -> Result<KernelFn, KernelLiftError> {
    let src = format!(
        "{PRIMARY}{helper}\nvoid k({ty}* out, const {ty}* in) {{ add<{ty}>(out + 1, in[0]); }}"
    );
    lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn atomics(k: &KernelFn) -> usize {
    k.body
        .0
        .iter()
        .filter(|s| matches!(s, Stmt::AtomicRmw { .. }))
        .count()
}

#[test]
fn the_half_helper_lifts_as_one_atomic_add_on_the_element() {
    let k = lift(HALF, "__half").expect("lifts");
    assert_eq!(atomics(&k), 1, "{:?}", k.body);
    // 1.0 + 2.0 = 3.0 at element 1; its neighbours stay 0x3c00 (1.0) / 0x4000 (2.0)
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f16_bits(
            &[4],
            &[0x3c00, 0x3c00, 0x4000, 0x4000],
        )),
        KernelArg::Buffer(TypedBuffer::from_f16_bits(&[1], &[0x4000])),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    assert_eq!(o.to_f64_vec(), vec![1.0, 3.0, 2.0, 2.0]);
}

#[test]
fn the_bf16_helper_lifts_as_one_atomic_add_too() {
    let k = lift(BF16, "__nv_bfloat16").expect("lifts");
    assert_eq!(atomics(&k), 1, "{:?}", k.body);
}

#[test]
fn a_near_miss_of_the_helper_is_not_recognised() {
    let near = HALF.replace("0xFFFF0000u", "0xFFFF0001u");
    assert_ne!(near, HALF, "the mutation applied");
    let r = lift(&near, "__half");
    assert!(
        !matches!(&r, Ok(k) if atomics(k) == 1),
        "a near miss lifted as the helper: {r:?}"
    );
}

#[test]
fn a_block_comment_inside_the_helper_does_not_make_it_a_near_miss() {
    let commented = HALF.replace(
        "unsigned int assumed;",
        "/* the previous word */ unsigned int assumed;",
    );
    assert_ne!(commented, HALF, "the edit applied");
    let k = lift(&commented, "__half").expect("lifts");
    assert_eq!(atomics(&k), 1, "{:?}", k.body);
}

#[test]
fn the_helper_body_as_a_member_function_is_not_recognised() {
    // the same text as a member `add` of a struct: a call through an object is lifted as written, not as the one atomic
    let member = HALF
        .replace("template <>\n", "")
        .replace("__device__ __forceinline__ void add<__half>", "void add");
    assert_ne!(member, HALF, "the edit applied");
    let src = format!(
        "struct H {{ {member} }};\nvoid k(__half* out, const __half* in) {{ H h; h.add(out + 1, in[0]); }}"
    );
    let r = lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]));
    assert!(!matches!(&r, Ok(k) if atomics(k) == 1), "{r:?}");
}
