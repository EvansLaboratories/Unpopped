// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Edges of the half atomic helper recogniser** (`kernel_body/half_atomic.rs`): the helper still lifts as the one atomic add
//! when comments of every awkward shape and white space are written into it, and a near miss of either helper does not.

use unpopped::exec::LaunchShape;
use unpopped::kernel::{KernelFn, Stmt};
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

fn lifts_as_one_atomic(helper: &str, ty: &str, what: &str) {
    let k = lift(helper, ty).unwrap_or_else(|e| panic!("{what}: {e:?}"));
    assert_eq!(atomics(&k), 1, "{what}: {:?}", k.body);
}

fn is_a_near_miss(helper: &str, ty: &str, what: &str) {
    let r = lift(helper, ty);
    assert!(
        !matches!(&r, Ok(k) if atomics(k) == 1),
        "{what} lifted as the helper: {r:?}"
    );
}

const ANCHOR: &str = "unsigned int assumed;";

#[test]
fn comments_of_every_shape_and_white_space_are_dropped() {
    for (what, text) in [
        ("slash inside a block", "/* a/b */ unsigned int assumed;"),
        ("star inside a block", "/* a * b */ unsigned int assumed;"),
        ("an empty block", "/**/ unsigned int assumed;"),
        (
            "a block opening with a slash",
            "/*/ x */ unsigned int assumed;",
        ),
        (
            "stars before the close",
            "/*** x ***/ unsigned int assumed;",
        ),
        (
            "a line comment mentioning a block",
            "// see /* here\nunsigned int assumed;",
        ),
        (
            "a block mentioning a line comment",
            "/* see // here */ unsigned int assumed;",
        ),
        (
            "a line comment before a block",
            "// one\n/* two */ unsigned int assumed;",
        ),
        (
            "two blocks in a row",
            "/* one *//* two */ unsigned int assumed;",
        ),
        ("tabs and newlines", "unsigned\t\tint\n\n assumed\t;"),
    ] {
        for (helper, ty) in [(HALF, "__half"), (BF16, "__nv_bfloat16")] {
            let h = helper.replace(ANCHOR, text);
            assert_ne!(h, helper, "{what}: the edit applied");
            lifts_as_one_atomic(&h, ty, what);
        }
    }
}

#[test]
fn a_comment_after_the_last_brace_or_before_the_parameters_is_dropped() {
    let tail = format!("{HALF} // done");
    lifts_as_one_atomic(&tail, "__half", "a trailing line comment");
    let head = HALF.replace("add<__half>(", "add<__half> /* params */ (");
    assert_ne!(head, HALF);
    lifts_as_one_atomic(&head, "__half", "a comment before the parameters");
}

#[test]
fn a_near_miss_of_either_helper_is_not_recognised() {
    for (helper, ty, from, to) in [
        (HALF, "__half", "__hadd(cur, val)", "__hadd(val, cur)"),
        (HALF, "__half", "<< 16", "<< 15"),
        (BF16, "__nv_bfloat16", "0xFFFF0000u", "0xFFFF0001u"),
        (BF16, "__nv_bfloat16", "+ vf", "- vf"),
        (BF16, "__nv_bfloat16", "assumed != old", "assumed == old"),
    ] {
        let near = helper.replace(from, to);
        assert_ne!(near, helper, "{from}: the edit applied");
        is_a_near_miss(&near, ty, from);
    }
}

#[test]
fn a_comment_that_hides_a_changed_token_is_not_a_near_miss_cover() {
    // the comment is dropped, the changed constant is not
    let h = HALF.replace("0xFFFF0000u", "/* same */ 0xFFFF0001u");
    is_a_near_miss(&h, "__half", "a changed constant after a comment");
}
