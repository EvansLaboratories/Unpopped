// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Edges of the half-precision atomic max, min and multiply call** (ROADMAP U19): a call with a wrong argument count and a call on
//! an element that is not a buffer's decline by name, each beside a control that lifts. Seeded mutants of `half_atomic_cas.rs`
//! survived the suite. The helper's own text is the source.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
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

/// The two body macros of `baracuda_block_atomic.cuh`, word for word.
const MACROS: &str = r#"#define BARACUDA_ATOMIC_HALF_(OP, COMBINE)                                    \
    template <>                                                               \
    __device__ __forceinline__ void OP<__half>(__half* addr, __half val) {    \
        const uintptr_t addr_int = reinterpret_cast<uintptr_t>(addr);         \
        unsigned int* aligned =                                               \
            reinterpret_cast<unsigned int*>(addr_int & ~uintptr_t(3));        \
        const bool is_high = (addr_int & 2) != 0;                             \
        const float val_f = __half2float(val);                                \
        unsigned int old = *aligned;                                          \
        unsigned int assumed;                                                 \
        do {                                                                  \
            assumed = old;                                                    \
            const unsigned short cur_bits = is_high                           \
                ? static_cast<unsigned short>((assumed >> 16) & 0xFFFFu)       \
                : static_cast<unsigned short>(assumed & 0xFFFFu);             \
            const float cur_f = __half2float(__ushort_as_half(cur_bits));     \
            const unsigned short res_bits =                                   \
                __half_as_ushort(__float2half(COMBINE));                      \
            const unsigned int new_word = is_high                             \
                ? ((assumed & 0x0000FFFFu)                                    \
                       | (static_cast<unsigned int>(res_bits) << 16))         \
                : ((assumed & 0xFFFF0000u)                                    \
                       | static_cast<unsigned int>(res_bits));                \
            if (new_word == assumed) return;                                  \
            old = atomicCAS(aligned, assumed, new_word);                      \
        } while (assumed != old);                                             \
    }

// __nv_bfloat16: 16-bit-in-32 CAS, compute promoted to f32. Bit-casts
// via memcpy to avoid relying on `__ushort_as_bfloat16` (mirrors the
// existing bf16 `add` in baracuda_atomic.cuh).
#define BARACUDA_ATOMIC_BF16_(OP, COMBINE)                                    \
    template <>                                                               \
    __device__ __forceinline__ void OP<__nv_bfloat16>(                        \
            __nv_bfloat16* addr, __nv_bfloat16 val) {                         \
        const uintptr_t addr_int = reinterpret_cast<uintptr_t>(addr);         \
        unsigned int* aligned =                                               \
            reinterpret_cast<unsigned int*>(addr_int & ~uintptr_t(3));        \
        const bool is_high = (addr_int & 2) != 0;                             \
        const float val_f = __bfloat162float(val);                            \
        unsigned int old = *aligned;                                          \
        unsigned int assumed;                                                 \
        do {                                                                  \
            assumed = old;                                                    \
            const unsigned short cur_bits = is_high                           \
                ? static_cast<unsigned short>((assumed >> 16) & 0xFFFFu)       \
                : static_cast<unsigned short>(assumed & 0xFFFFu);             \
            __nv_bfloat16 cur;                                                 \
            memcpy(&cur, &cur_bits, sizeof(cur));                             \
            const float cur_f = __bfloat162float(cur);                        \
            const __nv_bfloat16 res = __float2bfloat16(COMBINE);              \
            unsigned short res_bits;                                          \
            memcpy(&res_bits, &res, sizeof(res));                             \
            const unsigned int new_word = is_high                             \
                ? ((assumed & 0x0000FFFFu)                                    \
                       | (static_cast<unsigned int>(res_bits) << 16))         \
                : ((assumed & 0xFFFF0000u)                                    \
                       | static_cast<unsigned int>(res_bits));                \
            if (new_word == assumed) return;                                  \
            old = atomicCAS(aligned, assumed, new_word);                      \
        } while (assumed != old);                                             \
    }
"#;

const PRIMARIES: &str = "template <typename T> void max(T* addr, T val);\ntemplate <typename T> void min(T* addr, T val);\ntemplate <typename T> void mul(T* addr, T val);\n";

fn lift_body(body: &str) -> Result<KernelFn, KernelLiftError> {
    let src = format!(
        "{MACROS}\n{PRIMARIES}BARACUDA_ATOMIC_HALF_(max, fmaxf(cur_f, val_f))\nvoid k(__half* out, const __half* in) {{ {body} }}"
    );
    lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn declines(body: &str, needle: &str) {
    match lift_body(body) {
        Err(KernelLiftError::NotYetLifted { construct, .. }) => {
            assert!(construct.contains(needle), "{body}: `{construct}`");
        }
        other => panic!("{body}: expected a decline naming `{needle}`, got {other:?}"),
    }
}

#[test]
fn a_call_with_the_wrong_argument_count_declines_by_name() {
    lift_body("max<__half>(out + 1, in[0]);").expect("the control lifts");
    declines("max<__half>(out + 1, in[0], in[0]);", "3 argument(s)");
    declines("max<__half>(out + 1);", "1 argument(s)");
}

#[test]
fn a_call_on_an_element_that_is_not_a_buffers_declines_by_name() {
    declines(
        "__half t[2]; max<__half>(&t[1], in[0]);",
        "not a buffer's",
    );
}
