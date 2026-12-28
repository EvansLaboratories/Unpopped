// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The half-precision atomic max, min and multiply helpers** (`kernel_body/half_atomic_cas.rs`): `max`, `min` and `mul` for
//! `__half` and `__nv_bfloat16` of the Baracuda kernels, a 32-bit compare-and-swap loop with an early-out. A call lifts to a
//! compare-and-swap loop on the element's own 16 bits. The helper's text is the source; oracle values, a neighbour that must not
//! move, the NaN rule, and a near miss that must not be recognised.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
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

fn lift(macros: &str, ty: &str, op: &str) -> Result<KernelFn, KernelLiftError> {
    let m = if ty == "__half" { "HALF" } else { "BF16" };
    let combine = match op {
        "max" => "fmaxf(cur_f, val_f)",
        "min" => "fminf(cur_f, val_f)",
        _ => "cur_f * val_f",
    };
    let src = format!(
        "{macros}\n{PRIMARIES}BARACUDA_ATOMIC_{m}_({op}, {combine})\nvoid k({ty}* out, const {ty}* in) {{ {op}<{ty}>(out + 1, in[0]); }}"
    );
    lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn run(k: &KernelFn, out: &[u16], v: u16, bf16: bool) -> Vec<f64> {
    let make = |n: usize, bits: &[u16]| {
        let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let kind = if bf16 {
            unpopped_vocab::ElementKind::Bf16
        } else {
            unpopped_vocab::ElementKind::F16
        };
        TypedBuffer::new(kind, vec![i64::try_from(n).unwrap()], vec![1], bytes)
    };
    let mut args = vec![
        KernelArg::Buffer(make(out.len(), out)),
        KernelArg::Buffer(make(1, &[v])),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

fn atomic_free(k: &KernelFn) -> bool {
    !format!("{:?}", k.body).contains("AtomicRmw")
}

// f16: 1.0 = 0x3c00, 2.0 = 0x4000, 3.0 = 0x4200, 6.0 = 0x4600, NaN = 0x7e00; bf16: 1.0 = 0x3f80, 2.0 = 0x4000, 3.0 = 0x4040, 6.0 = 0x40c0
#[test]
fn max_min_and_mul_on_a_half_element_leave_its_neighbours() {
    for (op, want) in [("max", 3.0), ("min", 1.0), ("mul", 3.0)] {
        let k = lift(MACROS, "__half", op).unwrap_or_else(|e| panic!("{op}: {e:?}"));
        assert!(
            atomic_free(&k),
            "{op} is a loop of its own, not an AtomicRmw"
        );
        // element 1 holds 1.0 (max, min) or 1.0 (mul by 3.0); neighbours 2.0 and 6.0 do not move
        let got = run(&k, &[0x4000, 0x3c00, 0x4600, 0x4000], 0x4200, false);
        assert_eq!(got, vec![2.0, want, 6.0, 2.0], "{op} on __half");
    }
}

#[test]
fn an_indexed_address_reaches_the_same_element_as_pointer_arithmetic() {
    for (ty, bf16) in [("__half", false), ("__nv_bfloat16", true)] {
        let m = if bf16 { "BF16" } else { "HALF" };
        let src = format!(
            "{MACROS}\n{PRIMARIES}BARACUDA_ATOMIC_{m}_(max, fmaxf(cur_f, val_f))\nvoid k({ty}* out, const {ty}* in) {{ max<{ty}>(&out[1], in[0]); }}"
        );
        let k = lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
            .unwrap_or_else(|e| panic!("{ty}: {e:?}"));
        let (one, two, three) = if bf16 {
            (0x3f80, 0x4000, 0x4040)
        } else {
            (0x3c00, 0x4000, 0x4200)
        };
        assert_eq!(
            run(&k, &[one, two, one], three, bf16),
            vec![1.0, 3.0, 1.0],
            "{ty}"
        );
    }
}

#[test]
fn the_same_on_a_bf16_element() {
    for (op, want) in [("max", 3.0), ("min", 1.0), ("mul", 3.0)] {
        let k = lift(MACROS, "__nv_bfloat16", op).unwrap_or_else(|e| panic!("{op}: {e:?}"));
        let got = run(&k, &[0x4000, 0x3f80, 0x40c0, 0x4000], 0x4040, true);
        assert_eq!(got, vec![2.0, want, 6.0, 2.0], "{op} on __nv_bfloat16");
    }
}

#[test]
fn a_nan_operand_is_dropped_by_max_and_min_as_fmaxf_does() {
    for op in ["max", "min"] {
        let k = lift(MACROS, "__half", op).expect("lifts");
        // the operand is NaN: the element keeps its value
        let got = run(&k, &[0x4000, 0x3c00], 0x7e00, false);
        assert_eq!(got, vec![2.0, 1.0], "{op} with a NaN operand");
        // the element is NaN: the operand replaces it
        let got = run(&k, &[0x4000, 0x7e00], 0x3c00, false);
        assert_eq!(got, vec![2.0, 1.0], "{op} onto a NaN element");
    }
}

#[test]
fn a_near_miss_of_the_helper_is_not_recognised() {
    let near = MACROS.replace("0xFFFF0000u", "0xFFFF0001u");
    assert_ne!(near, MACROS, "the mutation applied");
    let r = lift(&near, "__half", "max");
    let looped = matches!(&r, Ok(k) if format!("{:?}", k.body).contains("While") && format!("{:?}", k.body).contains("AtomicCas"));
    assert!(!looped, "a near miss lifted as the helper: {r:?}");
}

/// The operand is converted to the element type first, as the helper's parameter is, and only then widened: an `f32` operand
/// that a half cannot hold is rounded to the half before it is combined. `1.0004` is `1.0` as a half, so `2000 * 1.0004` is
/// `2000`, where the product of the unrounded operand rounds to `2001`.
#[test]
fn a_wider_operand_is_rounded_to_the_element_type_before_it_is_combined() {
    let src = format!(
        "{MACROS}\n{PRIMARIES}BARACUDA_ATOMIC_HALF_(mul, cur_f * val_f)\nvoid k(__half* out, const float* in) {{ mul<__half>(out + 1, in[0]); }}"
    );
    let k = lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
        .expect("an f32 operand to a half helper lifts");
    let half = |bits: &[u16]| {
        let bytes = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        TypedBuffer::new(
            unpopped_vocab::ElementKind::F16,
            vec![bits.len() as i64],
            vec![1],
            bytes,
        )
    };
    let operand = TypedBuffer::new(
        unpopped_vocab::ElementKind::F32,
        vec![1],
        vec![1],
        1.0004f32.to_le_bytes().to_vec(),
    );
    // element 1 holds 2000.0 (0x67d0)
    let mut args = vec![
        KernelArg::Buffer(half(&[0x4000, 0x67d0])),
        KernelArg::Buffer(operand),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    assert_eq!(o.to_f64_vec(), vec![2.0, 2000.0]);
}

/// What the lifted loop says of its own compare-and-swap: the helper calls `atomicCAS`, which is relaxed, on a device-wide
/// address of a global buffer, and it returns before the swap when the combined bits are the bits already there (so a result
/// equal to memory stores nothing). The oracle runs one thread at a time and cannot show any of these, so the statement is
/// read.
#[test]
fn the_loop_compare_and_swap_is_relaxed_at_the_scope_of_its_address_after_a_no_change_exit() {
    for (ty, op) in [("__half", "max"), ("__nv_bfloat16", "mul")] {
        let k = lift(MACROS, ty, op).expect("lifts");
        let body = format!("{:?}", k.body);
        assert_eq!(body.matches("AtomicCas").count(), 1, "{ty} {op}: {body}");
        assert!(
            body.contains("order: Relaxed, scope: Device"),
            "{ty} {op}: {body}"
        );
        let swap = body.find("AtomicCas").expect("the swap");
        assert_eq!(body.matches("Break").count(), 2, "{ty} {op}: {body}");
        assert!(
            body.find("Break").is_some_and(|b| b < swap),
            "{ty} {op}: the no-change exit comes before the swap: {body}"
        );
    }
}
