// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A directed-rounding `Cast` printed by `CpuC` agrees with the oracle, and its C names no hardware conversion**
//! (ROADMAP U7).
//!
//! `Backend::lower_kernel` prints `TowardZero`, `TowardNegInf` and `TowardPosInf` conversions as the nearest-even result
//! plus one exact correction step, in plain C casts and `nextafterf`. The printed C is compiled and run here and compared
//! with the interpreter on and a hair either side of every rounding boundary of the destination, at both signs, at the
//! overflow edge and in the subnormals; a guard fails if that C names an intrinsic, assembly or a vendor conversion call.

use unpopped::backend::{Backend, GeneratedKernel};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, run_kernel};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind;

#[path = "support/cc.rs"]
mod cc;
#[path = "support/kernel_run.rs"]
#[allow(dead_code, reason = "shared helpers: each test file uses a subset")]
mod kernel_run;
use kernel_run::{run_generated, width};

const I32: ElementKind = ElementKind::I32;
const MODES: [RoundMode; 3] = [
    RoundMode::TowardZero,
    RoundMode::TowardNegInf,
    RoundMode::TowardPosInf,
];

fn at(i: ScalarExpr, buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![i],
    }
}

/// `out[i] = (to, mode) in[i]` for `i` in `0..n`.
fn convert(
    tag: &str,
    (from, to): (ElementKind, ElementKind),
    mode: RoundMode,
    n: usize,
) -> KernelFn {
    let i = || ScalarExpr::Local(0);
    let spec = CastSpec {
        to,
        round: mode,
        sat: Saturation::Wrap,
    };
    let body = vec![
        Stmt::Load {
            local: 1,
            place: at(i(), 0),
        },
        Stmt::Store {
            place: at(i(), 1),
            value: ScalarExpr::Cast(Box::new(ScalarExpr::Local(1)), spec),
        },
    ];
    KernelFn::new(
        tag,
        ElementKind::F32,
        vec![
            Param::buffer("in", from, BufferRole::Read, Some(1)),
            Param::buffer("out", to, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(I32), LocalDecl::scalar(from)],
        Block(vec![Stmt::For {
            unroll: unpopped::kernel::Unroll::None,
            local: 0,
            start: ScalarExpr::ConstInt(0, I32),
            end: ScalarExpr::ConstInt(i128::from(n as i64), I32),
            step: ScalarExpr::ConstInt(1, I32),
            body: Block(body),
        }]),
    )
}

fn args(from: ElementKind, to: ElementKind, input: &[u8]) -> Vec<KernelArg> {
    let n = input.len() / width(from);
    let buf = |t, bytes| KernelArg::Buffer(TypedBuffer::new(t, vec![n as i64], vec![1], bytes));
    vec![buf(from, input.to_vec()), buf(to, vec![0; n * width(to)])]
}

/// The oracle's output bytes.
fn oracle(k: &KernelFn, mut a: Vec<KernelArg>) -> Vec<u8> {
    run_kernel(k, &mut a).unwrap_or_else(|e| panic!("{}: {e:?}", k.name));
    let KernelArg::Buffer(out) = &a[1] else {
        panic!("the output is a buffer");
    };
    out.bytes.clone()
}

/// Lower the directed C, run it on the host compiler (skipped when there is none) and compare it with the oracle.
fn check(tag: &str, (from, to): (ElementKind, ElementKind), mode: RoundMode, input: &[u8]) {
    let tag = format!("dir_{tag}_{mode:?}");
    let n = input.len() / width(from);
    let k = convert(&tag, (from, to), mode, n);
    let g: GeneratedKernel = CpuC
        .lower_kernel(&k)
        .unwrap_or_else(|e| panic!("{tag}: {e}"));
    let Some(ran) = run_generated(&tag, &k, &g, &args(from, to, input), |s| s) else {
        return;
    };
    assert_eq!(ran.status, 0, "{tag}: status");
    let want = oracle(&k, args(from, to, input));
    let w = width(to);
    for (i, (c, o)) in ran.outs[0].chunks(w).zip(want.chunks(w)).enumerate() {
        assert_eq!(
            c,
            o,
            "{tag}: element {i} (input bytes {:?}): C {c:?} vs oracle {o:?}",
            &input[i * width(from)..(i + 1) * width(from)]
        );
    }
}

/// The value of the 16-bit pattern `p` of `to`, exactly.
fn value(to: ElementKind, p: u16) -> f64 {
    if to == ElementKind::Bf16 {
        return f64::from(f32::from_bits(u32::from(p) << 16));
    }
    let (e, m) = (i32::from((p >> 10) & 0x1F), f64::from(p & 0x3FF));
    if e == 0 {
        m * 2f64.powi(-24)
    } else {
        (m + 1024.0) * 2f64.powi(e - 25)
    }
}

/// Representable values of `to`, midpoints between neighbours, and a hair either side of each, at both signs.
fn around(to: ElementKind, step: usize) -> Vec<f64> {
    let top = if to == ElementKind::Bf16 {
        0x7F7F
    } else {
        0x7BFF
    };
    let mut out = vec![
        0.0,
        -0.0,
        1e300,
        -1e300,
        1e-300,
        -1e-300,
        65504.0,
        65519.99,
        65520.0,
        3.4e38,
        3.4028235e38,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    for p in (0..top).step_by(step) {
        let (a, b) = (value(to, p), value(to, p + 1));
        for x in [a, (a + b) / 2.0, b] {
            out.extend([
                x,
                x * (1.0 + 1e-6),
                x * (1.0 - 1e-6),
                -x,
                -x * (1.0 + 1e-6),
                -x * (1.0 - 1e-6),
            ]);
        }
    }
    out
}

fn f32_bytes(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|x| (*x as f32).to_le_bytes()).collect()
}

fn f64_bytes(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn f32_to_a_narrow_float_agrees_in_every_directed_mode() {
    for (tag, to) in [
        ("f32_f16", ElementKind::F16),
        ("f32_bf16", ElementKind::Bf16),
    ] {
        let bytes = f32_bytes(&around(to, 13));
        for mode in MODES {
            check(tag, (ElementKind::F32, to), mode, &bytes);
        }
    }
}

#[test]
fn f64_to_a_narrow_float_agrees_in_every_directed_mode() {
    for (tag, to) in [
        ("f64_f16", ElementKind::F16),
        ("f64_bf16", ElementKind::Bf16),
    ] {
        let bytes = f64_bytes(&around(to, 13));
        for mode in MODES {
            check(tag, (ElementKind::F64, to), mode, &bytes);
        }
    }
}

/// Doubles a hair either side of each `f32` boundary, and the overflow and subnormal edges of `f32`.
fn around_f32() -> Vec<f64> {
    let mut out = vec![
        0.0,
        -0.0,
        1e300,
        -1e300,
        1e-300,
        -1e-300,
        1e-45,
        1.4e-45,
        7e-46,
        3.4028235e38,
        3.4028236e38,
        3.4028235677973366e38,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    for bits in (0x0000_0001u32..0x7F80_0000).step_by(0x0003_FFF7) {
        let f = f64::from(f32::from_bits(bits));
        let next = f64::from(f32::from_bits(bits + 1));
        for x in [f, (f + next) / 2.0, f * (1.0 + 1e-12), f * (1.0 - 1e-12)] {
            out.extend([x, -x]);
        }
    }
    out
}

#[test]
fn f64_to_f32_agrees_in_every_directed_mode() {
    let bytes = f64_bytes(&around_f32());
    for mode in MODES {
        check(
            "f64_f32",
            (ElementKind::F64, ElementKind::F32),
            mode,
            &bytes,
        );
    }
}

fn edge_ints() -> Vec<i64> {
    vec![
        0,
        1,
        -1,
        16_777_216,
        16_777_217,
        -16_777_217,
        16_777_219,
        33_554_433,
        2_147_483_647,
        -2_147_483_648,
        4_294_967_295,
        2_147_483_521,
        9_007_199_254_740_993,
        9_223_371_487_098_961_920,
        9_223_372_036_854_775_807,
        -9_223_372_036_854_775_807,
        i64::MIN,
        i64::MAX - 1,
        8_388_609,
        1_000_000_007,
    ]
}

#[test]
fn an_integer_to_f32_agrees_in_every_directed_mode() {
    let ints = edge_ints();
    let i32s: Vec<u8> = ints
        .iter()
        .filter_map(|x| i32::try_from(*x).ok())
        .flat_map(i32::to_le_bytes)
        .collect();
    let u32s: Vec<u8> = ints
        .iter()
        .filter_map(|x| u32::try_from(*x).ok())
        .flat_map(u32::to_le_bytes)
        .collect();
    let i64s: Vec<u8> = ints.iter().flat_map(|x| x.to_le_bytes()).collect();
    for mode in MODES {
        check("i32_f32", (I32, ElementKind::F32), mode, &i32s);
        check("u32_f32", (ElementKind::U32, ElementKind::F32), mode, &u32s);
        check("i64_f32", (ElementKind::I64, ElementKind::F32), mode, &i64s);
    }
}

#[test]
fn an_integer_to_a_narrow_float_agrees_for_the_32_bit_sources() {
    let ints = edge_ints();
    let i32s: Vec<u8> = ints
        .iter()
        .filter_map(|x| i32::try_from(*x).ok())
        .chain([65519, 65520, 65535, 65536, -65520, 2049, 257, 4097])
        .flat_map(i32::to_le_bytes)
        .collect();
    let u32s: Vec<u8> = ints
        .iter()
        .filter_map(|x| u32::try_from(*x).ok())
        .chain([65519, 65520, 65535, 65536, 2049, 257, 4097])
        .flat_map(u32::to_le_bytes)
        .collect();
    for to in [ElementKind::F16, ElementKind::Bf16] {
        for mode in MODES {
            check("u32_narrow", (ElementKind::U32, to), mode, &u32s);
            check("i32_narrow", (I32, to), mode, &i32s);
        }
    }
}

/// What the printed C of a directed cast must not name: an intrinsic, inline assembly or a vendor conversion call.
fn names_hardware(source: &str) -> Option<&'static str> {
    [
        "__asm",
        "asm(",
        "asm volatile",
        "_mm_",
        "__builtin",
        "intrin.h",
        "immintrin",
        "arm_neon",
        "__float2",
        "__double2",
        "__int2float",
        "__half",
        "vcvt",
        "cvtss",
        "cvtsd",
        "fesetround",
        "fenv",
    ]
    .into_iter()
    .find(|bad| source.contains(bad))
}

/// Every directed form this lowering prints, as `(from, to)`.
const PRINTED: [(ElementKind, ElementKind); 11] = [
    (ElementKind::F32, ElementKind::F16),
    (ElementKind::F32, ElementKind::Bf16),
    (ElementKind::F64, ElementKind::F16),
    (ElementKind::F64, ElementKind::Bf16),
    (ElementKind::F64, ElementKind::F32),
    (I32, ElementKind::F32),
    (ElementKind::U32, ElementKind::F32),
    (ElementKind::I64, ElementKind::F32),
    (I32, ElementKind::F16),
    (I32, ElementKind::Bf16),
    (ElementKind::U32, ElementKind::F16),
];

#[test]
fn the_printed_c_of_a_directed_cast_names_no_hardware_conversion() {
    for (from, to) in PRINTED {
        for mode in MODES {
            let k = convert("guard", (from, to), mode, 1);
            let g = CpuC
                .lower_kernel(&k)
                .unwrap_or_else(|e| panic!("{from:?} -> {to:?} {mode:?}: {e}"));
            assert_eq!(
                names_hardware(&g.source),
                None,
                "{from:?} -> {to:?} {mode:?} names a hardware conversion:\n{}",
                g.source
            );
        }
    }
}

/// The guard fires: the same printed C with an intrinsic, an assembly statement or a vendor call spliced in is refused.
#[test]
fn the_guard_catches_a_spliced_in_intrinsic() {
    let k = convert(
        "mut",
        (ElementKind::F64, ElementKind::F32),
        RoundMode::TowardZero,
        1,
    );
    let g = CpuC.lower_kernel(&k).expect("lowers");
    for bad in [
        "_mm_cvtsd_ss",
        "__asm__ volatile (\"\")",
        "__float2half_rz",
        "__builtin_ia32_cvtsd2ss",
        "fesetround(FE_UPWARD)",
    ] {
        let mutated = g.source.replacen("nextafterf", bad, 1);
        assert_ne!(mutated, g.source, "the mutation applied");
        assert!(names_hardware(&mutated).is_some(), "{bad} is caught");
    }
}

/// The forms with no plain-C spelling still decline by name.
#[test]
fn the_other_directed_conversions_decline_by_name() {
    let declined = [
        (ElementKind::I64, ElementKind::F16, RoundMode::TowardZero),
        (ElementKind::U64, ElementKind::F32, RoundMode::TowardZero),
        (ElementKind::F32, ElementKind::F16, RoundMode::NearestAway),
        (ElementKind::F64, ElementKind::F32, RoundMode::NearestAway),
        (ElementKind::I64, ElementKind::F64, RoundMode::TowardZero),
    ];
    for (from, to, mode) in declined {
        let k = convert("decl", (from, to), mode, 1);
        let err = CpuC
            .lower_kernel(&k)
            .expect_err("a form with no plain-C spelling declines");
        assert!(
            err.to_string().contains("NearestEven") || err.to_string().contains("no "),
            "{from:?} -> {to:?} {mode:?}: declined by name: {err}"
        );
    }
}
