// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The serial C of a multicast store and reduction agrees with the launch interpreter** (ROADMAP U12 slice 3, the
//! cpu-c reference): a `Place::Multicast` `Store` or `AtomicRmw` is spelled as a loop over the devices of the launch,
//! each iteration a lookup in the table of that device's buffers. The semantics are
//! `crates/unpopped/tests/kernel_multicast.rs`; this file compiles the C with a host compiler, runs it, and compares the
//! written bytes of every device with the interpreter's. The seeded mutants of the emitted C each have to change them.

use unpopped::exec::Scope;
use unpopped::kernel::{AtomicOp, KernelFn, MemoryOrder};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch_devices;
use unpopped_vocab::ElementKind;

#[path = "support/cc.rs"]
mod cc;
// The shared compile-and-run drivers; this file uses a subset of them.
#[allow(
    dead_code,
    reason = "the shared support module is included whole by #[path]; each test file uses a subset of it"
)]
#[path = "support/devices_run.rs"]
mod devices_run;
#[allow(
    dead_code,
    reason = "the shared support module is included whole by #[path]; each test file uses a subset of it"
)]
#[path = "support/kernel_run.rs"]
mod kernel_run;
#[allow(
    dead_code,
    reason = "the shared support module is included whole by #[path]; each test file uses a subset of it"
)]
#[path = "support/launch_run.rs"]
mod launch_run;
// The fixtures shared with the oracle's test; each file uses part of them.
#[allow(
    dead_code,
    reason = "the shared support module is included whole by #[path]; each test file uses a subset of it"
)]
#[path = "support/device_peer.rs"]
mod fixture;
#[allow(
    dead_code,
    reason = "the shared support module is included whole by #[path]; each test file uses a subset of it"
)]
#[path = "support/multicast.rs"]
mod mc;
use devices_run::{run_c_devices, written_devices};
use fixture::{D, I32};
use mc::{all_reduce, broadcast, ld_reduce_then_st, reduce_inputs, st_then_ld_reduce};

const F32: ElementKind = ElementKind::F32;
/// Elements of every buffer: one per thread of a device (2 blocks of 2).
const N: usize = 4;

fn buffer(dtype: ElementKind, bytes: Vec<u8>) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::new(dtype, vec![N as i64], vec![1], bytes))
}

/// Per device: `inp[i] = 10 * (device + 1) + i`, `acc` filled with `init`, `res` zeros (all `I32`).
fn int_devices(init: i32) -> Vec<Vec<KernelArg>> {
    let le = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    (0..D as i32)
        .map(|d| {
            let inp: Vec<i32> = (0..N as i32).map(|i| 10 * (d + 1) + i).collect();
            vec![
                buffer(I32, le(&inp)),
                buffer(I32, le(&[init; N])),
                buffer(I32, le(&[0; N])),
            ]
        })
        .collect()
}

/// Per device: `inp[i] = 0.5 * (device + 1) + 0.25 * i`, `acc` and `res` zeros (all `F32`, every value exact).
fn float_devices() -> Vec<Vec<KernelArg>> {
    let le = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    (0..D as i32)
        .map(|d| {
            let inp: Vec<f32> = (0..N as i32)
                .map(|i| 0.5 * (d + 1) as f32 + 0.25 * i as f32)
                .collect();
            vec![
                buffer(F32, le(&inp)),
                buffer(F32, le(&[0.0; N])),
                buffer(F32, le(&[0.0; N])),
            ]
        })
        .collect()
}

/// The 16-bit pattern of `x`, which must be exactly representable (a normal number with at most 10 or 7 fraction bits
/// and an exponent in the narrow format's range).
fn narrow_bits(x: f32, dt: ElementKind) -> u16 {
    let bits = x.to_bits();
    if dt == ElementKind::Bf16 {
        assert_eq!(bits & 0xFFFF, 0, "{x} is not a bfloat16");
        return (bits >> 16) as u16;
    }
    assert_eq!(bits & 0x1FFF, 0, "{x} is not a binary16");
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    assert!(
        x == 0.0 || (1..31).contains(&exp),
        "{x} is outside the normal binary16 range"
    );
    if x == 0.0 {
        return sign as u16;
    }
    (sign | ((exp as u32) << 10) | ((bits & 0x7F_FFFF) >> 13)) as u16
}

/// Per device, a 16-bit float's `inp`, `acc` and `res`: values chosen so that device 0 holds `2048` (or `256` for
/// bfloat16) and the others `1`, where adding the devices in turn at 16 bits would round away what one `f32` sum keeps.
fn narrow_devices(dt: ElementKind) -> Vec<Vec<KernelArg>> {
    let le = |v: &[f32]| {
        v.iter()
            .flat_map(|x| narrow_bits(*x, dt).to_le_bytes())
            .collect::<Vec<u8>>()
    };
    let big = if dt == ElementKind::F16 {
        2048.0
    } else {
        256.0
    };
    (0..D as i32)
        .map(|d| {
            let inp = [
                if d == 0 { big } else { 1.0 },
                0.5 * (d + 1) as f32,
                -1.5 * d as f32,
                3.0 - d as f32,
            ];
            vec![
                buffer(dt, le(&inp)),
                buffer(dt, le(&[0.0; N])),
                buffer(dt, le(&[0.0; N])),
            ]
        })
        .collect()
}

/// Every kernel of the fixture with its devices' arguments, by name.
fn kernels() -> Vec<(&'static str, KernelFn, Vec<Vec<KernelArg>>)> {
    let sys = Some(Scope::System);
    vec![
        (
            "mc_red_add",
            all_reduce(I32, AtomicOp::Add, sys),
            int_devices(0),
        ),
        (
            "mc_red_min",
            all_reduce(I32, AtomicOp::Min, sys),
            int_devices(i32::MAX),
        ),
        (
            "mc_red_max",
            all_reduce(I32, AtomicOp::Max, sys),
            int_devices(i32::MIN),
        ),
        (
            "mc_red_f32",
            all_reduce(F32, AtomicOp::Add, sys),
            float_devices(),
        ),
        ("mc_st", broadcast(I32, sys), int_devices(-1)),
        ("mc_st_f32", broadcast(F32, sys), float_devices()),
        (
            "mc_st_f16",
            broadcast(ElementKind::F16, sys),
            narrow_devices(ElementKind::F16),
        ),
        (
            "mc_st_bf16",
            broadcast(ElementKind::Bf16, sys),
            narrow_devices(ElementKind::Bf16),
        ),
    ]
}

/// The `ld_reduce` kernels (ROADMAP U12 slice 4) with their devices' arguments, by name. A 16-bit element is decoded to
/// `float`, combined there and encoded once (ROADMAP U14), as the oracle does.
fn reduce_kernels() -> Vec<(&'static str, KernelFn, Vec<Vec<KernelArg>>)> {
    let acq = MemoryOrder::Acquire;
    vec![
        (
            "mc_ld_add",
            reduce_inputs(I32, (AtomicOp::Add, acq)),
            int_devices(0),
        ),
        (
            "mc_ld_min",
            reduce_inputs(I32, (AtomicOp::Min, MemoryOrder::Relaxed)),
            int_devices(0),
        ),
        (
            "mc_ld_max",
            reduce_inputs(I32, (AtomicOp::Max, acq)),
            int_devices(0),
        ),
        (
            "mc_ld_f32",
            reduce_inputs(F32, (AtomicOp::Add, acq)),
            float_devices(),
        ),
        (
            "mc_st_ld",
            st_then_ld_reduce(I32, (AtomicOp::Add, acq), Some(Scope::System)),
            int_devices(0),
        ),
        (
            "mc_ld_st",
            ld_reduce_then_st(I32, (AtomicOp::Add, acq)),
            int_devices(0),
        ),
    ]
    .into_iter()
    .chain(narrow_reduce_kernels())
    .chain(wide_reduce_kernels())
    .collect()
}

/// The high bit of a 64-bit word.
const HIGH: u64 = 1 << 63;

/// Per device, `inp[i] = base[device] + i` as 64-bit words (wrapping), `acc` and `res` zeros.
fn wide_devices(dt: ElementKind, base: [u64; 3]) -> Vec<Vec<KernelArg>> {
    let le = |v: &[u64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    (0..D)
        .map(|d| {
            let inp: Vec<u64> = (0..N as u64)
                .map(|i| base[d as usize].wrapping_add(i))
                .collect();
            vec![
                buffer(dt, le(&inp)),
                buffer(dt, le(&[0; N])),
                buffer(dt, le(&[0; N])),
            ]
        })
        .collect()
}

/// Per device, an `F64` `inp[i] = 0.5 * (device + 1) + 0.25 * i`, `acc` and `res` zeros (every sum exact).
fn f64_devices() -> Vec<Vec<KernelArg>> {
    let le = |v: &[f64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    (0..D)
        .map(|d| {
            let inp: Vec<f64> = (0..N)
                .map(|i| 0.5 * (d + 1) as f64 + 0.25 * i as f64)
                .collect();
            let f = ElementKind::F64;
            vec![
                buffer(f, le(&inp)),
                buffer(f, le(&[0.0; N])),
                buffer(f, le(&[0.0; N])),
            ]
        })
        .collect()
}

/// `ld_reduce` of `I64` and `U64` for `Add`, `Min` and `Max` (data that tells a signed compare from an unsigned one), of `F64` for
/// `Add`, and a `Relaxed` `red` (ROADMAP U24; the C does not read an order or a scope, the oracle does).
fn wide_reduce_kernels() -> Vec<(&'static str, KernelFn, Vec<Vec<KernelArg>>)> {
    let mut out = Vec::new();
    let signed = [(-(1i64 << 40)) as u64, 7, 1 << 40];
    for (name, dt, base) in [
        ("u64", ElementKind::U64, [1, HIGH, 5]),
        ("i64", ElementKind::I64, signed),
    ] {
        for (op_name, op) in [
            ("add", AtomicOp::Add),
            ("min", AtomicOp::Min),
            ("max", AtomicOp::Max),
        ] {
            let tag: &'static str = Box::leak(format!("mc_ld_{op_name}_{name}").into_boxed_str());
            let k = reduce_inputs(dt, (op, MemoryOrder::Acquire));
            out.push((tag, k, wide_devices(dt, base)));
        }
    }
    let f64_add = reduce_inputs(ElementKind::F64, (AtomicOp::Add, MemoryOrder::Acquire));
    out.push(("mc_ld_add_f64", f64_add, f64_devices()));
    out.extend(bitwise_ld_reduce_kernels());
    out.extend(wide_red_kernels());
    let mut relaxed = all_reduce(I32, AtomicOp::Add, Some(Scope::System));
    for st in &mut relaxed.body.0 {
        if let unpopped::kernel::Stmt::AtomicRmw { order, .. } = st {
            *order = MemoryOrder::Relaxed;
        }
    }
    out.push(("mc_red_relaxed", relaxed, int_devices(0)));
    out
}

/// Three 64-bit words whose bits every one of `and`, `or` and `xor` tells apart.
const BITS: [u64; 3] = [
    0xF0F0_F0F0_F0F0_F0F0,
    0x0FF0_0FF0_0FF0_0FF0,
    0x1234_5678_9ABC_DEF0,
];

/// The bitwise `ld_reduce` on 32- and 64-bit integers and the 64-bit and `F64` `red` (ROADMAP U24b); the data of `wide_devices` and
/// `int_devices` has bits that every one of `and`, `or` and `xor` tells apart.
fn bitwise_ld_reduce_kernels() -> Vec<(&'static str, KernelFn, Vec<Vec<KernelArg>>)> {
    let acq = MemoryOrder::Acquire;
    let (u, i) = (ElementKind::U64, ElementKind::I64);
    let base = BITS;
    vec![
        (
            "mc_ld_and_u64",
            reduce_inputs(u, (AtomicOp::And, acq)),
            wide_devices(u, base),
        ),
        (
            "mc_ld_or_u64",
            reduce_inputs(u, (AtomicOp::Or, acq)),
            wide_devices(u, base),
        ),
        (
            "mc_ld_xor_i64",
            reduce_inputs(i, (AtomicOp::Xor, acq)),
            wide_devices(i, base),
        ),
        (
            "mc_ld_xor_i32",
            reduce_inputs(I32, (AtomicOp::Xor, acq)),
            int_devices(0),
        ),
        (
            "mc_ld_and_i32",
            reduce_inputs(I32, (AtomicOp::And, acq)),
            int_devices(0),
        ),
    ]
}

/// The 64-bit and `F64` `red` kernels (ROADMAP U24b), on the same data.
fn wide_red_kernels() -> Vec<(&'static str, KernelFn, Vec<Vec<KernelArg>>)> {
    let sys = Some(Scope::System);
    let (u, i) = (ElementKind::U64, ElementKind::I64);
    let base = BITS;
    vec![
        (
            "mc_red_add_u64",
            all_reduce(u, AtomicOp::Add, sys),
            wide_devices(u, base),
        ),
        (
            "mc_red_xor_i64",
            all_reduce(i, AtomicOp::Xor, sys),
            wide_devices(i, base),
        ),
        (
            "mc_red_or_u64",
            all_reduce(u, AtomicOp::Or, sys),
            wide_devices(u, base),
        ),
        (
            "mc_red_add_f64",
            all_reduce(ElementKind::F64, AtomicOp::Add, sys),
            f64_devices(),
        ),
    ]
}

/// `ld_reduce` of `F16` and `Bf16` for `Add`, `Min` and `Max`, and the store-then-reduce form.
fn narrow_reduce_kernels() -> Vec<(&'static str, KernelFn, Vec<Vec<KernelArg>>)> {
    let mut out = Vec::new();
    for (name, dt) in [("f16", ElementKind::F16), ("bf16", ElementKind::Bf16)] {
        for (op_name, op) in [
            ("add", AtomicOp::Add),
            ("min", AtomicOp::Min),
            ("max", AtomicOp::Max),
        ] {
            let tag: &'static str = Box::leak(format!("mc_ld_{op_name}_{name}").into_boxed_str());
            out.push((
                tag,
                reduce_inputs(dt, (op, MemoryOrder::Acquire)),
                narrow_devices(dt),
            ));
        }
        let tag: &'static str = Box::leak(format!("mc_st_ld_{name}").into_boxed_str());
        out.push((
            tag,
            st_then_ld_reduce(
                dt,
                (AtomicOp::Add, MemoryOrder::Acquire),
                Some(Scope::System),
            ),
            narrow_devices(dt),
        ));
    }
    out
}

#[test]
fn a_multicast_store_and_reduction_agree_with_the_launch_interpreter() {
    for (tag, k, args) in kernels().into_iter().chain(reduce_kernels()) {
        devices_run::agree_devices(tag, &k, args);
    }
}

/// A seeded mutant of the emitted C: its name, the kernel and its arguments, and the text to replace and what replaces it.
struct Mutant {
    tag: &'static str,
    kernel: KernelFn,
    args: Vec<Vec<KernelArg>>,
    from: &'static str,
    to: &'static str,
}

fn mutants() -> Vec<Mutant> {
    let mut all = store_and_red_mutants();
    all.extend(ld_reduce_mutants());
    all.extend(narrow_ld_reduce_mutants());
    all.extend(wide_ld_reduce_mutants());
    all
}

/// Mutants of a multicast `Store` and `AtomicRmw` (slice 3).
fn store_and_red_mutants() -> Vec<Mutant> {
    let sys = Some(Scope::System);
    let red = |tag, from, to| Mutant {
        tag,
        kernel: all_reduce(I32, AtomicOp::Add, sys),
        args: int_devices(0),
        from,
        to,
    };
    let st = |tag, from, to| Mutant {
        tag,
        kernel: broadcast(I32, sys),
        args: int_devices(-1),
        from,
        to,
    };
    vec![
        // the reduction reaches the first device's copy only
        red("mc_mut_red_one", "md1 < 3; ++md1", "md1 < 1; ++md1"),
        // every device combines into the running device's own copy
        red(
            "mc_mut_red_self",
            "btab1[md1][o1] = (int)",
            "btab1[dev][o1] = (int)",
        ),
        // the store reaches the first device's copy only
        st("mc_mut_st_one", "md1 < 3; ++md1", "md1 < 1; ++md1"),
        // the store writes the running device's copy, not each in turn
        st(
            "mc_mut_st_self",
            "btab1[md1][o1] = mv1;",
            "btab1[dev][o1] = mv1;",
        ),
    ]
}

/// Mutants of a `MulticastLoadReduce` (slice 4): the devices' inputs reduced by `Add` (60 + 3 * i) and by `Min` (device 0
/// holds the minimum, so a mutant that reads only device 0 would go unnoticed by `Min`: each mutant's data has to tell it
/// apart).
/// The mutants of the 16-bit `ld_reduce` spelling (ROADMAP U14).
fn narrow_ld_reduce_mutants() -> Vec<Mutant> {
    let (add, min) = (
        (AtomicOp::Add, MemoryOrder::Acquire),
        (AtomicOp::Min, MemoryOrder::Relaxed),
    );
    vec![
        // a 16-bit minimum becomes a maximum
        Mutant {
            tag: "mc_mut_ld_min_f16",
            kernel: reduce_inputs(ElementKind::F16, (min.0, min.1)),
            args: narrow_devices(ElementKind::F16),
            from: "fminf(r0v, x0)",
            to: "fmaxf(r0v, x0)",
        },
        // a 16-bit sum rounds to the element after every device instead of once
        Mutant {
            tag: "mc_mut_ld_round_each_f16",
            kernel: reduce_inputs(ElementKind::F16, (add.0, add.1)),
            args: narrow_devices(ElementKind::F16),
            from: "r0v + x0",
            to: "unpopped_f16_load(unp_f16_enc(r0v + x0))",
        },
    ]
}

/// The mutants of the 64-bit `ld_reduce` spelling (ROADMAP U24): an unsigned maximum read as a signed one, and a minimum as a maximum.
fn wide_ld_reduce_mutants() -> Vec<Mutant> {
    let u = ElementKind::U64;
    let ld = |tag, (dt, op), base, (from, to)| Mutant {
        tag,
        kernel: reduce_inputs(dt, (op, MemoryOrder::Acquire)),
        args: wide_devices(dt, base),
        from,
        to,
    };
    let signed = [(-(1i64 << 40)) as u64, 7, 1 << 40];
    let bits = BITS;
    vec![
        // a 64-bit `and` becomes an `or`
        ld(
            "mc_mut_ld_and_u64",
            (u, AtomicOp::And),
            bits,
            ("r0v & x0", "r0v | x0"),
        ),
        // the unsigned compare becomes a signed one: 2^63 + i reads as negative and loses
        ld(
            "mc_mut_ld_max_signed",
            (u, AtomicOp::Max),
            [1, HIGH, 5],
            (
                "r0v > x0 ? r0v : x0",
                "(long long)r0v > (long long)x0 ? r0v : x0",
            ),
        ),
        // a signed minimum becomes a maximum
        ld(
            "mc_mut_ld_min_i64",
            (ElementKind::I64, AtomicOp::Min),
            signed,
            ("r0v < x0 ? r0v : x0", "r0v > x0 ? r0v : x0"),
        ),
    ]
}

fn ld_reduce_mutants() -> Vec<Mutant> {
    let ld = |tag, op, order, from, to| Mutant {
        tag,
        kernel: reduce_inputs(I32, (op, order)),
        args: int_devices(0),
        from,
        to,
    };
    let (add, min) = (
        (AtomicOp::Add, MemoryOrder::Acquire),
        (AtomicOp::Min, MemoryOrder::Relaxed),
    );
    vec![
        // the reduction reads the first device's copy only
        ld(
            "mc_mut_ld_one",
            add.0,
            add.1,
            "md0 < 3; ++md0",
            "md0 < 1; ++md0",
        ),
        // the first device's value is combined with the zero it starts from
        ld(
            "mc_mut_ld_seed",
            min.0,
            min.1,
            "md0 == 0 ? x0",
            "md0 < 0 ? x0",
        ),
        // a minimum becomes a maximum
        ld(
            "mc_mut_ld_op",
            min.0,
            min.1,
            "r0v < x0 ? r0v : x0",
            "r0v > x0 ? r0v : x0",
        ),
        // every device reads the running device's own copy
        ld(
            "mc_mut_ld_self",
            add.0,
            add.1,
            "x0 = btab0[md0][o0];",
            "x0 = btab0[dev][o0];",
        ),
    ]
}

#[test]
fn the_corpus_catches_seeded_mutants_of_the_emitted_multicast_code() {
    for Mutant {
        tag,
        kernel,
        args,
        from,
        to,
    } in mutants()
    {
        let mut want = args.clone();
        run_launch_devices(&kernel, &mut want).expect("the oracle runs it");
        let (want, _) = written_devices(&kernel, &want);
        let g = unpopped::backend::Backend::lower_kernel(&unpopped_cpu_c::CpuC, &kernel)
            .expect("lowers");
        assert_eq!(
            g.source.matches(from).count(),
            1,
            "{tag}: the anchor `{from}` is in the emitted C once:\n{}",
            g.source
        );
        let Some(ran) = run_c_devices(tag, &kernel, &args, |s| s.replacen(from, to, 1)) else {
            return;
        };
        assert_ne!(ran.outs, want, "{tag}: the mutant went unnoticed");
    }
}

/// The two-lane `red` (ROADMAP U12b): each lane is added into the pair of every device's copy.
#[test]
fn a_two_lane_red_agrees_on_two_devices() {
    use unpopped::exec::LaunchShape;
    use unpopped::ir::ScalarExpr;
    use unpopped::kernel::{Block, BufferRole, LocalDecl, Param, Stmt, check_kernel};

    let place = || ScalarExpr::ConstInt(0, I32);
    let load = Stmt::Load {
        local: 0,
        place: unpopped::kernel::Place::Logical {
            buffer: 0,
            coords: vec![place()],
        },
    };
    let red = Stmt::AtomicRmw {
        op: AtomicOp::Add,
        place: mc::multicast(1, place()),
        value: ScalarExpr::Local(0),
        old: None,
        order: MemoryOrder::Release,
        scope: Scope::System,
    };
    let k = KernelFn::new(
        "pair_red",
        F32,
        vec![
            Param::buffer("inp", ElementKind::F16, BufferRole::Read, Some(1)),
            Param::buffer("acc", ElementKind::F16, BufferRole::ReadWrite, Some(1)),
        ],
        vec![LocalDecl::packed(ElementKind::F16, 2)],
        Block(vec![load, red]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]).with_devices(2));
    assert_eq!(check_kernel(&k), Ok(()));
    for dt in [ElementKind::F16, ElementKind::Bf16] {
        let mut k = k.clone();
        for p in &mut k.params {
            *p = Param::buffer(
                p.name.clone(),
                dt,
                if p.name == "inp" {
                    BufferRole::Read
                } else {
                    BufferRole::ReadWrite
                },
                Some(1),
            );
        }
        k.locals = vec![LocalDecl::packed(dt, 2)];
        assert_eq!(check_kernel(&k), Ok(()), "{dt:?}");
        let tag = format!("mc_pair_red_{dt:?}");
        let mut devices = narrow_devices(dt);
        devices.truncate(2);
        devices.iter_mut().for_each(|d| d.truncate(k.params.len()));
        devices_run::agree_devices(&tag, &k, devices);
    }
}
