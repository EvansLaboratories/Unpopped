// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP U24: the `multimem` refusals that the PTX ISA (9.5, section 9.7.10.15, read 2026-11-29) has a form for. `multimem.ld_reduce`
//! takes `.s64`/`.u64` (`min`, `max`, and `add` on `.u64`) and `.f64` (`add`); `multimem.red` takes `.relaxed` or `.release` and
//! `.cta`/`.cluster`/`.gpu`/`.sys`. What the ISA has no form for stays refused, by name, with the reason in the message: no
//! `.min`/`.max` on `.f32` or `.f64`, no integer narrower than 32 bits, no old value (`multimem.red` has no destination), no
//! `.acquire`/`.acq_rel`/`.seq_cst` on a `red`.

use unpopped::exec::Scope;
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{AtomicOp, Block, KernelError, KernelFn, MemoryOrder, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch_devices;
use unpopped_vocab::ElementKind::{self, F32, F64, I8, I32, I64, U8, U32, U64};

#[allow(
    dead_code,
    reason = "the shared support module is included whole by #[path]; each test file uses a subset of it"
)]
#[path = "support/device_peer.rs"]
mod fixture;
use fixture::D;
#[allow(
    dead_code,
    reason = "the shared support module is included whole by #[path]; each test file uses a subset of it"
)]
#[path = "support/multicast.rs"]
mod mc;
use mc::{all_reduce, ld_reduce, one, reduce_inputs};

const N: usize = 4;
const ACQ: MemoryOrder = MemoryOrder::Acquire;
/// The high bit of a 64-bit word.
const HIGH: u64 = 1 << 63;

fn buffer(dtype: ElementKind, bytes: Vec<u8>) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::new(dtype, vec![N as i64], vec![1], bytes))
}

fn le64(vals: &[u64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Per device the three buffers `inp`, `acc`, `res` of 64-bit words; `inp[i]` is `value(device) + i`.
fn devices64(elem: ElementKind, value: impl Fn(u64) -> u64) -> Vec<Vec<KernelArg>> {
    (0..D as u64)
        .map(|d| {
            let inp: Vec<u64> = (0..N as u64).map(|i| value(d).wrapping_add(i)).collect();
            vec![
                buffer(elem, le64(&inp)),
                buffer(elem, le64(&[0; N])),
                buffer(elem, le64(&[0; N])),
            ]
        })
        .collect()
}

fn run(k: &KernelFn, mut devices: Vec<Vec<KernelArg>>) -> Result<Vec<Vec<KernelArg>>, KernelTrap> {
    assert_eq!(check_kernel(k), Ok(()), "well formed");
    run_launch_devices(k, &mut devices)?;
    Ok(devices)
}

/// `res` (argument 2) of device 0 as raw 64-bit words.
fn res64(out: &[Vec<KernelArg>]) -> Vec<u64> {
    let KernelArg::Buffer(b) = &out[0][2] else {
        unreachable!("a buffer")
    };
    b.bytes
        .chunks(8)
        .map(|w| u64::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

fn reduce(elem: ElementKind, op: AtomicOp, devs: Vec<Vec<KernelArg>>) -> Vec<u64> {
    res64(&run(&reduce_inputs(elem, (op, ACQ)), devs).expect("runs"))
}

#[test]
fn an_ld_reduce_on_u64_orders_unsigned_and_adds_past_32_bits() {
    // device 0 holds 1 + i, device 1 holds 2^63 + i, device 2 holds 5 + i: a signed compare would pick 5 + i as the maximum
    let value = |d: u64| [1, HIGH, 5][d as usize];
    let devs = || devices64(U64, value);
    let (min, max, add) = (AtomicOp::Min, AtomicOp::Max, AtomicOp::Add);
    assert_eq!(reduce(U64, min, devs()), [1, 2, 3, 4]);
    assert_eq!(
        reduce(U64, max, devs()),
        [HIGH, HIGH + 1, HIGH + 2, HIGH + 3]
    );
    assert_eq!(
        reduce(U64, add, devs()),
        [HIGH + 6, HIGH + 9, HIGH + 12, HIGH + 15]
    );
}

#[test]
fn an_ld_reduce_on_i64_orders_signed_and_adds_with_wrap() {
    // device 0 holds -2^40 + i, device 1 holds 7 + i, device 2 holds 2^40 + i
    let value = |d: u64| [(-(1i64 << 40)) as u64, 7, 1 << 40][d as usize];
    let devs = || devices64(I64, value);
    let lo = (-(1i64 << 40)) as u64;
    assert_eq!(
        reduce(I64, AtomicOp::Min, devs()),
        [lo, lo + 1, lo + 2, lo + 3]
    );
    let hi = 1u64 << 40;
    assert_eq!(
        reduce(I64, AtomicOp::Max, devs()),
        [hi, hi + 1, hi + 2, hi + 3]
    );
    // -2^40 + 7 + 2^40 = 7, then 3 more per element
    assert_eq!(reduce(I64, AtomicOp::Add, devs()), [7, 10, 13, 16]);
    // a sum that wraps past i64::MAX comes back modulo 2^64, as `.add.u64` does
    let wrap = |d: u64| [i64::MAX as u64, 1, 0][d as usize];
    assert_eq!(reduce(I64, AtomicOp::Add, devices64(I64, wrap))[0], HIGH);
}

#[test]
fn an_ld_reduce_add_on_f64_sums_every_device() {
    // device d holds 0.5 * (d + 1) + 0.25 * i, every partial sum exact in f64
    let devs: Vec<Vec<KernelArg>> = (0..D as u32)
        .map(|d| {
            let f = |v: &[f64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
            let inp: Vec<f64> = (0..N)
                .map(|i| 0.5 * f64::from(d + 1) + 0.25 * i as f64)
                .collect();
            vec![
                buffer(F64, f(&inp)),
                buffer(F64, f(&[0.0; N])),
                buffer(F64, f(&[0.0; N])),
            ]
        })
        .collect();
    let out = run(&reduce_inputs(F64, (AtomicOp::Add, ACQ)), devs).expect("runs");
    let got: Vec<f64> = res64(&out).into_iter().map(f64::from_bits).collect();
    assert_eq!(got, [3.0, 3.75, 4.5, 5.25]);
}

/// The message a refused `ld_reduce` of `elem` by `op` carries, or `None` when the checker admits it.
fn ld_reduce_refusal(elem: ElementKind, op: AtomicOp) -> Option<&'static str> {
    match check_kernel(&one(elem, ld_reduce(0, 0, (op, ACQ)))) {
        Err(KernelError::MulticastUnsupported { what }) => Some(what),
        _ => None,
    }
}

#[test]
fn what_the_isa_has_no_ld_reduce_for_stays_refused_with_its_reason() {
    // `.min`/`.max` take no `.f32` or `.f64`; no integer type is narrower than 32 bits
    for (elem, op) in [
        (F32, AtomicOp::Min),
        (F32, AtomicOp::Max),
        (F64, AtomicOp::Min),
    ] {
        let why = ld_reduce_refusal(elem, op).unwrap_or_else(|| panic!("{elem:?} {op:?}"));
        assert!(why.contains("no .min/.max on .f32 or .f64"), "{why}");
    }
    for elem in [I8, U8] {
        let why = ld_reduce_refusal(elem, AtomicOp::Add).expect("refused");
        assert!(why.contains("narrower than 32 bits"), "{why}");
    }
    // the controls: the forms the ISA does have are admitted
    for (elem, op) in [
        (I64, AtomicOp::Add),
        (I64, AtomicOp::Min),
        (U64, AtomicOp::Max),
        (F64, AtomicOp::Add),
        (F32, AtomicOp::Add),
        (I32, AtomicOp::Min),
    ] {
        assert_eq!(ld_reduce_refusal(elem, op), None, "{elem:?} {op:?}");
    }
}

/// `all_reduce(I32, Add)` with its `AtomicRmw` given `order` and `scope`.
fn red_with(order: MemoryOrder, scope: Scope) -> KernelFn {
    let mut k = all_reduce(I32, AtomicOp::Add, Some(Scope::System));
    for st in &mut k.body.0 {
        if let Stmt::AtomicRmw {
            order: o, scope: s, ..
        } = st
        {
            (*o, *s) = (order, scope);
        }
    }
    k
}

fn red_refusal(order: MemoryOrder, scope: Scope) -> Option<&'static str> {
    match check_kernel(&red_with(order, scope)) {
        Err(KernelError::MulticastUnsupported { what }) => Some(what),
        _ => None,
    }
}

#[test]
fn a_red_takes_relaxed_or_release_at_every_scope_multimem_has() {
    let ok = [Scope::Block, Scope::Cluster, Scope::Device, Scope::System];
    for order in [MemoryOrder::Relaxed, MemoryOrder::Release] {
        for scope in ok {
            assert_eq!(red_refusal(order, scope), None, "{order:?} {scope:?}");
        }
    }
    for order in [ACQ, MemoryOrder::AcqRel, MemoryOrder::SeqCst] {
        let why = red_refusal(order, Scope::System).expect("refused");
        assert!(why.contains("Relaxed or Release"), "{order:?}: {why}");
    }
    for scope in [Scope::Thread, Scope::Subgroup, Scope::Warpgroup] {
        let why = red_refusal(MemoryOrder::Release, scope).expect("refused");
        assert!(
            why.contains(".cta, .cluster, .gpu, .sys"),
            "{scope:?}: {why}"
        );
    }
}

#[test]
fn a_red_has_no_old_value_because_multimem_red_has_no_destination() {
    let mut k = red_with(MemoryOrder::Release, Scope::System);
    for st in &mut k.body.0 {
        if let Stmt::AtomicRmw { old, .. } = st {
            *old = Some(0);
        }
    }
    let Err(KernelError::MulticastUnsupported { what }) = check_kernel(&k) else {
        panic!("an old value is refused");
    };
    assert!(what.contains("no destination"), "{what}");
}

fn int_devices() -> Vec<Vec<KernelArg>> {
    let le = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    (0..D as i32)
        .map(|d| {
            let inp: Vec<i32> = (0..N as i32).map(|i| 10 * (d + 1) + i).collect();
            vec![
                buffer(I32, le(&inp)),
                buffer(I32, le(&[0; N])),
                buffer(I32, le(&[0; N])),
            ]
        })
        .collect()
}

fn res32(out: &[Vec<KernelArg>]) -> Vec<i32> {
    let KernelArg::Buffer(b) = &out[0][2] else {
        unreachable!("a buffer")
    };
    b.bytes
        .chunks(4)
        .map(|w| i32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

#[test]
fn a_system_red_gives_the_same_all_reduce_at_either_order() {
    for order in [MemoryOrder::Release, MemoryOrder::Relaxed] {
        let out = run(&red_with(order, Scope::System), int_devices()).expect("runs");
        assert_eq!(res32(&out), [60, 63, 66, 69], "{order:?}");
    }
}

/// `red_with`, with the `AtomicRmw` guarded by `if rank == 0`, so only device 0 reduces.
fn red_on_device_zero(order: MemoryOrder, scope: Scope) -> KernelFn {
    let mut k = red_with(order, scope);
    for st in &mut k.body.0 {
        if matches!(st, Stmt::AtomicRmw { .. }) {
            let red = std::mem::replace(st, Stmt::barrier(Scope::Block));
            let is_zero = ScalarExpr::Binary(
                BinaryOp::CmpEq,
                Box::new(fixture::rank()),
                Box::new(fixture::c(0)),
            );
            *st = Stmt::If {
                cond: is_zero,
                then: Block(vec![red]),
                els: Block(vec![]),
            };
        }
    }
    k
}

#[test]
fn a_narrower_scope_is_a_race_across_devices_and_runs_when_one_device_reduces() {
    // the scope is what the oracle's race detector reads: a `.gpu` red does not order against another device's, as an atomic's scope
    // does not (the same elements, so the devices conflict) ...
    for scope in [Scope::Block, Scope::Cluster, Scope::Device] {
        let all = red_with(MemoryOrder::Relaxed, scope);
        assert_eq!(check_kernel(&all), Ok(()), "{scope:?}");
        let got = run_launch_devices(&all, &mut int_devices());
        assert_eq!(got, Err(KernelTrap::DataRace), "{scope:?}");
        // ... and with one device reducing nothing conflicts across devices, so the same statement runs: device 0's own inputs
        let one_dev = red_on_device_zero(MemoryOrder::Relaxed, scope);
        let out = run(&one_dev, int_devices()).expect("runs");
        assert_eq!(res32(&out), [10, 11, 12, 13], "{scope:?}");
    }
}

/// Bytes per element of the 32- and 64-bit types these tests use.
fn width_of(elem: ElementKind) -> usize {
    if matches!(elem, I32 | U32) { 4 } else { 8 }
}

// ---- U24b: the bitwise ops, 64-bit `red`, `F64` `red` -------------------------------------------------------------

/// The ops a bitwise `.and`/`.or`/`.xor` multimem form has (`.b32`, `.b64`), with the host fold that is their meaning.
const BITWISE: [(AtomicOp, fn(u64, u64) -> u64); 3] = [
    (AtomicOp::And, |a, b| a & b),
    (AtomicOp::Or, |a, b| a | b),
    (AtomicOp::Xor, |a, b| a ^ b),
];

/// Per device, `inp[i] = base[device] + i` (wrapping) in `elem`'s width, `acc` filled with `init`, `res` zeros.
fn devices_of(elem: ElementKind, (base, init): ([u64; 3], u64)) -> Vec<Vec<KernelArg>> {
    let width = width_of(elem);
    let bytes = |v: &[u64]| -> Vec<u8> {
        v.iter()
            .flat_map(|x| x.to_le_bytes()[..width].to_vec())
            .collect()
    };
    (0..D as usize)
        .map(|d| {
            let inp: Vec<u64> = (0..N as u64).map(|i| base[d].wrapping_add(i)).collect();
            let all = |x: u64| vec![x; N];
            vec![
                buffer(elem, bytes(&inp)),
                buffer(elem, bytes(&all(init))),
                buffer(elem, bytes(&all(0))),
            ]
        })
        .collect()
}

/// `res` of device 0 as words of `elem`'s width, zero-extended.
fn res_words(out: &[Vec<KernelArg>], elem: ElementKind) -> Vec<u64> {
    let width = width_of(elem);
    let KernelArg::Buffer(b) = &out[0][2] else {
        unreachable!("a buffer")
    };
    b.bytes
        .chunks(width)
        .map(|w| {
            let mut x = [0u8; 8];
            x[..width].copy_from_slice(w);
            u64::from_le_bytes(x)
        })
        .collect()
}

/// The word `elem` keeps of a host 64-bit value.
fn mask(elem: ElementKind, x: u64) -> u64 {
    if width_of(elem) == 4 {
        x & 0xFFFF_FFFF
    } else {
        x
    }
}

#[test]
fn an_ld_reduce_takes_and_or_xor_on_32_and_64_bit_integers() {
    let base = [
        0xF0F0_F0F0_F0F0_F0F0u64,
        0x0FF0_0FF0_0FF0_0FF0,
        0x1234_5678_9ABC_DEF0,
    ];
    for elem in [I32, U32, I64, U64] {
        for (op, fold) in BITWISE {
            let want: Vec<u64> = (0..N as u64)
                .map(|i| {
                    mask(
                        elem,
                        base.iter()
                            .map(|b| b.wrapping_add(i))
                            .fold(None, |a: Option<u64>, x| Some(a.map_or(x, |a| fold(a, x))))
                            .unwrap(),
                    )
                })
                .collect();
            let k = reduce_inputs(elem, (op, ACQ));
            let out = run(&k, devices_of(elem, (base, 0))).expect("runs");
            assert_eq!(res_words(&out, elem), want, "{elem:?} {op:?}");
        }
    }
}

/// The `init` a `red` by `op` on `elem` starts from, so every device's contribution counts.
fn red_init(elem: ElementKind, op: AtomicOp) -> u64 {
    let signed = matches!(elem, I32 | I64);
    let bits = width_of(elem) * 8;
    match (op, signed) {
        (AtomicOp::Min | AtomicOp::And, false) | (AtomicOp::And, true) => mask(elem, u64::MAX),
        (AtomicOp::Min, true) => (1u64 << (bits - 1)) - 1,
        (AtomicOp::Max, true) => 1u64 << (bits - 1),
        _ => 0,
    }
}

/// The host meaning of `op` over `a` then `b` as `elem` values.
fn host_op(elem: ElementKind, op: AtomicOp, (a, b): (u64, u64)) -> u64 {
    let signed = matches!(elem, I32 | I64);
    let bits = width_of(elem) * 8;
    let sx = |x: u64| ((x << (64 - bits)) as i64) >> (64 - bits);
    let r = match op {
        AtomicOp::Add => a.wrapping_add(b),
        AtomicOp::And => a & b,
        AtomicOp::Or => a | b,
        AtomicOp::Xor => a ^ b,
        AtomicOp::Min if signed => sx(a).min(sx(b)) as u64,
        AtomicOp::Max if signed => sx(a).max(sx(b)) as u64,
        AtomicOp::Min => a.min(b),
        _ => a.max(b),
    };
    mask(elem, r)
}

#[test]
fn a_red_takes_every_op_multimem_has_on_32_and_64_bit_integers() {
    let base = [3u64, 0x8000_0000_0000_0007, 0xFFFF_FFFF_FFFF_FFF0];
    let ops = [
        AtomicOp::Add,
        AtomicOp::Min,
        AtomicOp::Max,
        AtomicOp::And,
        AtomicOp::Or,
        AtomicOp::Xor,
    ];
    for elem in [I32, U32, I64, U64] {
        for op in ops {
            let init = red_init(elem, op);
            let want: Vec<u64> = (0..N as u64)
                .map(|i| {
                    let from = base.iter().map(|b| mask(elem, b.wrapping_add(i)));
                    from.fold(init, |a, x| host_op(elem, op, (a, x)))
                })
                .collect();
            let k = all_reduce(elem, op, Some(Scope::System));
            let out = run(&k, devices_of(elem, (base, init))).expect("runs");
            assert_eq!(res_words(&out, elem), want, "{elem:?} {op:?}");
        }
    }
}

#[test]
fn a_red_add_on_f64_sums_every_device() {
    let f = |v: &[f64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let devs: Vec<Vec<KernelArg>> = (0..D as u32)
        .map(|d| {
            let inp: Vec<f64> = (0..N)
                .map(|i| 0.5 * f64::from(d + 1) + 0.25 * i as f64)
                .collect();
            vec![
                buffer(F64, f(&inp)),
                buffer(F64, f(&[0.0; N])),
                buffer(F64, f(&[0.0; N])),
            ]
        })
        .collect();
    let out = run(&all_reduce(F64, AtomicOp::Add, Some(Scope::System)), devs).expect("runs");
    let got: Vec<f64> = res_words(&out, F64)
        .into_iter()
        .map(f64::from_bits)
        .collect();
    assert_eq!(got, [3.0, 3.75, 4.5, 5.25]);
}

fn red_op_refusal(elem: ElementKind, op: AtomicOp) -> Option<&'static str> {
    let mut k = all_reduce(elem, op, Some(Scope::System));
    k.params.truncate(3);
    match check_kernel(&k) {
        Err(KernelError::MulticastUnsupported { what }) => Some(what),
        _ => None,
    }
}

#[test]
fn what_the_isa_has_no_form_for_stays_refused_for_the_bitwise_ops_and_the_old_ops() {
    // `.and`/`.or`/`.xor` take `.b32`/`.b64` only; no exchange, increment or decrement exists for `red` or `ld_reduce`
    for elem in [F32, F64] {
        for (op, _) in BITWISE {
            let why = red_op_refusal(elem, op).unwrap_or_else(|| panic!("{elem:?} {op:?}"));
            assert!(why.contains(".and/.or/.xor"), "{why}");
            assert!(ld_reduce_refusal(elem, op).is_some(), "{elem:?} {op:?}");
        }
    }
    for op in [AtomicOp::Exchange, AtomicOp::Inc, AtomicOp::Dec] {
        assert!(red_op_refusal(I32, op).is_some(), "red {op:?}");
        assert!(ld_reduce_refusal(I32, op).is_some(), "ld_reduce {op:?}");
    }
    // the controls
    for (elem, op) in [
        (I64, AtomicOp::Xor),
        (U32, AtomicOp::And),
        (U64, AtomicOp::Max),
        (F64, AtomicOp::Add),
    ] {
        assert_eq!(red_op_refusal(elem, op), None, "{elem:?} {op:?}");
    }
}
