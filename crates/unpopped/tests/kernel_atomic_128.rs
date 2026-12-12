// SPDX-License-Identifier: MIT OR Apache-2.0
//! **128-bit atomics** (ROADMAP U64): `Add`, `Max`, `Min`, `And`, `Or`, `Xor`, `Exchange` and `AtomicCas` on `I128`/`U128`
//! elements. Every value used here differs above bit 64, so a 64-bit shortcut shows.

use unpopped::exec::{LaunchShape, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    AtomicOp, Block, BufferRole, KernelFn, LocalDecl, MemoryOrder, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

fn at(buffer: u32, i: i64) -> Place {
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::ConstInt(i128::from(i), ElementKind::I32)],
    }
}

/// `local 0 = inp[0]`, `local 1 = inp[1]`, one atomic on `acc[0]` keeping the old value, stored to `acc[1]`.
fn kernel(t: ElementKind, atomic: Stmt) -> KernelFn {
    let body = vec![
        Stmt::Load {
            local: 0,
            place: at(0, 0),
        },
        Stmt::Load {
            local: 1,
            place: at(0, 1),
        },
        atomic,
        Stmt::Store {
            place: at(1, 1),
            value: ScalarExpr::Local(2),
        },
    ];
    let params = vec![
        Param::buffer("inp", t, BufferRole::Read, Some(1)),
        Param::buffer("acc", t, BufferRole::ReadWrite, Some(1)),
    ];
    let locals = (0..3).map(|_| LocalDecl::scalar(t)).collect();
    KernelFn::new("wide_atomic", ElementKind::I32, params, locals, Block(body))
        .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn cas() -> Stmt {
    Stmt::AtomicCas {
        place: at(1, 0),
        expected: ScalarExpr::Local(0),
        desired: ScalarExpr::Local(1),
        old: Some(2),
        order: MemoryOrder::Relaxed,
        scope: Scope::Device,
    }
}

fn rmw(op: AtomicOp) -> Stmt {
    Stmt::AtomicRmw {
        op,
        place: at(1, 0),
        value: ScalarExpr::Local(1),
        old: Some(2),
        order: MemoryOrder::Relaxed,
        scope: Scope::Device,
    }
}

/// `acc` after the kernel, from `inp` and `acc[0] = before`.
fn run(t: ElementKind, atomic: Stmt, inp: [u128; 2], before: u128) -> [u128; 2] {
    let k = kernel(t, atomic);
    assert_eq!(check_kernel(&k), Ok(()), "{t:?}");
    let buf = |v: [u128; 2]| {
        let bytes = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        KernelArg::Buffer(TypedBuffer::new(t, vec![2], vec![1], bytes))
    };
    let mut args = vec![buf(inp), buf([before, 0])];
    run_launch(&k, &mut args).unwrap();
    let KernelArg::Buffer(b) = &args[1] else {
        unreachable!()
    };
    std::array::from_fn(|i| u128::from_le_bytes(b.bytes[16 * i..16 * i + 16].try_into().unwrap()))
}

const HIGH: u128 = (1 << 127) | 5;

#[test]
fn a_compare_and_swap_compares_all_128_bits_and_returns_the_old_value() {
    for t in [ElementKind::I128, ElementKind::U128] {
        assert_eq!(run(t, cas(), [HIGH, 9], HIGH), [9, HIGH], "{t:?} equal");
        // equal in the low 64 bits only: no swap
        assert_eq!(run(t, cas(), [5, 9], HIGH), [HIGH, HIGH], "{t:?} differs");
    }
}

#[test]
fn an_exchange_moves_the_whole_value() {
    for t in [ElementKind::I128, ElementKind::U128] {
        let got = run(t, rmw(AtomicOp::Exchange), [0, HIGH], u128::MAX);
        assert_eq!(got, [HIGH, u128::MAX], "{t:?}");
    }
}

/// `acc[0] (op) inp[1]` for both element types: the new value and the returned old one.
#[test]
fn arithmetic_and_bit_ops_act_on_all_128_bits() {
    const LOW_ONES: u128 = (1 << 64) - 1;
    let neg = u128::MAX; // -1 as I128, the largest U128
    for (t, op, before, value, want) in [
        // the carry crosses bit 64
        (ElementKind::U128, AtomicOp::Add, LOW_ONES, 1, 1 << 64),
        (ElementKind::I128, AtomicOp::Add, LOW_ONES, 1, 1 << 64),
        // wraps
        (ElementKind::U128, AtomicOp::Add, neg, 2, 1),
        // signed and unsigned order differ
        (ElementKind::U128, AtomicOp::Max, neg, 5, neg),
        (ElementKind::I128, AtomicOp::Max, neg, 5, 5),
        (ElementKind::U128, AtomicOp::Min, neg, 5, 5),
        (ElementKind::I128, AtomicOp::Min, neg, 5, neg),
        (
            ElementKind::U128,
            AtomicOp::And,
            HIGH,
            (1 << 127) | 4,
            (1 << 127) | 4,
        ),
        (ElementKind::U128, AtomicOp::Or, HIGH, 2, HIGH | 2),
        (ElementKind::U128, AtomicOp::Xor, HIGH, HIGH, 0),
    ] {
        let got = run(t, rmw(op), [0, value], before);
        assert_eq!(got, [want, before], "{t:?} {op:?} {before:#x} {value:#x}");
    }
}

#[test]
fn an_inc_on_128_bits_and_a_256_bit_atomic_are_refused() {
    for op in [AtomicOp::Inc, AtomicOp::Dec] {
        assert!(
            check_kernel(&kernel(ElementKind::U128, rmw(op))).is_err(),
            "{op:?}"
        );
    }
    assert!(check_kernel(&kernel(ElementKind::U256, cas())).is_err());
    assert!(check_kernel(&kernel(ElementKind::U256, rmw(AtomicOp::Exchange))).is_err());
}
