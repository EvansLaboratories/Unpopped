// SPDX-License-Identifier: MIT OR Apache-2.0
//! The multimem forms this crate keeps refusing, pinned so that lifting one fails a test (ROADMAP U24, remainder).
//!
//! The reduce and reduce-store forms are admitted for a closed list of elements and ops (`kernel_check.rs`,
//! `multicast_ld_reduce_ok` and `multicast_red_ok`). Everything else refuses by name with `MulticastUnsupported`: the 8-bit
//! floating-point elements (of every encoding `ElementKind` has), integers narrower than 32 bits, an op outside the list. The
//! tables below are written out in full and compared with the checker over **every** `ElementKind` and every op, so a
//! change that admits a new element or op, FP8 included, fails here until a person decides it and edits the table.
//!
//! Two forms have no IR to refuse: an accumulation precision and a vector width are not fields of `Stmt::AtomicRmw` or
//! `Stmt::MulticastLoadReduce`. [`the_statements_carry_no_precision_or_width_field`] destructures both without `..`, so adding a
//! field fails to compile here and sends the author to this file.

use unpopped::exec::Scope;
use unpopped::kernel::{AtomicOp, KernelError, KernelFn, MemoryOrder, Stmt, check_kernel};
use unpopped_vocab::ElementKind::{self, Bf16, F16, F32, F64, I32, I64, U32, U64};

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
use mc::{all_reduce, ld_reduce, one};

const OPS: [AtomicOp; 6] = [
    AtomicOp::Add,
    AtomicOp::Min,
    AtomicOp::Max,
    AtomicOp::And,
    AtomicOp::Or,
    AtomicOp::Xor,
];

fn is_int_combine(op: AtomicOp) -> bool {
    true_for(op, &OPS)
}

fn true_for(op: AtomicOp, list: &[AtomicOp]) -> bool {
    list.contains(&op)
}

/// What `multimem.ld_reduce` is admitted for, written out (PTX ISA 9.5 section 9.7.10.15 as `docs/options-u24-multimem-gaps.md` records it).
fn ld_reduce_admitted(elem: ElementKind, op: AtomicOp) -> bool {
    match elem {
        I32 | U32 | I64 | U64 => is_int_combine(op),
        F16 | Bf16 => true_for(op, &[AtomicOp::Add, AtomicOp::Min, AtomicOp::Max]),
        F32 | F64 => op == AtomicOp::Add,
        _ => false,
    }
}

/// What `multimem.red` is admitted for, written out.
fn red_admitted(elem: ElementKind, op: AtomicOp) -> bool {
    match elem {
        I32 | U32 | I64 | U64 => is_int_combine(op),
        F32 | F16 | Bf16 | F64 => op == AtomicOp::Add,
        _ => false,
    }
}

/// `Ok(())` when the checker admits `k`, the refusal text of a `MulticastUnsupported` when it names one, and a panic for any other
/// error (a kernel that is ill-formed for another reason would pass a refusal test vacuously). A narrow element that cannot be the
/// kernel's compute type (`DtypeNotComputed`) is moved and stored as itself and computed in `f32`, as `support/multicast.rs` does for
/// `F16`/`Bf16`, so that it reaches the multicast gate.
fn verdict(k: &KernelFn) -> Result<(), &'static str> {
    let mut k = k.clone();
    if matches!(check_kernel(&k), Err(KernelError::DtypeNotComputed { .. })) {
        k.compute = F32;
    }
    match check_kernel(&k) {
        Ok(()) => Ok(()),
        Err(KernelError::MulticastUnsupported { what }) => Err(what),
        Err(other) => panic!("{} is ill-formed for another reason: {other:?}", k.name),
    }
}

/// The 8-bit floating-point elements, by name, so that a rename or a new encoding cannot drop one from the check silently.
const FP8: [ElementKind; 4] = [
    ElementKind::Fp8E4M3FN,
    ElementKind::Fp8E4M3FNUZ,
    ElementKind::Fp8E5M2,
    ElementKind::Fp8E5M2FNUZ,
];

#[test]
fn every_fp8_element_refuses_both_multimem_reductions_by_name() {
    for elem in FP8 {
        assert!(ElementKind::ALL.contains(&elem), "{elem:?}");
        for op in OPS {
            let ld = one(elem, ld_reduce(0, 0, (op, MemoryOrder::Acquire)));
            assert!(
                verdict(&ld).is_err(),
                "ld_reduce {elem:?} {op:?} is admitted"
            );
            let red = all_reduce(elem, op, Some(Scope::System));
            assert!(verdict(&red).is_err(), "red {elem:?} {op:?} is admitted");
        }
    }
}

#[test]
fn the_ld_reduce_table_is_the_admitted_list_for_every_element() {
    let mut refused_by_name = 0;
    for elem in ElementKind::ALL {
        for op in OPS {
            let k = one(elem, ld_reduce(0, 0, (op, MemoryOrder::Acquire)));
            match (ld_reduce_admitted(elem, op), verdict(&k)) {
                (true, Ok(())) => {}
                (false, Err(why)) => {
                    assert!(
                        why.contains("MulticastLoadReduce"),
                        "{elem:?} {op:?}: {why}"
                    );
                    refused_by_name += 1;
                }
                (want, got) => panic!(
                    "ld_reduce {elem:?} {op:?}: table says admitted={want}, checker says {got:?}"
                ),
            }
        }
    }
    // the control: the table refuses something, and it admits something
    assert!(refused_by_name > 100, "{refused_by_name}");
    assert_eq!(
        verdict(&one(
            F32,
            ld_reduce(0, 0, (AtomicOp::Add, MemoryOrder::Acquire))
        )),
        Ok(())
    );
}

#[test]
fn the_red_table_is_the_admitted_list_for_every_element() {
    let mut refused_by_name = 0;
    for elem in ElementKind::ALL {
        for op in OPS {
            let k = all_reduce(elem, op, Some(Scope::System));
            match (red_admitted(elem, op), verdict(&k)) {
                (true, Ok(())) => {}
                (false, Err(why)) => {
                    assert!(
                        why.contains("multicast AtomicRmw"),
                        "{elem:?} {op:?}: {why}"
                    );
                    refused_by_name += 1;
                }
                (want, got) => {
                    panic!("red {elem:?} {op:?}: table says admitted={want}, checker says {got:?}")
                }
            }
        }
    }
    assert!(refused_by_name > 100, "{refused_by_name}");
    assert_eq!(
        verdict(&all_reduce(F32, AtomicOp::Add, Some(Scope::System))),
        Ok(())
    );
}

#[test]
fn the_statements_carry_no_precision_or_width_field() {
    // no `..`: a field for an accumulation precision or a vector width fails to compile here
    let ld = ld_reduce(0, 0, (AtomicOp::Add, MemoryOrder::Acquire));
    let Stmt::MulticastLoadReduce {
        local: _,
        place: _,
        op: _,
        order: _,
    } = ld
    else {
        panic!("ld_reduce builds a MulticastLoadReduce");
    };
    let k = all_reduce(F32, AtomicOp::Add, None);
    let red = k
        .body
        .0
        .iter()
        .find(|s| matches!(s, Stmt::AtomicRmw { .. }))
        .expect("a red");
    let Stmt::AtomicRmw {
        op: _,
        place: _,
        value: _,
        old: _,
        order: _,
        scope: _,
    } = red
    else {
        panic!("the red is an AtomicRmw");
    };
}
