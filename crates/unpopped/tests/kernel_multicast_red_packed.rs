// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Round 27: the packed operand of a multicast red** (`kernel_check.rs`, `check_multicast_red`; ROADMAP U12b). A
//! `multimem.red.f16x2`/`.bf16x2` adds a pair of `F16` or `Bf16` lanes into two consecutive elements: the checker admits a
//! `Packed(elem, 2)` value for those two elements and no other packed value for any element. The earlier suites pin the scalar
//! table over every element, and none of them builds a packed operand, so a checker that admitted a pair of `F32` lanes, or
//! three lanes of `F16`, passed them.

use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    AtomicOp, Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, check_kernel,
};
use unpopped_vocab::ElementKind::{self, Bf16, F16, F32};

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
use fixture::{at, gid, load, local};

/// `acc[gid] += pack(lanes copies of local 0)` on every device, over buffers of `elem`.
fn red_of_pack(elem: ElementKind, lanes: usize) -> KernelFn {
    red_into(
        elem,
        ScalarExpr::Pack(vec![local(0); lanes]),
        BufferRole::ReadWrite,
    )
}

/// `acc[gid] += value` on every device, with `acc` taking the role `acc_role`.
fn red_into(elem: ElementKind, value: ScalarExpr, acc_role: BufferRole) -> KernelFn {
    let body = vec![load(0, at(0, gid())), mc::red(AtomicOp::Add, value)];
    let params = [
        ("inp", BufferRole::Read),
        ("acc", acc_role),
        ("res", BufferRole::ReadWrite),
    ]
    .into_iter()
    .map(|(n, role)| Param::buffer(n, elem, role, Some(1)))
    .collect();
    let compute = if matches!(elem, F16 | Bf16) {
        F32
    } else {
        elem
    };
    KernelFn::new(
        "red_of_pack",
        compute,
        params,
        vec![LocalDecl::scalar(elem)],
        Block(body),
    )
    .with_launch(fixture::gather_launch())
}

#[test]
fn a_pair_of_half_lanes_is_admitted_as_the_operand_of_a_red() {
    for elem in [F16, Bf16] {
        check_kernel(&red_of_pack(elem, 2)).unwrap_or_else(|e| panic!("{elem:?}: {e:?}"));
    }
}

#[test]
fn any_other_packed_operand_of_a_red_is_a_type_mismatch() {
    for (elem, lanes) in [(F32, 2), (F16, 3), (F16, 4), (Bf16, 4)] {
        match check_kernel(&red_of_pack(elem, lanes)) {
            Err(KernelError::TypeMismatch { what }) => assert_eq!(what, "AtomicRmw"),
            other => panic!("{elem:?} x{lanes}: expected a type mismatch, got {other:?}"),
        }
    }
}

#[test]
fn a_red_into_a_buffer_that_is_not_read_write_is_refused() {
    for role in [BufferRole::Read, BufferRole::Write] {
        match check_kernel(&red_into(F32, local(0), role)) {
            Err(KernelError::AtomicUnsupported { what }) => assert!(what.contains("not ReadWrite")),
            other => panic!("{role:?}: expected an atomic refusal, got {other:?}"),
        }
    }
    check_kernel(&red_into(F32, local(0), BufferRole::ReadWrite)).expect("the control is admitted");
}
