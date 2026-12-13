// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`AtomicOp::AddFtz`**: an `F32` atomic add that flushes subnormal inputs and results to a same-signed zero, beside the
//! plain `Add`, and the places and types it is refused on.

use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    AtomicOp, Block, BufferRole, KernelError, KernelFn, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, F32, F64, U32};

fn kernel(op: AtomicOp, elem: ElementKind, value: ScalarExpr) -> KernelFn {
    let place = Place::Logical {
        buffer: 0,
        coords: vec![ScalarExpr::ConstInt(0, U32)],
    };
    KernelFn::new(
        "add_ftz",
        elem,
        vec![Param::buffer("cell", elem, BufferRole::ReadWrite, Some(1))],
        vec![],
        Block(vec![Stmt::atomic_rmw(op, place, value)]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

/// The cell after `op` adds `value` to `held`.
fn add(op: AtomicOp, held: f32, value: f32) -> u32 {
    let k = kernel(op, F32, ScalarExpr::Const(f64::from(value)));
    let mut args = [KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[held]))];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(cell) = &args[0] else {
        unreachable!("one buffer argument")
    };
    u32::from_le_bytes(cell.bytes[..4].try_into().expect("four bytes"))
}

#[test]
fn subnormal_inputs_and_results_are_zeros_of_their_sign() {
    let tiny = f32::MIN_POSITIVE;
    let half = tiny / 2.0;
    // two subnormals whose sum is normal: flushed before the add
    assert_eq!(add(AtomicOp::Add, half, half), tiny.to_bits());
    assert_eq!(add(AtomicOp::AddFtz, half, half), 0);
    // normal inputs, subnormal result
    let next = f32::from_bits(tiny.to_bits() + 1);
    assert_eq!(add(AtomicOp::Add, -next, tiny), (tiny - next).to_bits());
    assert_eq!(add(AtomicOp::AddFtz, -next, tiny), (-0.0f32).to_bits());
    assert_eq!(add(AtomicOp::AddFtz, -half, -half), (-0.0f32).to_bits());
    assert_eq!(add(AtomicOp::AddFtz, 1.5, 2.0), 3.5f32.to_bits());
}

#[test]
fn only_an_f32_buffer_element_takes_it() {
    for (elem, value) in [
        (F64, ScalarExpr::Const(1.0)),
        (U32, ScalarExpr::ConstInt(1, U32)),
    ] {
        let got = check_kernel(&kernel(AtomicOp::AddFtz, elem, value.clone()));
        assert!(
            matches!(got, Err(KernelError::AtomicUnsupported { .. })),
            "{elem:?}: {got:?}"
        );
        check_kernel(&kernel(AtomicOp::Add, elem, value)).expect("the plain add is admitted");
    }
}
