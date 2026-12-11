// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`invoke_one` for a front end** (CUDA Cooperative Groups `void invoke_one(const Group& group, Fn&& fn, Args&&...)`,
//! "one thread of the group runs `fn`"), with the group a whole subgroup.
//!
//! There is no statement of its own: [`invoke_one`] writes `if (LaneId == 0) { body }`. That names the same single thread
//! only where **every lane of the subgroup reaches the call**; under lane-dependent control lane 0 may be absent while other
//! lanes are present, and the body would not run at all. So the front end calls [`check_invoke_one`] on the finished kernel
//! and declines the source when it refuses. Choosing among whichever lanes are active is not offered, and the body is never
//! run by the lanes one at a time.

use crate::exec::ExecId;
use crate::ir::{BinaryOp, ScalarExpr};
use crate::kernel::{Block, KernelError, KernelFn, Stmt, check_kernel};
use unpopped_vocab::ElementKind;

/// Why a kernel's `invoke_one` call was refused.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum InvokeOneDecline {
    /// The kernel is not well formed, or the call is not reached by every lane of its subgroup
    /// ([`KernelError::BarrierDivergent`], or [`KernelError::CollectiveAfterReturn`] after a lane-dependent `Return`).
    Kernel(KernelError),
    /// The kernel's body holds no statement equal to the call.
    NotInKernel,
}

/// `body` run by lane 0 of the subgroup: the lowering of a source `invoke_one` on a subgroup group. Only meaningful in
/// code every lane of the subgroup reaches, which [`check_invoke_one`] decides.
#[must_use]
pub fn invoke_one(body: Block) -> Stmt {
    let zero = ScalarExpr::ConstInt(0, ElementKind::U32);
    Stmt::If {
        cond: ScalarExpr::Binary(
            BinaryOp::CmpEq,
            Box::new(ScalarExpr::Exec(ExecId::LaneId)),
            Box::new(zero),
        ),
        then: body,
        els: Block(Vec::new()),
    }
}

/// Check `k`, and that every statement of it equal to `call` (an [`invoke_one`]) is reached by every lane of its subgroup:
/// the rule a `Subgroup` collective is held to. A statement the source wrote that happens to equal `call` is held to it too.
///
/// `k` is one self-contained entry function: it is checked with [`check_kernel`], so one that calls into a module is refused,
/// and a call written inside a module function is not covered.
///
/// # Errors
///
/// An [`InvokeOneDecline`].
pub fn check_invoke_one(k: &KernelFn, call: &Stmt) -> Result<(), InvokeOneDecline> {
    check_kernel(k).map_err(InvokeOneDecline::Kernel)?;
    let resolved = k.resolve_aggregates();
    match crate::kernel_uniform::check_subgroup_site(&resolved, call) {
        Ok(true) => Ok(()),
        Ok(false) => Err(InvokeOneDecline::NotInKernel),
        Err(e) => Err(InvokeOneDecline::Kernel(e)),
    }
}
