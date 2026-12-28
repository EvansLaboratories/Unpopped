// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The resumable evaluator** (`docs/u3-row4-scopes-and-memory-spaces.md` section 5, step 2):
//! one thread's program as an explicit frame stack instead of Rust recursion, because a `Barrier`
//! can sit inside a loop and the thread must stop there and later continue.
//!
//! It is used by [`super::kernel_launch::run_launch`] only. `run_kernel` and the lifting
//! differential keep the recursive evaluator; `tests/kernel_launch.rs` runs the same programs
//! through both (`the_two_evaluators_agree`) so a drift in loop semantics shows.

use super::int_val;
use super::kernel_collective::{Contribution, TupleContribution};
use super::kernel_eval::{KernelTrap, Machine, nvidia_only_refusal};
use super::kernel_eval::{MASKED_COLLECTIVE_REFUSAL, MASKED_SYNC_REFUSAL};
use super::kernel_matrix::{MatrixContribution, StoreContribution};
use super::kernel_mma::MmaContribution;
use super::kernel_wgmma::WgmmaContribution;
use crate::exec::Scope;
use crate::ir::ScalarExpr;
use crate::kernel::{BarrierKind, Block, CallArg, KernelFn, LaneRelation, Module, Stmt};
use crate::types::{self, Ty};

/// One lane's share of a `Stmt::LaneFact`: its value, and what the statement says about aligned runs of lanes.
#[derive(Clone, Copy, Debug)]
pub(super) struct LaneFactContribution {
    pub(super) value: i128,
    pub(super) group: u32,
    pub(super) relation: LaneRelation,
}

/// The reference kernel of the extern declaration `decl` and the call arguments that pass `args` to it (the reference
/// is a plain function with the declared scalar parameters, so an `ExternCall` is a `Call` of it). Traps when the
/// call is outside a module or the declaration has no reference.
pub(super) fn extern_reference(
    module: Option<&Module>,
    decl: u32,
    args: &[ScalarExpr],
) -> Result<(u32, Vec<CallArg>), KernelTrap> {
    let Some(m) = module else {
        return Err(KernelTrap::Unsupported(
            "an ExternCall outside a module run (check_kernel refuses it)",
        ));
    };
    let Some(reference) = m.externs.get(decl as usize).and_then(|d| d.reference) else {
        return Err(KernelTrap::Unsupported(
            "an Extern with no reference body (the oracle cannot run asm)",
        ));
    };
    Ok((
        reference,
        args.iter().cloned().map(CallArg::Scalar).collect(),
    ))
}

/// One level of the control stack.
pub(super) enum Frame<'a> {
    /// The statements of a block, `pc` of them done.
    Seq { stmts: &'a [Stmt], pc: usize },
    /// A counted loop between passes. `started` is false before the first pass.
    For {
        local: u32,
        ty: unpopped_vocab::ElementKind,
        range: (i128, i128),
        i: i128,
        end: i128,
        step: i128,
        started: bool,
        body: &'a Block,
    },
    /// A `while` loop between passes.
    While {
        cond: &'a ScalarExpr,
        body: &'a Block,
    },
    /// A call in progress: the caller's frame, put back when the callee's body ends (or it `Return`s).
    Call {
        caller: u32,
        locals: Vec<Option<super::Val>>,
        ptr_arrays: super::kernel_ptr::PtrArrays,
        bufmap: Vec<usize>,
        results: Vec<u32>,
    },
}

impl<'a> Frame<'a> {
    /// The frame that runs `block` from its first statement.
    fn seq(block: &'a Block) -> Self {
        Frame::Seq {
            stmts: &block.0,
            pc: 0,
        }
    }
}

/// Why a thread stopped running.
pub(super) enum Stop {
    /// The program finished (fell off the end, or `Return`).
    Done,
    /// Just past an atomic or a fence, under a seeded launch scheduler.
    Yield,
    /// At a barrier statement (`at` identifies it) waiting for the rest of `scope`.
    Barrier { scope: Scope, at: usize },
    /// Arrived at the named barrier `id` in its phase `phase`, waiting for it to open.
    NamedWait { id: u32, phase: u32 },
    /// At a collective statement, having contributed `c`, waiting for the rest of `scope`.
    Collective {
        scope: Scope,
        at: usize,
        c: Contribution,
    },
    /// At a `Stmt::LaneFact`, having contributed its lane's value, waiting for the rest of the subgroup.
    Fact { at: usize, c: LaneFactContribution },
    /// At a tuple collective, having contributed its components, waiting for the rest of `scope`.
    Tuple {
        scope: Scope,
        at: usize,
        c: Box<TupleContribution>,
    },
    /// At an MMA statement, having handed over its fragments, waiting for the rest of the subgroup.
    Mma { at: usize, c: Box<MmaContribution> },
    /// At a `Stmt::Wgmma`, having handed over its tile rows, waiting for the rest of the warpgroup.
    Wgmma {
        at: usize,
        c: Box<WgmmaContribution>,
    },
    /// At a `Stmt::WgmmaCommit`: close this thread's open wgmma operations into a group.
    WgmmaCommit,
    /// At a `Stmt::WgmmaWait`: land this thread's wgmma groups older than the newest `pending`.
    WgmmaWait {
        /// How many of the newest groups may stay in flight.
        pending: u32,
    },
    /// At a `Stmt::MbarWait` whose phase has not completed.
    MbarWait {
        alloc: u32,
        index: usize,
        parity: u32,
    },
    /// At a `Stmt::MatrixStore`, holding the lane's fragment and row address.
    MatrixStore {
        at: usize,
        c: Box<StoreContribution>,
    },
    /// At a `Stmt::MatrixLoad`, holding the lane's row.
    Matrix {
        at: usize,
        c: Box<MatrixContribution>,
    },
}

/// The frame stack of a thread that has not started.
pub(super) fn initial_stack(k: &KernelFn) -> Vec<Frame<'_>> {
    vec![Frame::Seq {
        stmts: &k.body.0,
        pc: 0,
    }]
}

/// The frames borrow only the kernel (`'k`), not the machine, so a stack outlives one phase.
impl<'a> Machine<'a> {
    /// Run until the thread finishes or reaches a barrier. On a barrier the stack is positioned
    /// just past it, so the next call continues there. `module` resolves a `Call` (a launched module).
    pub(super) fn resume<'k: 'a>(
        &mut self,
        stack: &mut Vec<Frame<'k>>,
        module: Option<&'k Module>,
    ) -> Result<Stop, KernelTrap> {
        while let Some(top) = stack.last_mut() {
            match top {
                Frame::Seq { stmts, pc } => {
                    let stmts: &'k [Stmt] = stmts;
                    let Some(st) = stmts.get(*pc) else {
                        stack.pop();
                        continue;
                    };
                    *pc += 1;
                    self.tick()?;
                    if let Some(stop) = self.step(st, stack, module)? {
                        return Ok(stop);
                    }
                }
                Frame::Call { .. } => self.leave_call(stack, module)?,
                Frame::For { .. } => self.advance_for(stack)?,
                Frame::While { cond, body } => {
                    let (cond, body) = (*cond, *body);
                    if self.truthy(cond)? {
                        self.tick()?;
                        stack.push(Frame::Seq {
                            stmts: &body.0,
                            pc: 0,
                        });
                    } else {
                        stack.pop();
                    }
                }
            }
        }
        Ok(Stop::Done)
    }

    /// Execute one statement against the stack. `Some` when the thread must stop.
    fn step<'k: 'a>(
        &mut self,
        st: &'k Stmt,
        stack: &mut Vec<Frame<'k>>,
        module: Option<&'k Module>,
    ) -> Result<Option<Stop>, KernelTrap> {
        match st {
            Stmt::Let { .. }
            | Stmt::Load { .. }
            | Stmt::MaskedLoad { .. }
            | Stmt::Sample { .. }
            | Stmt::ImageQuery { .. }
            | Stmt::BindlessLoad { .. }
            | Stmt::BindlessStore { .. }
            | Stmt::LaneShuffle { .. }
            | Stmt::Assign { .. }
            | Stmt::Store { .. }
            | Stmt::MaskedStore { .. }
            | Stmt::SetPtr { .. }
            | Stmt::StorePtr { .. }
            | Stmt::PtrToInt { .. }
            | Stmt::PtrCompare { .. }
            | Stmt::MulticastLoadReduce { .. }
            | Stmt::CopyAsync { .. }
            | Stmt::CopyBulk { .. }
            | Stmt::CopyBulkMulticast { .. }
            | Stmt::MbarCluster { .. }
            | Stmt::CopyUnpack { .. }
            | Stmt::CopyTensor { .. }
            | Stmt::CopyTensorMulticast { .. }
            | Stmt::PrefetchTensor { .. }
            | Stmt::CopyTensorStore { .. }
            | Stmt::GatherTensor { .. }
            | Stmt::ScatterTensor { .. }
            | Stmt::TensorMapReplace { .. }
            | Stmt::TensorMapFence { .. }
            | Stmt::ClusterProxyFence { .. }
            | Stmt::TensorMapCopyFence { .. }
            | Stmt::Tcgen05Mma { .. }
            | Stmt::Tcgen05MmaPair { .. }
            | Stmt::Tcgen05Cp { .. }
            | Stmt::Tcgen05Shift { .. }
            | Stmt::MmaRawDescriptor { .. }
            | Stmt::WgmmaSparse { .. }
            | Stmt::Tcgen05CommitMulticast { .. }
            | Stmt::Tcgen05Ld { .. }
            | Stmt::Tcgen05St { .. }
            | Stmt::Tcgen05Alloc { .. }
            | Stmt::Tcgen05Dealloc { .. }
            | Stmt::Tcgen05RelinquishPermit
            | Stmt::Tcgen05WaitLd
            | Stmt::Tcgen05WaitSt
            | Stmt::Tcgen05Fence { .. }
            | Stmt::AsyncCommit
            | Stmt::AsyncWait { .. }
            | Stmt::CopyBulkStore { .. }
            | Stmt::CopyBulkReduce { .. }
            | Stmt::CopyBulkCluster { .. }
            | Stmt::StoreAsyncCluster { .. }
            | Stmt::AsyncCopyArrive { .. }
            | Stmt::BulkCommit
            | Stmt::BulkWait { .. }
            | Stmt::GridDepWait
            | Stmt::GridDepLaunchDependents
            | Stmt::ProxyFence { .. }
            | Stmt::Assume { .. }
            | Stmt::Trap
            | Stmt::Sleep { .. }
            | Stmt::ReadCounter { .. }
            | Stmt::ActiveMask { .. }
            | Stmt::StreamKShare { .. }
            | Stmt::WorkRequest { .. }
            | Stmt::GridRegisters { .. }
            | Stmt::Print { .. }
            | Stmt::MatVec { .. }
            | Stmt::OuterAccumulate { .. }
            | Stmt::ScheduleHint { .. }
            | Stmt::PrefetchBulk { .. }
            | Stmt::Prefetch { .. }
            | Stmt::RegisterBudget { .. } => {
                self.exec_simple(st)?;
            }
            // the schedule points: where another block can observe this one
            Stmt::AtomicRmw { .. }
            | Stmt::AtomicCas { .. }
            | Stmt::AtomicCasWeak { .. }
            | Stmt::Fence { .. } => {
                self.exec_simple(st)?;
                return Ok(self.yields.then_some(Stop::Yield));
            }
            Stmt::TileLoad { .. }
            | Stmt::TileMma { .. }
            | Stmt::TileFill { .. }
            | Stmt::TileConvert { .. }
            | Stmt::TileAxpby { .. }
            | Stmt::TileShape { .. }
            | Stmt::TileStore { .. } => self.exec_tile(st)?,
            Stmt::MarkedLoad { .. }
            | Stmt::MarkedMaskedLoad { .. }
            | Stmt::AtomicRmwL2 { .. }
            | Stmt::SurfaceStore { .. }
            | Stmt::ReleaseAsyncGlobal { .. }
            | Stmt::MarkedStore { .. }
            | Stmt::AtomicLoad { .. }
            | Stmt::AtomicStore { .. } => return Err(nvidia_only_refusal(st)),
            Stmt::MaskedSync { .. } => {
                return Err(KernelTrap::Unsupported(MASKED_SYNC_REFUSAL));
            }
            Stmt::MaskedCollective { .. } => {
                return Err(KernelTrap::Unsupported(MASKED_COLLECTIVE_REFUSAL));
            }
            Stmt::Collective {
                scope: Scope::Cluster,
                ..
            } => {
                return Err(KernelTrap::Unsupported(
                    "a Cluster Collective is lowered only by an NVIDIA emitter",
                ));
            }
            Stmt::Collective { .. } => return self.collective_stop(st).map(Some),
            Stmt::LaneFact {
                value,
                group,
                relation,
            } => {
                let value = self.eval_expr(value)?.i128();
                return Ok(Some(Stop::Fact {
                    at: std::ptr::from_ref(st) as usize,
                    c: LaneFactContribution {
                        value,
                        group: *group,
                        relation: *relation,
                    },
                }));
            }
            Stmt::CollectiveTuple { scope, .. } => {
                return Ok(Some(Stop::Tuple {
                    scope: *scope,
                    at: std::ptr::from_ref(st) as usize,
                    c: Box::new(self.tuple_contribution(st)?),
                }));
            }
            Stmt::ExternCall {
                decl,
                args,
                results,
                places,
            } => self.extern_stmt(stack, module, (*decl, args, results), places)?,
            Stmt::Mma { .. } => {
                return Ok(Some(Stop::Mma {
                    at: std::ptr::from_ref(st) as usize,
                    c: Box::new(self.mma_contribution(st)?),
                }));
            }
            Stmt::Wgmma { .. } => {
                return Ok(Some(Stop::Wgmma {
                    at: std::ptr::from_ref(st) as usize,
                    c: Box::new(self.wgmma_contribution(st)?),
                }));
            }
            Stmt::WgmmaFence => self.wg_fence(),
            Stmt::WgmmaCommit => {
                self.wg_commit_reads();
                return Ok(Some(Stop::WgmmaCommit));
            }
            Stmt::WgmmaWait { pending } => {
                self.wg_retire_reads(*pending)?;
                return Ok(Some(Stop::WgmmaWait { pending: *pending }));
            }
            Stmt::MbarInit { .. }
            | Stmt::MbarArrive { .. }
            | Stmt::MbarArriveDrop { .. }
            | Stmt::Tcgen05Commit { .. }
            | Stmt::MbarCompleteTx { .. }
            | Stmt::MbarExpectTx { .. }
            | Stmt::MbarTestWait { .. }
            | Stmt::MbarInitFence
            | Stmt::MbarInval { .. }
            | Stmt::MbarWait { .. } => return self.mbar_stmt(st, stack),
            Stmt::MatrixStore { .. } => {
                return Ok(Some(Stop::MatrixStore {
                    at: std::ptr::from_ref(st) as usize,
                    c: Box::new(self.matrix_store_contribution(st)?),
                }));
            }
            Stmt::MatrixLoad { .. } => {
                return Ok(Some(Stop::Matrix {
                    at: std::ptr::from_ref(st) as usize,
                    c: Box::new(self.matrix_contribution(st)?),
                }));
            }
            Stmt::LaunchGrid {
                callee,
                grid,
                block,
                stream,
                args,
            } => self.launch_grid(module, (*callee, grid, *block, *stream, args))?,
            Stmt::Call {
                callee,
                args,
                result,
            } => self.call_stmt(stack, module, (*callee, args, result.as_slice()))?,
            Stmt::CallTuple {
                callee,
                args,
                results,
            } => self.call_stmt(stack, module, (*callee, args, results))?,
            Stmt::If { cond, then, els } => {
                let block = if self.truthy(cond)? { then } else { els };
                stack.push(Frame::seq(block));
            }
            Stmt::For {
                local,
                start,
                end,
                step,
                body,
                ..
            } => {
                let frame = self.enter_for(*local, [start, end, step], body)?;
                stack.push(frame);
            }
            Stmt::While { cond, body } => stack.push(Frame::While { cond, body }),
            Stmt::Break => break_loop(stack),
            Stmt::Continue => unwind_to_loop(stack),
            Stmt::Return => unwind_to_call(stack),
            Stmt::Barrier {
                kind: BarrierKind::Named { id, count },
                ..
            } => return self.named_barrier(*id, *count, true),
            Stmt::Barrier {
                kind: BarrierKind::NamedArrive { id, count },
                ..
            } => return self.named_barrier(*id, *count, false),
            Stmt::LetGroup { .. }
            | Stmt::TileBind { .. }
            | Stmt::TileMap { .. }
            | Stmt::AssignGroup { .. }
            | Stmt::StoreAggregate { .. }
            | Stmt::LoadGroup { .. }
            | Stmt::LoadLanes { .. }
            | Stmt::StoreLanes { .. } => {
                return Err(KernelTrap::Unsupported("an unresolved aggregate statement"));
            }
            Stmt::Barrier {
                kind: BarrierKind::ClusterArrive { .. } | BarrierKind::ClusterWait,
                ..
            } => {
                return Err(KernelTrap::Unsupported(
                    "a split cluster barrier (ClusterArrive, ClusterWait) is lowered only by an NVIDIA emitter",
                ));
            }
            Stmt::Barrier {
                scope: Scope::Warpgroup,
                ..
            } => {
                return Err(KernelTrap::Unsupported(
                    "a Warpgroup Barrier is lowered only by an NVIDIA emitter",
                ));
            }
            Stmt::Barrier { scope, .. } => {
                return Ok(Some(Stop::Barrier {
                    scope: *scope,
                    at: std::ptr::from_ref(st) as usize,
                }));
            }
        }
        Ok(None)
    }

    /// The thread reached a collective: evaluate its contribution and stop to wait for the rest of the scope.
    fn collective_stop(&mut self, st: &Stmt) -> Result<Stop, KernelTrap> {
        let Stmt::Collective {
            kind,
            value,
            result,
            scope,
        } = st
        else {
            unreachable!("collective_stop is called for a Collective");
        };
        Ok(Stop::Collective {
            scope: *scope,
            at: std::ptr::from_ref(st) as usize,
            c: self.contribution(kind, value, *result)?,
        })
    }

    /// A `Call` against the module: push the callee's frame.
    fn call_stmt<'k: 'a>(
        &mut self,
        stack: &mut Vec<Frame<'k>>,
        module: Option<&'k Module>,
        (callee, args, results): (u32, &[CallArg], &[u32]),
    ) -> Result<(), KernelTrap> {
        let Some(m) = module else {
            return Err(KernelTrap::Unsupported(
                "a Call outside run_launch_module (check_kernel refuses it)",
            ));
        };
        self.enter_call(stack, (callee, &m.fns[callee as usize]), (args, results))
    }

    /// An `ExternCall` against the module: push the declaration's reference as a call frame.
    fn extern_stmt<'k: 'a>(
        &mut self,
        stack: &mut Vec<Frame<'k>>,
        module: Option<&'k Module>,
        (decl, args, results): (u32, &[ScalarExpr], &[u32]),
        places: &[crate::kernel::Place],
    ) -> Result<(), KernelTrap> {
        if !places.is_empty() {
            return Err(KernelTrap::Unsupported(
                "an ExternCall with memory operands (only a target body runs it)",
            ));
        }
        let (reference, call_args) = extern_reference(module, decl, args)?;
        let Some(m) = module else {
            return Err(KernelTrap::Unsupported(
                "an ExternCall outside a module run",
            ));
        };
        self.enter_call(
            stack,
            (reference, &m.fns[reference as usize]),
            (&call_args, results),
        )
    }

    /// Evaluate a `For`'s bounds once; the counter has not taken its first value yet.
    fn enter_for<'k>(
        &mut self,
        local: u32,
        bounds: [&ScalarExpr; 3],
        body: &'k Block,
    ) -> Result<Frame<'k>, KernelTrap> {
        let Ty::Scalar(ty) = self.local_tys[local as usize] else {
            return Err(KernelTrap::Unsupported("packed loop counter"));
        };
        let range = types::int_range(ty).ok_or(KernelTrap::Unsupported("float loop counter"))?;
        let start = self.eval_int(bounds[0], ty)?;
        let end = self.eval_int(bounds[1], ty)?;
        let step = self.eval_int(bounds[2], ty)?;
        if step == 0 {
            return Err(KernelTrap::ZeroStep);
        }
        Ok(Frame::For {
            local,
            ty,
            range,
            i: start,
            end,
            step,
            started: false,
            body,
        })
    }

    /// The `For` on top of the stack takes its next pass, or ends. A counter that would leave its
    /// type's range ends the loop.
    fn advance_for<'k>(&mut self, stack: &mut Vec<Frame<'k>>) -> Result<(), KernelTrap> {
        let Some(Frame::For {
            local,
            ty,
            range: (lo, hi),
            i,
            end,
            step,
            started,
            body,
        }) = stack.last_mut()
        else {
            unreachable!("advance_for is called with a For on top");
        };
        if *started {
            *i += *step;
            if *i < *lo || *i > *hi {
                stack.pop();
                return Ok(());
            }
        }
        *started = true;
        if !(if *step > 0 { *i < *end } else { *i > *end }) {
            stack.pop();
            return Ok(());
        }
        let (local, value, ty, body) = (*local, *i, *ty, *body);
        self.tick()?;
        self.locals[local as usize] = Some(int_val(value, ty));
        stack.push(Frame::Seq {
            stmts: &body.0,
            pc: 0,
        });
        Ok(())
    }
}

/// `Break`: leave the innermost loop.
fn break_loop(stack: &mut Vec<Frame<'_>>) {
    unwind_to_loop(stack);
    stack.pop();
}

/// A `Return` ends the running function: pop down to its call frame, or empty the stack (the thread ends).
fn unwind_to_call(stack: &mut Vec<Frame<'_>>) {
    while !matches!(stack.last(), Some(Frame::Call { .. }) | None) {
        stack.pop();
    }
}

/// Pop frames until a loop frame is on top (the checker guarantees there is one).
fn unwind_to_loop(stack: &mut Vec<Frame<'_>>) {
    while !matches!(
        stack.last(),
        Some(Frame::For { .. } | Frame::While { .. }) | None
    ) {
        stack.pop();
    }
}
