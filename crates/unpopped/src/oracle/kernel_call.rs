// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Running a call** (`docs/options-u3-calls.md`, Q3 and Q4, slice M3): [`run_module`] and the recursive
//! evaluator's `Stmt::Call`. A call is a frame swap on the one machine: the callee's function, locals and
//! buffer map replace the caller's for the length of its body and are put back after, so every access in
//! the callee goes through the same argument storage as the caller's (a buffer passed by alias *is* the
//! caller's buffer). Unlaunched entries only; a launched module is the resumable evaluator's (slice M4).

use super::kernel_eval::{ALLOC_BIND, KernelArg, KernelTrap, Machine, check_restrict_bindings};
use super::kernel_resume::{Frame, extern_reference};
use crate::ir::ScalarExpr;
use crate::kernel::{CallArg, KernelFn, Module, ParamKind, PtrBase, check_module};
use crate::types::Ty;

/// Run function `entry` of `m` on `args` (one per parameter, in order). Buffers are updated in place.
///
/// # Errors
///
/// A [`KernelTrap`]: `Malformed` if [`check_module`] refuses the module.
pub fn run_module(m: &Module, entry: u32, args: &mut [KernelArg]) -> Result<(), KernelTrap> {
    check_module(m, entry).map_err(KernelTrap::Malformed)?;
    refuse_unflushable_modes(m)?;
    let hoisted = crate::kernel_extern_pure::hoist_extern_pure(m).map_err(KernelTrap::Malformed)?;
    let m = hoisted.as_ref();
    let k = &m.fns[entry as usize];
    if k.launch.is_some() || !k.allocs.is_empty() {
        return Err(KernelTrap::Unsupported(
            "a launched or allocating entry is not run by run_module yet",
        ));
    }
    if args.len() != k.params.len() {
        return Err(KernelTrap::ArgMismatch("one argument per parameter"));
    }
    check_restrict_bindings(k, args)?;
    Machine::new(k, args, None).with_module(m, entry).run_body()
}

/// The interpreter flushes `f32` only: a module that asks for a flush at `f16` or `f64` is refused by name, not run
/// unflushed.
pub(super) fn refuse_unflushable_modes(m: &Module) -> Result<(), KernelTrap> {
    use crate::kernel::DenormMode::Ftz;
    if m.numerics.f16 == Ftz || m.numerics.f64 == Ftz {
        return Err(KernelTrap::Unsupported(
            "a module whose f16 or f64 denormal mode is Ftz: the interpreter flushes f32 only",
        ));
    }
    Ok(())
}

/// `f(a, b)` for the module function `callee`, on a machine of its own with no threads, memory or launch: what a
/// combining collective folds with. The function is a plain `(a: T, b: T) -> T`, so a read of an execution id
/// traps (there is no thread to ask).
pub(super) fn eval_combine(
    m: &Module,
    callee: u32,
    a: super::Val,
    b: super::Val,
) -> Result<super::Val, KernelTrap> {
    let f = m.fns.get(callee as usize).ok_or(KernelTrap::Unsupported(
        "a combine function outside the module",
    ))?;
    let mut no_args: [KernelArg; 0] = [];
    let mut mc = Machine::new(f, &mut no_args, None).with_module(m, callee);
    for (p, v) in f.params.iter().zip([a, b]) {
        let ParamKind::Scalar { local, ty } = &p.kind else {
            return Err(KernelTrap::ArgMismatch(
                "a combine function takes two scalars",
            ));
        };
        // a float argument is held in the parameter's own type, as a C call converts it
        let v = match v {
            super::Val::Float(x) => super::Val::Float(crate::oracle::round_to_compute(x, *ty)),
            other => other,
        };
        mc.locals[*local as usize] = Some(v);
    }
    mc.exec_block(&f.body)?;
    f.result
        .and_then(|l| mc.locals[l as usize])
        .ok_or(KernelTrap::Unsupported(
            "a combine function returned without setting its result local",
        ))
}

/// `f(a, b)` for a function of `2k` scalar parameters that returns `k` values: what a tuple collective folds with.
/// Like [`eval_combine`], on a machine of its own.
pub(super) fn eval_combine_tuple(
    m: &Module,
    callee: u32,
    a: &[super::Val],
    b: &[super::Val],
) -> Result<Vec<super::Val>, KernelTrap> {
    let f = m.fns.get(callee as usize).ok_or(KernelTrap::Unsupported(
        "a combine function outside the module",
    ))?;
    let mut no_args: [KernelArg; 0] = [];
    let mut mc = Machine::new(f, &mut no_args, None).with_module(m, callee);
    if f.params.len() != a.len() + b.len() {
        return Err(KernelTrap::ArgMismatch(
            "a tuple combine takes twice as many scalars as the state has components",
        ));
    }
    for (p, v) in f.params.iter().zip(a.iter().chain(b)) {
        let ParamKind::Scalar { local, ty } = &p.kind else {
            return Err(KernelTrap::ArgMismatch(
                "a tuple combine function takes scalars",
            ));
        };
        let v = match *v {
            super::Val::Float(x) => super::Val::Float(crate::oracle::round_to_compute(x, *ty)),
            other => other,
        };
        mc.locals[*local as usize] = Some(v);
    }
    mc.exec_block(&f.body)?;
    f.all_results()
        .map(|l| mc.locals[l as usize])
        .collect::<Option<Vec<_>>>()
        .ok_or(KernelTrap::Unsupported(
            "a tuple combine function returned without setting a result local",
        ))
}

/// The caller's frame while a callee runs.
struct Saved<'a> {
    k: &'a KernelFn,
    local_tys: Vec<Ty>,
    locals: Vec<Option<super::Val>>,
    ptr_arrays: super::kernel_ptr::PtrArrays,
    bufmap: Vec<usize>,
    fn_idx: u32,
}

/// The caller's side of a call, evaluated before the frame swap: the scalar values by callee local, and
/// the root buffer each callee parameter names.
pub(super) struct Bound {
    pub(super) scalars: Vec<(u32, super::Val)>,
    pub(super) bufmap: Vec<usize>,
}

/// Trap if one more activation of `callee` would pass its `max_depth`.
fn check_depth(
    callee: u32,
    f: &KernelFn,
    running: impl Iterator<Item = u32>,
) -> Result<(), KernelTrap> {
    let Some(limit) = f.max_depth else {
        return Ok(());
    };
    if running.filter(|r| *r == callee).count() >= limit as usize {
        return Err(KernelTrap::DepthExceeded {
            function: callee,
            limit,
        });
    }
    Ok(())
}

impl<'a> Machine<'a> {
    /// `results = callee(args...)` on the calling thread: the callee's values, in order, into `results`.
    pub(super) fn exec_call(
        &mut self,
        callee: u32,
        args: &[CallArg],
        results: &[u32],
    ) -> Result<(), KernelTrap> {
        let Some(m) = self.module else {
            return Err(KernelTrap::Unsupported(
                "a Call outside run_module (check_kernel refuses it)",
            ));
        };
        let f: &'a KernelFn = &m.fns[callee as usize];
        if !f.allocs.is_empty() {
            return Err(KernelTrap::Unsupported("a callee with allocations"));
        }
        let running = self
            .callers
            .iter()
            .copied()
            .chain(std::iter::once(self.fn_idx));
        check_depth(callee, f, running)?;
        let bound = self.bind_call(f, args)?;
        self.callers.push(self.fn_idx);
        let values = self.run_frame((callee, f), bound);
        self.callers.pop();
        let values = values?;
        for (dst, v) in results.iter().zip(values) {
            self.locals[*dst as usize] = Some(v);
        }
        Ok(())
    }

    /// `results = decl(args...)`: run the declaration's reference kernel as a call on the calling thread.
    pub(super) fn exec_extern(
        &mut self,
        decl: u32,
        (args, places): (&[ScalarExpr], &[crate::kernel::Place]),
        results: &[u32],
    ) -> Result<(), KernelTrap> {
        if !places.is_empty() {
            return Err(KernelTrap::Unsupported(
                "an ExternCall with memory operands (only a target body runs it)",
            ));
        }
        let (reference, call_args) = extern_reference(self.module, decl, args)?;
        self.exec_call(reference, &call_args, results)
    }

    /// A float argument is held in the parameter's own type `ty`, as a C call converts it.
    fn eval_rounded(
        &mut self,
        e: &ScalarExpr,
        ty: unpopped_vocab::ElementKind,
    ) -> Result<super::Val, KernelTrap> {
        Ok(match self.eval_expr(e)? {
            super::Val::Float(x) => super::Val::Float(crate::oracle::round_to_compute(x, ty)),
            other => other,
        })
    }

    /// A group argument: its member locals become the callee's fields in order; a pointer field takes the next slot past the
    /// `n_params` parameters (`extra` collects what those slots map to).
    fn bind_group(
        &mut self,
        g: u32,
        fields: &[crate::kernel::StructField],
        n_params: usize,
        (bound, extra): (&mut Bound, &mut Vec<usize>),
    ) -> Result<(), KernelTrap> {
        // the group's member locals, read in the caller's frame, become the callee's fields in order
        let members = self.k.groups.get(g as usize).map(|grp| &grp.locals);
        let Some(members) = members.filter(|m| m.len() == fields.len()) else {
            return Err(KernelTrap::ArgMismatch(
                "a group argument and its parameter",
            ));
        };
        for (&l, fld) in members.iter().zip(fields) {
            if fld.pointer.is_some() {
                // a pointer field names the next slot past the parameters, which maps to the caller's memory
                let slot = (n_params + extra.len()) as u32;
                let (v, root) = self.bind_pointer(l, slot)?;
                bound.scalars.push((fld.local, v));
                extra.push(root);
                continue;
            }
            let v = self.eval_expr(&ScalarExpr::Local(l))?;
            bound.scalars.push((fld.local, v));
        }
        Ok(())
    }

    /// Evaluate the arguments in the caller's frame.
    pub(super) fn bind_call(
        &mut self,
        f: &KernelFn,
        args: &[CallArg],
    ) -> Result<Bound, KernelTrap> {
        let mut bound = Bound {
            scalars: Vec::new(),
            bufmap: Vec::with_capacity(f.params.len()),
        };
        // the memory each pointer field of a struct argument names, in slot order after the parameters
        let mut extra: Vec<usize> = Vec::new();
        for (a, p) in args.iter().zip(&f.params) {
            match (a, &p.kind) {
                (CallArg::Scalar(e), ParamKind::Scalar { local, ty }) => {
                    // a float argument is held in the parameter's own type, as a C call converts it
                    let v = self.eval_rounded(e, *ty)?;
                    bound.scalars.push((*local, v));
                    bound.bufmap.push(usize::MAX);
                }
                (CallArg::Struct(vals), ParamKind::Struct { fields })
                    if vals.len() == fields.len() =>
                {
                    for (e, f) in vals.iter().zip(fields) {
                        let v = self.eval_rounded(e, f.ty)?;
                        bound.scalars.push((f.local, v));
                    }
                    bound.bufmap.push(usize::MAX);
                }
                (CallArg::Group(g), ParamKind::Struct { fields }) => {
                    self.bind_group(*g, fields, f.params.len(), (&mut bound, &mut extra))?;
                    bound.bufmap.push(usize::MAX);
                }
                (CallArg::Buffer(b), ParamKind::Buffer { .. }) => {
                    bound.bufmap.push(self.root(*b));
                }
                (CallArg::Alloc(a), ParamKind::Buffer { .. }) => {
                    bound.bufmap.push(ALLOC_BIND + *a as usize);
                }
                (CallArg::Ptr(l), ParamKind::Pointer { local, .. }) => {
                    // the callee's pointer names this parameter's slot, which maps to the memory the caller's names (an
                    // allocation is the entry function's, so its base passes unchanged)
                    let (v, root) = self.bind_pointer(*l, bound.bufmap.len() as u32)?;
                    bound.scalars.push((*local, v));
                    bound.bufmap.push(root);
                }
                _ => return Err(KernelTrap::ArgMismatch("a call argument and its parameter")),
            }
        }
        bound.bufmap.extend(extra);
        Ok(bound)
    }

    /// The callee's pointer for the caller's pointer local `l`: it names `slot`, which maps to the memory the caller's names (an
    /// allocation is the entry function's, so its base passes unchanged). Returns the value and what the slot maps to.
    fn bind_pointer(&self, l: u32, slot: u32) -> Result<(super::Val, usize), KernelTrap> {
        let (base, at) = self.pointer(l)?;
        let (base, root) = match base {
            PtrBase::Buffer(b) => (PtrBase::Buffer(slot), self.root(b)),
            PtrBase::Alloc(_) | PtrBase::Peer { .. } => (base, usize::MAX),
        };
        Ok((super::Val::Ptr(base, at), root))
    }

    /// The resumable evaluator's call: push the caller's frame and the callee's body, so a thread can stop
    /// inside the callee (at a barrier) and be resumed there.
    pub(super) fn enter_call<'k: 'a>(
        &mut self,
        stack: &mut Vec<Frame<'k>>,
        (callee, f): (u32, &'k KernelFn),
        (args, results): (&[CallArg], &[u32]),
    ) -> Result<(), KernelTrap> {
        if !f.allocs.is_empty() {
            return Err(KernelTrap::Unsupported("a callee with allocations"));
        }
        // the running activations are the current function and the callers on the stack
        let running = std::iter::once(self.fn_idx).chain(stack.iter().filter_map(|fr| match fr {
            Frame::Call { caller, .. } => Some(*caller),
            _ => None,
        }));
        check_depth(callee, f, running)?;
        let bound = self.bind_call(f, args)?;
        let locals = std::mem::replace(&mut self.locals, vec![None; f.locals.len()]);
        let ptr_arrays =
            std::mem::replace(&mut self.ptr_arrays, super::kernel_ptr::frame_arrays(f));
        stack.push(Frame::Call {
            caller: self.fn_idx,
            locals,
            ptr_arrays,
            bufmap: std::mem::replace(&mut self.bufmap, bound.bufmap),
            results: results.to_vec(),
        });
        self.k = f;
        self.fn_idx = callee;
        self.local_tys = f.locals.iter().map(|d| d.ty()).collect();
        for (local, v) in bound.scalars {
            self.locals[local as usize] = Some(v);
        }
        stack.push(Frame::Seq {
            stmts: &f.body.0,
            pc: 0,
        });
        Ok(())
    }

    /// The callee's body has ended: put the caller's frame back and hand over the result.
    pub(super) fn leave_call<'k: 'a>(
        &mut self,
        stack: &mut Vec<Frame<'k>>,
        module: Option<&'k Module>,
    ) -> Result<(), KernelTrap> {
        let (
            Some(Frame::Call {
                caller,
                locals,
                ptr_arrays,
                bufmap,
                results,
            }),
            Some(module),
        ) = (stack.pop(), module)
        else {
            unreachable!("leave_call is called with a Call frame on top and a module");
        };
        let values: Vec<Option<super::Val>> = self
            .k
            .all_results()
            .map(|l| self.locals[l as usize])
            .collect();
        let k = &module.fns[caller as usize];
        self.k = k;
        self.local_tys = k.locals.iter().map(|d| d.ty()).collect();
        self.locals = locals;
        self.ptr_arrays = ptr_arrays;
        self.bufmap = bufmap;
        self.fn_idx = caller;
        if values.iter().any(Option::is_none) {
            return Err(KernelTrap::Unsupported(
                "a callee returned without setting its result local",
            ));
        }
        for (dst, v) in results.iter().zip(values) {
            self.locals[*dst as usize] = v;
        }
        Ok(())
    }

    /// Install `f`'s frame (fresh locals, `bufmap` for its buffer parameters); return the caller's.
    fn swap_frame(&mut self, (callee, f): (u32, &'a KernelFn), bufmap: Vec<usize>) -> Saved<'a> {
        Saved {
            k: std::mem::replace(&mut self.k, f),
            local_tys: std::mem::replace(
                &mut self.local_tys,
                f.locals.iter().map(|d| d.ty()).collect(),
            ),
            locals: std::mem::replace(&mut self.locals, vec![None; f.locals.len()]),
            ptr_arrays: std::mem::replace(&mut self.ptr_arrays, super::kernel_ptr::frame_arrays(f)),
            bufmap: std::mem::replace(&mut self.bufmap, bufmap),
            fn_idx: std::mem::replace(&mut self.fn_idx, callee),
        }
    }

    fn restore_frame(&mut self, s: Saved<'a>) {
        self.k = s.k;
        self.local_tys = s.local_tys;
        self.locals = s.locals;
        self.ptr_arrays = s.ptr_arrays;
        self.bufmap = s.bufmap;
        self.fn_idx = s.fn_idx;
    }

    /// Run `f`'s body in a fresh frame and return the values of its result locals, in order. The caller's
    /// frame is restored whatever happens.
    fn run_frame(
        &mut self,
        (callee, f): (u32, &'a KernelFn),
        bound: Bound,
    ) -> Result<Vec<super::Val>, KernelTrap> {
        let saved = self.swap_frame((callee, f), bound.bufmap);
        for (local, v) in bound.scalars {
            self.locals[local as usize] = Some(v);
        }
        let ran = self.exec_block(&f.body);
        let values: Vec<Option<super::Val>> =
            f.all_results().map(|l| self.locals[l as usize]).collect();
        self.restore_frame(saved);
        ran?;
        values
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or(KernelTrap::Unsupported(
                "a callee returned without setting its result local",
            ))
    }
}
