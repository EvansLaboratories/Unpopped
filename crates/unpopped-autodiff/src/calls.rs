// SPDX-License-Identifier: MIT OR Apache-2.0
//! Forward mode through a [`Module`]: each call becomes a call of the callee's derivative, which computes the values and
//! their tangents together.

use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, CallArg, CollectiveKind, KernelFn, LocalDecl, Module, Param, ParamKind, Stmt,
    check_module,
};

use crate::custom::{self, CustomDerivative, Passed};
use crate::floats::has_tangent;
use crate::{AutodiffError, Tangents, add_local, declare, variant_name};

/// One function of the produced module.
#[derive(Clone, PartialEq)]
pub(crate) enum Wanted {
    /// The derivative of a source function, with these parameters differentiated.
    Derivative(u32, Vec<usize>),
    /// A source function as it is: a custom derivative, or something one calls.
    Copy(u32),
}

/// The functions of the produced module, in the order of their indices. Index 0 is the entry.
#[derive(Default)]
pub(crate) struct Variants<'a> {
    wanted: Vec<Wanted>,
    custom: &'a [CustomDerivative],
}

impl Variants<'_> {
    /// The function a call of `f` calls instead, if `f` has a custom forward derivative.
    pub(crate) fn custom_forward(&mut self, f: u32) -> Option<u32> {
        let derivative = custom::forward_of(self.custom, f)?;
        Some(self.index(Wanted::Copy(derivative)))
    }

    /// The index of `key`, added if no call has asked for it yet.
    pub(crate) fn index(&mut self, key: Wanted) -> u32 {
        let found = self.wanted.iter().skip(1).position(|w| *w == key);
        let index = match found {
            Some(i) => i + 1,
            None => {
                self.wanted.push(key);
                self.wanted.len() - 1
            }
        };
        index as u32
    }
}

/// What differentiating one function's body reads and adds to.
pub(crate) struct Body<'a, 'c> {
    pub(crate) module: &'a Module,
    pub(crate) source: &'a KernelFn,
    /// The locals of the produced function; a call may need more.
    pub(crate) locals: Vec<LocalDecl>,
    pub(crate) variants: &'a mut Variants<'c>,
}

/// The module that computes function `entry` of `m` and its derivative along the parameters `wrt` of that function.
///
/// Function 0 of the result is the derivative of the entry, with parameters as [`crate::forward`] lays them out. The
/// other functions are derivatives of its callees: their original parameters, then one tangent for each float scalar
/// parameter and each buffer parameter that receives a differentiated buffer or a written allocation, then one for each
/// float struct field; they return the original values, then the tangent of each float one.
///
/// # Errors
///
/// An [`AutodiffError`] naming what cannot be differentiated. Recursive functions are refused.
pub fn forward_module(m: &Module, entry: u32, wrt: &[usize]) -> Result<Module, AutodiffError> {
    forward_module_with(m, entry, wrt, &[])
}

/// [`forward_module`], using the forward derivatives in `custom` for the functions they name.
///
/// # Errors
///
/// As [`forward_module`], and [`AutodiffError::CustomDerivative`] for an entry of `custom` that cannot be used.
pub fn forward_module_with(
    m: &Module,
    entry: u32,
    wrt: &[usize],
    custom: &[CustomDerivative],
) -> Result<Module, AutodiffError> {
    check_module(m, entry).map_err(AutodiffError::Invalid)?;
    custom::check(m, entry, custom)?;
    let mut variants = Variants {
        wanted: vec![Wanted::Derivative(entry, wrt.to_vec())],
        custom,
    };
    let mut fns = Vec::new();
    while let Some(wanted) = variants.wanted.get(fns.len()).cloned() {
        let index = fns.len();
        let (Wanted::Derivative(f, _) | Wanted::Copy(f)) = wanted;
        let source = m.fns[f as usize].resolve_aggregates().into_owned();
        if source.max_depth.is_some() {
            return Err(AutodiffError::Unsupported("a recursive function".into()));
        }
        let out = match wanted {
            Wanted::Derivative(_, active) => {
                let mut out = function(m, &source, &active, (index > 0, &mut variants))?;
                out.name = match index {
                    0 => format!("{}_fwd", source.name),
                    i => format!("{}_fwd{i}", source.name),
                };
                out
            }
            Wanted::Copy(_) => {
                let mut out = source;
                out.name = format!("{}_custom{index}", out.name);
                retarget(&mut out.body, &mut variants)?;
                out
            }
        };
        fns.push(out);
    }
    let out = Module::new(fns);
    check_module(&out, 0).map_err(AutodiffError::Invalid)?;
    Ok(out)
}

/// The derivative of `source` along `wrt`; a callee also gets struct-field tangents and returns tangents.
pub(crate) fn function(
    module: &Module,
    source: &KernelFn,
    wrt: &[usize],
    (is_callee, variants): (bool, &mut Variants<'_>),
) -> Result<KernelFn, AutodiffError> {
    if !matches!(
        source.compute,
        unpopped_vocab::ElementKind::F32 | unpopped_vocab::ElementKind::F64
    ) {
        return Err(AutodiffError::ComputeType(source.compute));
    }
    if !is_callee && source.all_results().next().is_some() {
        let what = "a function with a result";
        return Err(AutodiffError::Unsupported(what.into()));
    }
    let mut out = source.clone();
    let mut tangents = declare(source, wrt, &mut out)?;
    if is_callee {
        struct_tangents(source, &mut tangents, &mut out);
        let returned: Vec<u32> = source
            .all_results()
            .filter_map(|l| tangents.local(l))
            .collect();
        out.results.extend(returned);
    }
    let mut body = Body {
        module,
        source,
        locals: std::mem::take(&mut out.locals),
        variants,
    };
    out.body = tangents.block(&source.body, &mut body)?;
    out.locals = body.locals;
    Ok(out)
}

/// Point every call in a copied function at the copy of its callee.
fn retarget(block: &mut Block, variants: &mut Variants<'_>) -> Result<(), AutodiffError> {
    for s in &mut block.0 {
        match s {
            Stmt::Call { callee, .. } | Stmt::CallTuple { callee, .. } => {
                *callee = variants.index(Wanted::Copy(*callee));
            }
            Stmt::Collective {
                kind: CollectiveKind::ReduceWith { combine } | CollectiveKind::ScanWith { combine },
                ..
            }
            | Stmt::CollectiveTuple {
                kind: CollectiveKind::ReduceWith { combine } | CollectiveKind::ScanWith { combine },
                ..
            } => *combine = variants.index(Wanted::Copy(*combine)),
            Stmt::If { then, els, .. } => {
                retarget(then, variants)?;
                retarget(els, variants)?;
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => retarget(body, variants)?,
            Stmt::LaunchGrid { .. } => {
                let what = "a custom derivative that launches a grid";
                return Err(AutodiffError::Unsupported(what.into()));
            }
            _ => {}
        }
    }
    Ok(())
}

/// One scalar tangent parameter for each float field of each struct parameter.
fn struct_tangents(source: &KernelFn, t: &mut Tangents, out: &mut KernelFn) {
    for p in &source.params {
        let ParamKind::Struct { fields } = &p.kind else {
            continue;
        };
        for (j, field) in fields.iter().enumerate() {
            if !has_tangent(field.ty) || field.pointer.is_some() {
                continue;
            }
            let tangent = add_local(out, field.ty);
            t.locals[field.local as usize] = Some(tangent);
            let name = format!("d_{}_{j}", p.name);
            out.params.push(Param::scalar(name, field.ty, tangent));
        }
    }
}

impl Tangents {
    /// The derivative of a `Call` or `CallTuple`.
    pub(crate) fn call_statement(
        &self,
        s: &Stmt,
        body: &mut Body<'_, '_>,
    ) -> Result<Stmt, AutodiffError> {
        match s {
            Stmt::Call {
                callee,
                args,
                result,
            } => self.call((*callee, args, result.as_slice()), body),
            Stmt::CallTuple {
                callee,
                args,
                results,
            } => self.call((*callee, args, results), body),
            other => Err(AutodiffError::Unsupported(variant_name(other))),
        }
    }

    /// The call of the callee's derivative that replaces a call of `callee` naming the result locals `results`.
    fn call(
        &self,
        (callee, args, results): (u32, &[CallArg], &[u32]),
        body: &mut Body<'_, '_>,
    ) -> Result<Stmt, AutodiffError> {
        let f = body.module.fns[callee as usize]
            .resolve_aggregates()
            .into_owned();
        if f.compute != self.compute {
            return Err(AutodiffError::MixedFloat(format!("function {callee}")));
        }
        let (args, callee) = match body.variants.custom_forward(callee) {
            Some(derivative) => (self.custom_args(&f, args, body.source)?, derivative),
            None => {
                let (active, mut tangent_args) = self.tangent_args(&f, args)?;
                self.struct_args(&f, args, body.source, &mut tangent_args)?;
                let mut args = args.to_vec();
                args.append(&mut tangent_args);
                (
                    args,
                    body.variants.index(Wanted::Derivative(callee, active)),
                )
            }
        };
        let mut results = results.to_vec();
        if !results.is_empty() {
            self.result_locals(&f, &mut results, &mut body.locals);
        }
        Ok(match results[..] {
            [] => Stmt::Call {
                callee,
                args,
                result: None,
            },
            [one] => Stmt::Call {
                callee,
                args,
                result: Some(one),
            },
            _ => Stmt::CallTuple {
                callee,
                args,
                results,
            },
        })
    }

    /// The arguments of a custom forward derivative: each scalar, struct field and buffer passed to `f`, then the
    /// tangent of each float one.
    fn custom_args(
        &self,
        f: &KernelFn,
        args: &[CallArg],
        caller: &KernelFn,
    ) -> Result<Vec<CallArg>, AutodiffError> {
        let passed = custom::arguments(f, args, caller)?;
        let mut out: Vec<CallArg> = passed
            .iter()
            .map(|p| match p {
                Passed::Scalar(_, e) => CallArg::Scalar(e.clone()),
                Passed::Buffer(_, arg) => (*arg).clone(),
            })
            .collect();
        for p in &passed {
            match p {
                Passed::Scalar(local, e) if has_tangent(f.locals[*local as usize].elem) => {
                    out.push(CallArg::Scalar(self.or_zero(e)?));
                }
                Passed::Buffer(elem, arg) if has_tangent(*elem) => {
                    out.push(self.tangent_memory(arg).ok_or_else(|| {
                        let what = "a float buffer passed to a custom forward derivative that is not differentiated";
                        AutodiffError::Unsupported(what.into())
                    })?);
                }
                _ => {}
            }
        }
        Ok(out)
    }

    /// The tangent of the buffer or allocation `arg`, where it has one.
    fn tangent_memory(&self, arg: &CallArg) -> Option<CallArg> {
        match arg {
            CallArg::Buffer(b) => self.buffers[*b as usize].map(CallArg::Buffer),
            CallArg::Alloc(a) => self.allocs[*a as usize].1.map(CallArg::Alloc),
            _ => None,
        }
    }

    /// Which buffer and scalar parameters of `f` are differentiated by this call, and their tangent arguments.
    fn tangent_args(
        &self,
        f: &KernelFn,
        args: &[CallArg],
    ) -> Result<(Vec<usize>, Vec<CallArg>), AutodiffError> {
        let mut active = Vec::new();
        let mut out = Vec::new();
        for (p, (arg, param)) in args.iter().zip(&f.params).enumerate() {
            let tangent = match (&param.kind, arg) {
                (ParamKind::Buffer { elem, .. }, arg) if has_tangent(*elem) => {
                    self.tangent_memory(arg)
                }
                (ParamKind::Scalar { ty, .. }, CallArg::Scalar(e)) if has_tangent(*ty) => {
                    Some(CallArg::Scalar(self.or_zero(e)?))
                }
                _ => None,
            };
            if let Some(tangent) = tangent {
                active.push(p);
                out.push(tangent);
            }
        }
        Ok((active, out))
    }

    /// The tangent arguments of the float struct fields, in the order [`struct_tangents`] declares them.
    fn struct_args(
        &self,
        f: &KernelFn,
        args: &[CallArg],
        caller: &KernelFn,
        out: &mut Vec<CallArg>,
    ) -> Result<(), AutodiffError> {
        for (arg, param) in args.iter().zip(&f.params) {
            let ParamKind::Struct { fields } = &param.kind else {
                continue;
            };
            for (j, field) in fields.iter().enumerate() {
                if !has_tangent(field.ty) || field.pointer.is_some() {
                    continue;
                }
                let value = match arg {
                    CallArg::Struct(values) => values[j].clone(),
                    CallArg::Group(g) => ScalarExpr::Local(caller.groups[*g as usize].locals[j]),
                    _ => {
                        let what = "this form of struct argument";
                        return Err(AutodiffError::Unsupported(what.into()));
                    }
                };
                out.push(CallArg::Scalar(self.or_zero(&value)?));
            }
        }
        Ok(())
    }

    /// Complete `results` to one local per value the callee's derivative returns: a new local for each value the
    /// caller does not take, then the tangent of each float value.
    fn result_locals(&self, f: &KernelFn, results: &mut Vec<u32>, locals: &mut Vec<LocalDecl>) {
        let mut fresh = |decl: &LocalDecl| {
            locals.push(*decl);
            (locals.len() - 1) as u32
        };
        let values: Vec<&LocalDecl> = f.all_results().map(|l| &f.locals[l as usize]).collect();
        for decl in values.iter().skip(results.len()) {
            results.push(fresh(decl));
        }
        for (i, decl) in values.iter().enumerate() {
            if !has_tangent(decl.elem) {
                continue;
            }
            let tangent = self.local(results[i]).unwrap_or_else(|| fresh(decl));
            results.push(tangent);
        }
    }
}
