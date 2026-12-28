// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Automatic differentiation**, forward and reverse, of a kernel-layer function (union row Slang 49; design decision D3: a
//! transformation over the kernel layer, not an IR node). See the crate README for what is covered.

mod branches;
mod calls;
mod custom;
mod exits;
mod expr;
mod floats;
mod folds;
mod inline;
mod loops;
mod memory;
mod phases;
mod reverse;

pub use calls::{forward_module, forward_module_with};
pub use custom::CustomDerivative;
pub use inline::{reverse_module, reverse_module_bounded, reverse_module_with};
pub use reverse::{reverse, reverse_bounded};

use std::fmt;

use unpopped::exec::Scope;
use unpopped::ir::{BinaryOp, ReduceOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, CollectiveKind, KernelError, KernelFn, LocalDecl, Module, Param, ParamKind,
    Place, Stmt, check_kernel,
};
use unpopped::types::Ty;
use unpopped_vocab::ElementKind;

use calls::Body;
use floats::has_tangent;

/// Why a kernel was not differentiated.
#[derive(Debug)]
#[non_exhaustive]
pub enum AutodiffError {
    /// The input, or the produced kernel, fails [`check_kernel`].
    Invalid(KernelError),
    /// The compute type is not `F32` or `F64`.
    ComputeType(ElementKind),
    /// A local, buffer or allocation holds a float that is not `F16`, `Bf16`, `F32` or `F64`, or is a packed float; or a
    /// callee has another compute type.
    MixedFloat(String),
    /// An entry of `wrt` names no differentiable parameter, or names one twice.
    Parameter(usize),
    /// A read-write floating-point buffer is not listed in `wrt`.
    InactiveReadWrite(usize),
    /// A statement, expression or place this transformation does not differentiate.
    Unsupported(String),
    /// A [`CustomDerivative`] that cannot be used.
    CustomDerivative(String),
}

impl fmt::Display for AutodiffError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(e) => write!(f, "invalid kernel: {e:?}"),
            Self::ComputeType(k) => write!(f, "compute type {k:?} is not F32 or F64"),
            Self::MixedFloat(what) => {
                write!(f, "{what} has a float type that is not differentiated")
            }
            Self::Parameter(i) => write!(f, "parameter {i} cannot be differentiated here"),
            Self::InactiveReadWrite(i) => {
                write!(f, "read-write buffer {i} must be differentiated")
            }
            Self::Unsupported(what) => write!(f, "{what} is not differentiated"),
            Self::CustomDerivative(what) => write!(f, "custom derivative: {what}"),
        }
    }
}

impl std::error::Error for AutodiffError {}

/// Integer and boolean types: their values have no derivative.
pub(crate) fn is_integer(k: ElementKind) -> bool {
    use ElementKind as K;
    matches!(
        k,
        K::I2
            | K::I4
            | K::I8
            | K::I16
            | K::I32
            | K::I64
            | K::I128
            | K::I256
            | K::U2
            | K::U4
            | K::U8
            | K::U16
            | K::U32
            | K::U64
            | K::U128
            | K::U256
            | K::Bool
            | K::B1
    )
}

/// The name of the variant `value` debug-prints as.
pub(crate) fn variant_name(value: &impl fmt::Debug) -> String {
    format!("{value:?}")
        .chars()
        .take_while(char::is_ascii_alphanumeric)
        .collect()
}

/// Where each tangent lives in the produced kernel.
pub(crate) struct Tangents {
    pub(crate) compute: ElementKind,
    /// Type of each original local, for typing the original expressions.
    tys: Vec<Ty>,
    /// Tangent local of each original local; `None` for integers and inactive float scalar parameters.
    pub(crate) locals: Vec<Option<u32>>,
    /// Tangent buffer parameter of each original parameter.
    buffers: Vec<Option<u32>>,
    /// Element type of each original parameter that is a buffer.
    elems: Vec<Option<ElementKind>>,
    /// Element type and tangent allocation of each original allocation.
    pub(crate) allocs: Vec<(ElementKind, Option<u32>)>,
}

/// The kernel that computes `kernel` and its derivative along the parameters `wrt` (indices into `kernel.params`).
///
/// Parameter `kernel.params.len() + i` of the result is the tangent of parameter `wrt[i]`.
///
/// # Errors
///
/// An [`AutodiffError`] naming what cannot be differentiated.
pub fn forward(kernel: &KernelFn, wrt: &[usize]) -> Result<KernelFn, AutodiffError> {
    check_kernel(kernel).map_err(AutodiffError::Invalid)?;
    let source = kernel.resolve_aggregates().into_owned();
    // `check_kernel` refuses a call, so nothing here reads the module or asks for a callee.
    let module = Module::new(Vec::new());
    let mut variants = calls::Variants::default();
    let mut out = calls::function(&module, &source, wrt, (false, &mut variants))?;
    out.name = format!("{}_fwd", source.name);
    check_kernel(&out).map_err(AutodiffError::Invalid)?;
    Ok(out)
}

/// Add the tangent locals and parameters to `out`.
fn declare(k: &KernelFn, wrt: &[usize], out: &mut KernelFn) -> Result<Tangents, AutodiffError> {
    let mut t = Tangents {
        compute: k.compute,
        tys: k.locals.iter().map(local_ty).collect(),
        locals: vec![None; k.locals.len()],
        buffers: vec![None; k.params.len()],
        elems: k.params.iter().map(buffer_elem).collect(),
        allocs: Vec::new(),
    };
    check_types(k, wrt)?;
    t.allocs = memory::declare_allocs(k, out)?;
    let scalar_params: Vec<u32> = k.params.iter().flat_map(scalar_locals).collect();
    for (i, decl) in k.locals.iter().enumerate() {
        if has_tangent(decl.elem) && !scalar_params.contains(&(i as u32)) {
            t.locals[i] = Some(add_local(out, decl.elem));
        }
    }
    for &p in wrt {
        add_tangent_param(k, p, &mut t, out)?;
    }
    Ok(t)
}

fn check_types(k: &KernelFn, wrt: &[usize]) -> Result<(), AutodiffError> {
    for (i, d) in k.locals.iter().enumerate() {
        let float = !is_integer(d.elem);
        if float && (!has_tangent(d.elem) || d.lanes != 1 || d.pointer.is_some()) {
            return Err(AutodiffError::MixedFloat(format!("local {i}")));
        }
    }
    for (i, p) in k.params.iter().enumerate() {
        let ParamKind::Buffer { elem, role, .. } = &p.kind else {
            continue;
        };
        if !is_integer(*elem) && !has_tangent(*elem) {
            return Err(AutodiffError::MixedFloat(format!("buffer {i}")));
        }
        if !is_integer(*elem) && *role == BufferRole::ReadWrite && !wrt.contains(&i) {
            return Err(AutodiffError::InactiveReadWrite(i));
        }
    }
    Ok(())
}

fn local_ty(d: &LocalDecl) -> Ty {
    match d.lanes {
        1 => Ty::Scalar(d.elem),
        lanes => Ty::Packed(d.elem, lanes),
    }
}

fn buffer_elem(p: &Param) -> Option<ElementKind> {
    match p.kind {
        ParamKind::Buffer { elem, .. } => Some(elem),
        _ => None,
    }
}

/// The locals a parameter binds.
fn scalar_locals(p: &Param) -> Vec<u32> {
    match &p.kind {
        ParamKind::Scalar { local, .. } => vec![*local],
        ParamKind::Struct { fields } => fields.iter().map(|f| f.local).collect(),
        _ => Vec::new(),
    }
}

fn add_local(out: &mut KernelFn, elem: ElementKind) -> u32 {
    out.locals.push(LocalDecl::scalar(elem));
    (out.locals.len() - 1) as u32
}

fn add_tangent_param(
    k: &KernelFn,
    p: usize,
    t: &mut Tangents,
    out: &mut KernelFn,
) -> Result<(), AutodiffError> {
    let bad = AutodiffError::Parameter(p);
    let Some(param) = k.params.get(p) else {
        return Err(bad);
    };
    let name = format!("d_{}", param.name);
    match &param.kind {
        ParamKind::Buffer { elem, role, rank } if has_tangent(*elem) && t.buffers[p].is_none() => {
            t.buffers[p] = Some(out.params.len() as u32);
            out.params.push(Param::buffer(name, *elem, *role, *rank));
        }
        ParamKind::Scalar { ty, local }
            if has_tangent(*ty) && t.locals[*local as usize].is_none() =>
        {
            let tangent = add_local(out, *ty);
            t.locals[*local as usize] = Some(tangent);
            out.params.push(Param::scalar(name, *ty, tangent));
        }
        _ => return Err(bad),
    }
    Ok(())
}

/// Whether `s` computes no value, so that it has no tangent.
fn carries_no_value(s: &Stmt) -> bool {
    matches!(
        s,
        Stmt::Barrier { .. }
            | Stmt::MaskedSync { .. }
            | Stmt::Fence { .. }
            | Stmt::Break
            | Stmt::Continue
            | Stmt::Return
            | Stmt::Trap
            | Stmt::Print { .. }
            | Stmt::Sleep { .. }
            | Stmt::Assume { .. }
            | Stmt::LaneFact { .. }
            | Stmt::ScheduleHint { .. }
    )
}

impl Tangents {
    /// Each statement of `block`, preceded by the statement that computes its tangent. The tangent comes first because
    /// it reads the values the locals held before the statement.
    fn block(&self, block: &Block, body: &mut Body<'_, '_>) -> Result<Block, AutodiffError> {
        let mut out = Vec::new();
        for s in &block.0 {
            self.statement(s, body, &mut out)?;
        }
        Ok(Block(out))
    }

    fn statement(
        &self,
        s: &Stmt,
        body: &mut Body<'_, '_>,
        out: &mut Vec<Stmt>,
    ) -> Result<(), AutodiffError> {
        match s {
            Stmt::Let { local, init } => {
                if let Some(d) = self.local(*local) {
                    let init = self.or_zero(init)?;
                    out.push(Stmt::Let { local: d, init });
                }
            }
            Stmt::Assign { local, value } => {
                if let Some(d) = self.local(*local) {
                    let value = self.or_zero(value)?;
                    out.push(Stmt::Assign { local: d, value });
                }
            }
            Stmt::Load { local, place } => self.load(*local, place, out)?,
            Stmt::MaskedLoad {
                local,
                place,
                mask,
                fill,
            } => self.masked_load(*local, place, (mask, fill), out)?,
            Stmt::Store { place, value } => self.store(place, value, None, out)?,
            Stmt::MaskedStore { place, value, mask } => {
                self.store(place, value, Some(mask), out)?;
            }
            Stmt::Collective {
                kind:
                    CollectiveKind::Reduce(ReduceOp::Sum)
                    | CollectiveKind::Scan {
                        op: ReduceOp::Sum, ..
                    }
                    | CollectiveKind::Broadcast { .. }
                    | CollectiveKind::Shuffle { .. },
                ..
            } => self.linear_collective(s, out)?,
            Stmt::Collective {
                kind: CollectiveKind::Reduce(op @ (ReduceOp::Max | ReduceOp::Min)),
                value,
                result,
                scope,
            } if self.local(*result).is_some() => {
                out.push(s.clone());
                self.extreme_collective(*op, value, (*result, *scope), body, out)?;
                return Ok(());
            }
            Stmt::Collective {
                kind: CollectiveKind::Reduce(ReduceOp::Prod),
                value,
                result,
                scope,
            } if self.local(*result).is_some() => {
                out.push(s.clone());
                if let Some(d) = self.local(*result) {
                    self.product_collective(value, (*result, d, *scope), body, out)?;
                }
                return Ok(());
            }
            Stmt::Collective {
                kind:
                    CollectiveKind::Scan {
                        op: op @ (ReduceOp::Max | ReduceOp::Min),
                        exclusive,
                    },
                value,
                result,
                scope,
            } if self.local(*result).is_some() => {
                out.push(s.clone());
                if let Some(d) = self.local(*result) {
                    let kind = (*op, *exclusive);
                    self.extreme_scan(kind, value, (*result, d, *scope), body, out)?;
                }
                return Ok(());
            }
            Stmt::Collective { kind, .. } => {
                let what = format!("the collective {kind:?}");
                return Err(AutodiffError::Unsupported(what));
            }
            // These are replaced by their derivative rather than preceded by it.
            Stmt::If { .. }
            | Stmt::For { .. }
            | Stmt::While { .. }
            | Stmt::Call { .. }
            | Stmt::CallTuple { .. } => {
                out.push(self.replaced(s, body)?);
                return Ok(());
            }
            other if carries_no_value(other) => {}
            other => return Err(AutodiffError::Unsupported(variant_name(other))),
        }
        out.push(s.clone());
        Ok(())
    }

    /// The tangent of a store, under the same mask if it has one.
    fn store(
        &self,
        place: &Place,
        value: &ScalarExpr,
        mask: Option<&ScalarExpr>,
        out: &mut Vec<Stmt>,
    ) -> Result<(), AutodiffError> {
        let Some(place) = self.stored(place)? else {
            return Ok(());
        };
        let value = self.or_zero(value)?;
        out.push(match mask {
            Some(mask) => Stmt::MaskedStore {
                place,
                value,
                mask: mask.clone(),
            },
            None => Stmt::Store { place, value },
        });
        Ok(())
    }

    /// A control statement with its blocks differentiated (conditions and bounds are unchanged), or a call of the
    /// callee's derivative.
    fn replaced(&self, s: &Stmt, body: &mut Body<'_, '_>) -> Result<Stmt, AutodiffError> {
        let mut s = s.clone();
        match &mut s {
            Stmt::If { then, els, .. } => {
                *then = self.block(then, body)?;
                *els = self.block(els, body)?;
            }
            Stmt::For { body: inner, .. } | Stmt::While { body: inner, .. } => {
                *inner = self.block(inner, body)?;
            }
            Stmt::Call { .. } | Stmt::CallTuple { .. } => return self.call_statement(&s, body),
            _ => {}
        }
        Ok(s)
    }

    /// The same collective over the tangents. A sum reduction, a sum scan (inclusive or exclusive), a broadcast and a
    /// shuffle each give a lane a sum or a copy of values the lanes contributed, so a result is linear in them: its
    /// tangent is that sum or copy of their tangents. The lane operand of a broadcast or a shuffle is not differentiated.
    fn linear_collective(&self, s: &Stmt, out: &mut Vec<Stmt>) -> Result<(), AutodiffError> {
        let mut tangent = s.clone();
        let Stmt::Collective { value, result, .. } = &mut tangent else {
            return Ok(());
        };
        let Some(d) = self.local(*result) else {
            return Ok(());
        };
        *value = self.or_zero(value)?;
        *result = d;
        out.push(tangent);
        Ok(())
    }

    /// The tangent of a maximum or minimum reduction, which follows the oracle's rule that the first lane holding the
    /// extreme wins a tie. After the reduction (so `result` is set) an exclusive scan of the same fold gives each lane the
    /// extreme of the lanes before it; a lane is the winner when its value equals the result and the lanes before it are
    /// strictly worse. The tangent is the sum reduction of the winner's tangent and zero from every other lane. A NaN lane
    /// makes the result NaN and no lane the winner, so its tangent is zero.
    fn extreme_collective(
        &self,
        op: ReduceOp,
        value: &ScalarExpr,
        (result, scope): (u32, Scope),
        body: &mut Body<'_, '_>,
        out: &mut Vec<Stmt>,
    ) -> Result<(), AutodiffError> {
        let Some(d) = self.local(result) else {
            return Ok(());
        };
        let elem = body.locals[result as usize].elem;
        let mut fresh = |elem: ElementKind| {
            body.locals.push(LocalDecl::scalar(elem));
            (body.locals.len() - 1) as u32
        };
        let before = fresh(elem);
        let kept = fresh(elem);
        out.push(Stmt::Collective {
            kind: CollectiveKind::Scan {
                op,
                exclusive: true,
            },
            value: value.clone(),
            result: before,
            scope,
        });
        out.push(Stmt::Let {
            local: kept,
            init: self.winner_tangent(op, value, (result, before), elem)?,
        });
        out.push(Stmt::Collective {
            kind: CollectiveKind::Reduce(ReduceOp::Sum),
            value: ScalarExpr::Local(kept),
            result: d,
            scope,
        });
        Ok(())
    }

    /// The tangent of the lane's own value where it is the winner (equal to the result, the lanes before it `before`
    /// strictly worse), and zero elsewhere.
    fn winner_tangent(
        &self,
        op: ReduceOp,
        value: &ScalarExpr,
        (result, before): (u32, u32),
        elem: ElementKind,
    ) -> Result<ScalarExpr, AutodiffError> {
        let worse = if op == ReduceOp::Max {
            BinaryOp::CmpLt
        } else {
            BinaryOp::CmpGt
        };
        let compare = |op: BinaryOp, a: &ScalarExpr, b: &ScalarExpr| {
            ScalarExpr::Binary(op, Box::new(a.clone()), Box::new(b.clone()))
        };
        let result_value = ScalarExpr::Local(result);
        let zero = self.constant(0.0, elem);
        let strictly_worse_before = ScalarExpr::Select(
            Box::new(compare(worse, &ScalarExpr::Local(before), &result_value)),
            Box::new(self.or_zero(value)?),
            Box::new(zero.clone()),
        );
        Ok(ScalarExpr::Select(
            Box::new(compare(BinaryOp::CmpEq, value, &result_value)),
            Box::new(strictly_worse_before),
            Box::new(zero),
        ))
    }

    fn local(&self, local: u32) -> Option<u32> {
        self.locals.get(local as usize).copied().flatten()
    }

    fn or_zero(&self, e: &ScalarExpr) -> Result<ScalarExpr, AutodiffError> {
        match self.derivative(e)? {
            Some(d) => Ok(d),
            None => Ok(self.constant(0.0, self.ty_of(e)?)),
        }
    }

    /// Zero in the type of the original local `local`.
    fn zero_local(&self, local: u32) -> Result<ScalarExpr, AutodiffError> {
        Ok(self.constant(0.0, self.ty_of(&ScalarExpr::Local(local))?))
    }

    fn load(&self, local: u32, place: &Place, out: &mut Vec<Stmt>) -> Result<(), AutodiffError> {
        let Some(d) = self.local(local) else {
            return Ok(());
        };
        out.push(match self.tangent_place(place)? {
            Some(place) => Stmt::Load { local: d, place },
            None => Stmt::Let {
                local: d,
                init: self.zero_local(local)?,
            },
        });
        Ok(())
    }

    fn masked_load(
        &self,
        local: u32,
        place: &Place,
        (mask, fill): (&ScalarExpr, &ScalarExpr),
        out: &mut Vec<Stmt>,
    ) -> Result<(), AutodiffError> {
        let Some(d) = self.local(local) else {
            return Ok(());
        };
        let fill = self.or_zero(fill)?;
        out.push(match self.tangent_place(place)? {
            Some(place) => Stmt::MaskedLoad {
                local: d,
                place,
                mask: mask.clone(),
                fill,
            },
            // An inactive buffer: the tangent is zero where it is read, and the fill's tangent elsewhere.
            None => Stmt::Let {
                local: d,
                init: ScalarExpr::Select(
                    Box::new(mask.clone()),
                    Box::new(self.zero_local(local)?),
                    Box::new(fill),
                ),
            },
        });
        Ok(())
    }
}
