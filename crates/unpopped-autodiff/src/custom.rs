// SPDX-License-Identifier: MIT OR Apache-2.0
//! Derivatives the author supplies for a function, used in place of differentiating its body.

use unpopped::ir::ScalarExpr;
use unpopped::kernel::{BufferRole, CallArg, KernelFn, Module, ParamKind};
use unpopped_vocab::ElementKind;

use crate::AutodiffError;
use crate::floats::has_tangent;
use crate::inline::field_value;

/// The derivatives an author supplies for one function of a module. Every call of that function is then differentiated
/// by them, and its body is only run for its values. Nothing checks that they are the derivative of that body.
///
/// The function may take scalar, struct and buffer parameters; a struct counts as its fields, in order. Its
/// derivatives take one scalar parameter for each scalar or field and one buffer parameter, of the same element type,
/// role and rank, for each buffer. All three have the same compute type.
///
/// - The forward derivative takes the function's parameters, then the tangent of each floating-point one. It returns the
///   function's values, then the tangent of each floating-point one. A call passes only differentiated floating-point
///   buffers and allocations.
/// - The reverse derivative takes the function's parameters, then the adjoint of each floating-point value the function
///   returns, then an adjoint buffer (read-write, same element type and rank) for each floating-point buffer. It returns
///   the adjoint of each floating-point scalar or field. It runs in the reverse sweep, so it must treat its adjoint
///   buffers as [`crate::reverse`] does: add to those of the inputs (atomically in a launched kernel), and take and
///   zero those of the elements the function stores. A call passes only the entry's `Read` and `Write` buffers, the
///   floating-point ones listed in `wrt`.
///
/// A mode with no derivative supplied differentiates the body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CustomDerivative {
    function: u32,
    forward: Option<u32>,
    reverse: Option<u32>,
}

impl CustomDerivative {
    /// No derivative yet for function `function` of the module.
    #[must_use]
    pub fn new(function: u32) -> Self {
        Self {
            function,
            forward: None,
            reverse: None,
        }
    }

    /// Function `derivative` of the module is the forward derivative.
    #[must_use]
    pub fn with_forward(mut self, derivative: u32) -> Self {
        self.forward = Some(derivative);
        self
    }

    /// Function `derivative` of the module is the reverse derivative.
    #[must_use]
    pub fn with_reverse(mut self, derivative: u32) -> Self {
        self.reverse = Some(derivative);
        self
    }
}

/// The forward derivative supplied for function `function`.
pub(crate) fn forward_of(custom: &[CustomDerivative], function: u32) -> Option<u32> {
    custom.iter().find(|c| c.function == function)?.forward
}

/// The reverse derivative supplied for function `function`.
pub(crate) fn reverse_of(custom: &[CustomDerivative], function: u32) -> Option<u32> {
    custom.iter().find(|c| c.function == function)?.reverse
}

fn refused(what: String) -> AutodiffError {
    AutodiffError::CustomDerivative(what)
}

/// One parameter as a derivative sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slot {
    Scalar(ElementKind),
    Buffer(ElementKind, BufferRole, Option<u8>),
}

impl Slot {
    fn elem(self) -> ElementKind {
        match self {
            Self::Scalar(e) | Self::Buffer(e, ..) => e,
        }
    }
}

/// What a function takes and the types of what it returns.
struct Signature {
    takes: Vec<Slot>,
    returns: Vec<ElementKind>,
}

/// What `function` takes and returns. The fields of a struct parameter count one by one, if `structs` allows any.
fn signature(
    m: &Module,
    function: u32,
    structs: bool,
) -> Result<(ElementKind, Signature), AutodiffError> {
    let Some(f) = m.fns.get(function as usize) else {
        return Err(refused(format!("there is no function {function}")));
    };
    let f = f.resolve_aggregates();
    let mut takes = Vec::new();
    for p in &f.params {
        match &p.kind {
            ParamKind::Scalar { ty, .. } => takes.push(Slot::Scalar(*ty)),
            ParamKind::Buffer { elem, role, rank } => {
                takes.push(Slot::Buffer(*elem, *role, *rank));
            }
            ParamKind::Struct { fields }
                if structs && fields.iter().all(|f| f.pointer.is_none()) =>
            {
                takes.extend(fields.iter().map(|x| Slot::Scalar(x.ty)));
            }
            _ => {
                let kinds = if structs {
                    "a scalar, a struct or a buffer"
                } else {
                    "a scalar or a buffer"
                };
                return Err(refused(format!(
                    "function {function} has a parameter that is not {kinds}"
                )));
            }
        }
    }
    Ok((
        f.compute,
        Signature {
            takes,
            returns: returned(&f),
        },
    ))
}

fn returned(f: &KernelFn) -> Vec<ElementKind> {
    f.all_results().map(|l| f.locals[l as usize].elem).collect()
}

fn floats(types: &[ElementKind]) -> impl Iterator<Item = ElementKind> + '_ {
    types.iter().copied().filter(|&t| has_tangent(t))
}

/// What a call passes for one parameter of a function.
pub(crate) enum Passed<'a> {
    /// A scalar parameter or struct field: the local of the function it binds, and its value in the caller.
    Scalar(u32, ScalarExpr),
    /// A buffer parameter, its element type, and the caller's buffer or allocation.
    Buffer(ElementKind, &'a CallArg),
}

/// What a call of `f`, made in `caller`, passes to a custom derivative, in order, a struct field by field.
pub(crate) fn arguments<'a>(
    f: &KernelFn,
    args: &'a [CallArg],
    caller: &KernelFn,
) -> Result<Vec<Passed<'a>>, AutodiffError> {
    let mut out = Vec::new();
    for (param, arg) in f.params.iter().zip(args) {
        match (&param.kind, arg) {
            (ParamKind::Scalar { local, .. }, CallArg::Scalar(e)) => {
                out.push(Passed::Scalar(*local, e.clone()));
            }
            (ParamKind::Buffer { elem, .. }, CallArg::Buffer(_) | CallArg::Alloc(_)) => {
                out.push(Passed::Buffer(*elem, arg));
            }
            (ParamKind::Struct { fields }, arg) if fields.iter().all(|f| f.pointer.is_none()) => {
                for (j, field) in fields.iter().enumerate() {
                    out.push(Passed::Scalar(field.local, field_value(caller, arg, j)?));
                }
            }
            _ => {
                let what = "this form of call argument";
                return Err(AutodiffError::Unsupported(what.into()));
            }
        }
    }
    Ok(out)
}

/// What the forward derivative of a function with signature `primal` must take and return.
fn forward_signature(primal: &Signature) -> Signature {
    let mut takes = primal.takes.clone();
    takes.extend(primal.takes.iter().filter(|s| has_tangent(s.elem())));
    let mut returns = primal.returns.clone();
    returns.extend(floats(&primal.returns));
    Signature { takes, returns }
}

/// What the reverse derivative of function `f`, with signature `primal`, must take and return.
fn reverse_signature(f: u32, primal: &Signature) -> Result<Signature, AutodiffError> {
    let mut takes = primal.takes.clone();
    takes.extend(floats(&primal.returns).map(Slot::Scalar));
    let mut returns = Vec::new();
    for &slot in &primal.takes {
        match slot {
            Slot::Buffer(_, BufferRole::ReadWrite, _) => {
                return Err(refused(format!("function {f} has a read-write buffer")));
            }
            Slot::Buffer(elem, _, rank) if has_tangent(elem) => {
                takes.push(Slot::Buffer(elem, BufferRole::ReadWrite, rank));
            }
            Slot::Scalar(elem) if has_tangent(elem) => returns.push(elem),
            _ => {}
        }
    }
    Ok(Signature { takes, returns })
}

/// Refuse function `derivative` if it does not take and return `want` and compute in `compute`.
fn matches(
    m: &Module,
    (derivative, function): (u32, u32),
    (compute, want): (ElementKind, &Signature),
) -> Result<(), AutodiffError> {
    let (its_compute, got) = signature(m, derivative, false)?;
    if its_compute != compute || got.takes != want.takes || got.returns != want.returns {
        return Err(refused(format!(
            "function {derivative} must take {:?}, return {:?} and compute in {compute:?} to be a derivative of function {function}",
            want.takes, want.returns
        )));
    }
    Ok(())
}

/// Refuse a list that names a function twice or names the entry, and a derivative with the wrong signature.
pub(crate) fn check(
    m: &Module,
    entry: u32,
    custom: &[CustomDerivative],
) -> Result<(), AutodiffError> {
    for (i, c) in custom.iter().enumerate() {
        let f = c.function;
        if f == entry {
            return Err(refused(format!("function {f} is the entry")));
        }
        if custom[..i].iter().any(|other| other.function == f) {
            return Err(refused(format!("function {f} is listed twice")));
        }
        let (compute, primal) = signature(m, f, true)?;
        if let Some(d) = c.forward {
            matches(m, (d, f), (compute, &forward_signature(&primal)))?;
        }
        if let Some(d) = c.reverse {
            matches(m, (d, f), (compute, &reverse_signature(f, &primal)?))?;
        }
    }
    Ok(())
}
