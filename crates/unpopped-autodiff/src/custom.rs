// SPDX-License-Identifier: MIT OR Apache-2.0
//! Derivatives the author supplies for a function, used in place of differentiating its body.

use unpopped::ir::ScalarExpr;
use unpopped::kernel::{CallArg, KernelFn, Module, ParamKind};
use unpopped_vocab::ElementKind;

use crate::AutodiffError;
use crate::floats::has_tangent;
use crate::inline::field_value;

/// The derivatives an author supplies for one function of a module. Every call of that function is then differentiated
/// by them, and its body is only run for its values. Nothing checks that they are the derivative of that body.
///
/// The function may take scalar and struct parameters; a struct counts as its fields, in order. Its derivatives take
/// scalar parameters only, one for each scalar or field. All three have the same compute type.
///
/// - The forward derivative takes the function's parameters, then the tangent of each floating-point one. It returns the
///   function's values, then the tangent of each floating-point one.
/// - The reverse derivative takes the function's parameters, then the adjoint of each floating-point value the function
///   returns. It returns the adjoint of each floating-point parameter.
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

/// The types of what a function takes and of what it returns.
struct Signature {
    takes: Vec<ElementKind>,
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
            ParamKind::Scalar { ty, .. } => takes.push(*ty),
            ParamKind::Struct { fields } if structs => takes.extend(fields.iter().map(|x| x.ty)),
            _ => {
                let kinds = if structs {
                    "a scalar or a struct"
                } else {
                    "a scalar"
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

/// The scalars a call of `f`, made in `caller`, passes to a custom derivative: for each scalar parameter and each
/// struct field, in order, the local of `f` it binds and its value in `caller`.
pub(crate) fn scalar_arguments(
    f: &KernelFn,
    args: &[CallArg],
    caller: &KernelFn,
) -> Result<Vec<(u32, ScalarExpr)>, AutodiffError> {
    let mut out = Vec::new();
    for (param, arg) in f.params.iter().zip(args) {
        match (&param.kind, arg) {
            (ParamKind::Scalar { local, .. }, CallArg::Scalar(e)) => {
                out.push((*local, e.clone()));
            }
            (ParamKind::Struct { fields }, arg) => {
                for (j, field) in fields.iter().enumerate() {
                    out.push((field.local, field_value(caller, arg, j)?));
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
        let mut forward = Signature {
            takes: primal.takes.clone(),
            returns: primal.returns.clone(),
        };
        forward.takes.extend(floats(&primal.takes));
        forward.returns.extend(floats(&primal.returns));
        let mut reverse = Signature {
            takes: primal.takes.clone(),
            returns: floats(&primal.takes).collect(),
        };
        reverse.takes.extend(floats(&primal.returns));
        for (derivative, want) in [(c.forward, forward), (c.reverse, reverse)] {
            let Some(d) = derivative else {
                continue;
            };
            let (its_compute, got) = signature(m, d, false)?;
            if its_compute != compute || got.takes != want.takes || got.returns != want.returns {
                return Err(refused(format!(
                    "function {d} must take {:?}, return {:?} and compute in {compute:?} to be a derivative of function {f}",
                    want.takes, want.returns
                )));
            }
        }
    }
    Ok(())
}
