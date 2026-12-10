// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reverse mode through a [`Module`]: every call is first replaced by the body of its callee, over new locals, so the
//! reverse sweep sees one function and needs no rule of its own for a call.

use std::convert::Infallible;

use unpopped::ir::ScalarExpr as E;
use unpopped::kernel::{
    Block, CallArg, KernelFn, LocalDecl, Module, ParamKind, Place, Stmt, check_module,
};
use unpopped::types::map_children;

use crate::reverse::{reverse, unsupported};
use crate::{AutodiffError, variant_name};

/// The most calls that may be inlined. Functions that each call the next one twice double the count at every level.
const MOST_CALLS: u32 = 1 << 10;

/// The kernel that computes function `entry` of `m` and then the gradient with respect to the parameters `wrt` of that
/// function, with the parameters laid out as [`crate::reverse`] lays them out.
///
/// The result is one function: each call is replaced by the body of its callee.
///
/// # Errors
///
/// An [`AutodiffError`] naming what cannot be differentiated. Recursive functions, callees with allocations or early
/// returns, and more than 1024 calls after inlining are refused.
pub fn reverse_module(m: &Module, entry: u32, wrt: &[usize]) -> Result<KernelFn, AutodiffError> {
    check_module(m, entry).map_err(AutodiffError::Invalid)?;
    let source = m.fns[entry as usize].resolve_aggregates().into_owned();
    if source.max_depth.is_some() {
        return Err(unsupported("a recursive function"));
    }
    let mut inliner = Inliner {
        module: m,
        locals: source.locals.clone(),
        calls: 0,
    };
    let frame = Frame {
        base: 0,
        buffers: (0..source.params.len() as u32).collect(),
    };
    let body = inliner.block(&source, &frame, &source.body)?;
    let mut flat = source;
    flat.body = body;
    flat.locals = inliner.locals;
    reverse(&flat, wrt)
}

/// Where the names of one function being inlined end up in the result.
struct Frame {
    /// Its local `i` becomes local `base + i`.
    base: u32,
    /// The entry's buffer parameter that each of its buffer parameters names.
    buffers: Vec<u32>,
}

impl Frame {
    fn local(&self, local: u32) -> u32 {
        self.base + local
    }

    fn expr(&self, e: &E) -> E {
        match e {
            E::Local(local) => E::Local(self.local(*local)),
            other => map_children(other, &mut |c| Ok::<_, Infallible>(self.expr(c)))
                .unwrap_or_else(|never| match never {}),
        }
    }

    fn place(&self, place: &Place) -> Result<Place, AutodiffError> {
        let Place::Logical { buffer, coords } = place else {
            return Err(unsupported(format!(
                "reverse mode of this {} place",
                variant_name(place)
            )));
        };
        Ok(Place::Logical {
            buffer: self.buffers[*buffer as usize],
            coords: coords.iter().map(|c| self.expr(c)).collect(),
        })
    }
}

struct Inliner<'a> {
    module: &'a Module,
    /// The locals of the result.
    locals: Vec<LocalDecl>,
    /// How many calls have been inlined.
    calls: u32,
}

impl Inliner<'_> {
    /// `block`, a block of function `f`, as it reads in the result.
    fn block(&mut self, f: &KernelFn, at: &Frame, block: &Block) -> Result<Block, AutodiffError> {
        let mut out = Vec::new();
        for s in &block.0 {
            match s {
                Stmt::Call {
                    callee,
                    args,
                    result,
                } => self.call((f, at), (*callee, args), result.as_slice(), &mut out)?,
                Stmt::CallTuple {
                    callee,
                    args,
                    results,
                } => self.call((f, at), (*callee, args), results, &mut out)?,
                other => out.push(self.statement(f, at, other)?),
            }
        }
        Ok(Block(out))
    }

    /// A statement that is not a call, renamed.
    fn statement(&mut self, f: &KernelFn, at: &Frame, s: &Stmt) -> Result<Stmt, AutodiffError> {
        Ok(match s {
            Stmt::Let { local, init } => Stmt::Let {
                local: at.local(*local),
                init: at.expr(init),
            },
            Stmt::Assign { local, value } => Stmt::Assign {
                local: at.local(*local),
                value: at.expr(value),
            },
            Stmt::Load { local, place } => Stmt::Load {
                local: at.local(*local),
                place: at.place(place)?,
            },
            Stmt::Store { place, value } => Stmt::Store {
                place: at.place(place)?,
                value: at.expr(value),
            },
            Stmt::If { cond, then, els } => Stmt::If {
                cond: at.expr(cond),
                then: self.block(f, at, then)?,
                els: self.block(f, at, els)?,
            },
            Stmt::For {
                local,
                start,
                end,
                step,
                unroll,
                body,
            } => Stmt::For {
                local: at.local(*local),
                start: at.expr(start),
                end: at.expr(end),
                step: at.expr(step),
                unroll: *unroll,
                body: self.block(f, at, body)?,
            },
            other => {
                let what = format!("reverse mode of this {} statement", variant_name(other));
                return Err(unsupported(what));
            }
        })
    }

    /// Append the body of `callee`: its parameters bound to the arguments, then its statements, then the caller's
    /// `results` bound to the values it returns.
    fn call(
        &mut self,
        (caller, at): (&KernelFn, &Frame),
        (callee, args): (u32, &[CallArg]),
        results: &[u32],
        out: &mut Vec<Stmt>,
    ) -> Result<(), AutodiffError> {
        let f = self.callee(caller, callee)?;
        let mut inner = Frame {
            base: self.locals.len() as u32,
            buffers: vec![0; f.params.len()],
        };
        self.locals.extend_from_slice(&f.locals);
        for (p, (param, arg)) in f.params.iter().zip(args).enumerate() {
            match (&param.kind, arg) {
                (ParamKind::Buffer { .. }, CallArg::Buffer(b)) => {
                    inner.buffers[p] = at.buffers[*b as usize];
                }
                (ParamKind::Scalar { local, .. }, CallArg::Scalar(e)) => out.push(Stmt::Let {
                    local: inner.local(*local),
                    init: at.expr(e),
                }),
                (ParamKind::Struct { fields }, arg) => {
                    for (j, field) in fields.iter().enumerate() {
                        out.push(Stmt::Let {
                            local: inner.local(field.local),
                            init: at.expr(&field_value(caller, arg, j)?),
                        });
                    }
                }
                _ => return Err(unsupported("reverse mode of this form of call argument")),
            }
        }
        out.extend(self.block(&f, &inner, &f.body)?.0);
        for (&dst, src) in results.iter().zip(f.all_results()) {
            out.push(Stmt::Let {
                local: at.local(dst),
                init: E::Local(inner.local(src)),
            });
        }
        Ok(())
    }

    /// Function `callee`, if it can be inlined into `caller`.
    fn callee(&mut self, caller: &KernelFn, callee: u32) -> Result<KernelFn, AutodiffError> {
        let f = self.module.fns[callee as usize]
            .resolve_aggregates()
            .into_owned();
        if f.max_depth.is_some() {
            return Err(unsupported("a recursive function"));
        }
        if f.compute != caller.compute {
            return Err(AutodiffError::MixedFloat(format!("function {callee}")));
        }
        if !f.allocs.is_empty() {
            return Err(unsupported("reverse mode of a callee with allocations"));
        }
        self.calls += 1;
        if self.calls > MOST_CALLS {
            return Err(unsupported(format!(
                "reverse mode of more than {MOST_CALLS} inlined calls"
            )));
        }
        Ok(f)
    }
}

/// The value `arg`, an argument of a struct parameter, gives field `j`.
fn field_value(caller: &KernelFn, arg: &CallArg, j: usize) -> Result<E, AutodiffError> {
    match arg {
        CallArg::Struct(values) => Ok(values[j].clone()),
        CallArg::Group(g) => Ok(E::Local(caller.groups[*g as usize].locals[j])),
        _ => Err(unsupported("this form of struct argument")),
    }
}
