// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reverse mode through a [`Module`]: every call is first replaced by the body of its callee, over new locals, so the
//! reverse sweep sees one function and needs no rule of its own for a call. A call of a function with a custom reverse
//! derivative stays one step: its body and the derivative are both inlined, but set aside for the two sweeps.

use std::convert::Infallible;

use unpopped::exec::{AllocDecl, Extent};
use unpopped::ir::ScalarExpr as E;
use unpopped::kernel::{
    Block, CallArg, KernelFn, LocalDecl, Module, ParamKind, Place, Stmt, check_module,
};
use unpopped::types::map_children;
use unpopped_vocab::ElementKind;

use crate::custom::{self, CustomDerivative};
use crate::floats::has_tangent;
use crate::reverse::{transform, unsupported};
use crate::{AutodiffError, is_integer, scalar_locals, variant_name};

/// The most calls that may be inlined. Functions that each call the next one twice double the count at every level.
const MOST_CALLS: u32 = 1 << 10;

/// The kernel that computes function `entry` of `m` and then the gradient with respect to the parameters `wrt` of that
/// function, with the parameters laid out as [`crate::reverse`] lays them out.
///
/// The result is one function: each call is replaced by the body of its callee, and each inlined call gets its own copy
/// of the callee's allocations, which may only be `Private` ones of a fixed size. A copy of one with initial values has
/// them stored into it at the start of every call.
///
/// # Errors
///
/// An [`AutodiffError`] naming what cannot be differentiated. Recursive functions, callees with early
/// returns or other kinds of allocation, and more than 1024 calls after inlining are refused.
pub fn reverse_module(m: &Module, entry: u32, wrt: &[usize]) -> Result<KernelFn, AutodiffError> {
    reverse_module_with(m, entry, wrt, &[])
}

/// [`reverse_module`], using the reverse derivatives in `custom` for the functions they name.
///
/// # Errors
///
/// As [`reverse_module`], and [`AutodiffError::CustomDerivative`] for an entry of `custom` that cannot be used.
pub fn reverse_module_with(
    m: &Module,
    entry: u32,
    wrt: &[usize],
    custom: &[CustomDerivative],
) -> Result<KernelFn, AutodiffError> {
    check_module(m, entry).map_err(AutodiffError::Invalid)?;
    custom::check(m, entry, custom)?;
    let source = m.fns[entry as usize].resolve_aggregates().into_owned();
    if source.max_depth.is_some() {
        return Err(unsupported("a recursive function"));
    }
    let mut inliner = Inliner {
        module: m,
        locals: source.locals.clone(),
        allocs: source.allocs.clone(),
        calls: 0,
        rules: custom,
        custom: Vec::new(),
    };
    let frame = Frame {
        base: 0,
        first_alloc: 0,
        buffers: (0..source.params.len() as u32)
            .map(Memory::Buffer)
            .collect(),
    };
    let body = inliner.block(&source, &frame, &source.body)?;
    let mut flat = source;
    flat.body = body;
    flat.locals = inliner.locals;
    flat.allocs = inliner.allocs;
    transform(flat, wrt, &inliner.custom)
}

/// A call whose reverse derivative the author supplied.
#[derive(Clone)]
pub(crate) struct Custom {
    /// The forward sweep: the callee's body, inlined.
    pub(crate) primal: Block,
    /// For each float value of the callee: its local, and the local the derivative reads its adjoint from.
    pub(crate) seeds: Vec<(u32, u32)>,
    /// The reverse sweep: the derivative's body, inlined.
    pub(crate) backward: Block,
    /// For each float argument: the local holding it, and the local the derivative leaves its adjoint in.
    pub(crate) gradients: Vec<(u32, u32)>,
}

/// Where the names of one function being inlined end up in the result.
struct Frame {
    /// Its local `i` becomes local `base + i`.
    base: u32,
    /// Its allocation `i` becomes allocation `first_alloc + i`.
    first_alloc: u32,
    /// What each of its buffer parameters names.
    buffers: Vec<Memory>,
}

/// What a buffer parameter of an inlined function names in the result.
#[derive(Clone, Copy)]
enum Memory {
    /// A buffer parameter of the entry.
    Buffer(u32),
    /// An allocation the caller passed to it.
    Alloc(u32),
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
        Ok(match place {
            Place::Logical { buffer, coords } => self.element(*buffer, coords)?,
            Place::Alloc { alloc, index } => Place::Alloc {
                alloc: self.first_alloc + alloc,
                index: self.expr(index),
            },
            other => {
                let what = format!("reverse mode of this {} place", variant_name(other));
                return Err(unsupported(what));
            }
        })
    }

    /// The element of its buffer parameter `buffer` at `coords`. An allocation has one dimension.
    fn element(&self, buffer: u32, coords: &[E]) -> Result<Place, AutodiffError> {
        let coords: Vec<E> = coords.iter().map(|c| self.expr(c)).collect();
        Ok(match (self.buffers[buffer as usize], &coords[..]) {
            (Memory::Buffer(buffer), _) => Place::Logical { buffer, coords },
            (Memory::Alloc(alloc), [index]) => Place::Alloc {
                alloc,
                index: index.clone(),
            },
            _ => return Err(unsupported("reverse mode of this element of an allocation")),
        })
    }
}

struct Inliner<'a> {
    module: &'a Module,
    /// The custom derivatives still to be applied: none while inlining something that is not differentiated.
    rules: &'a [CustomDerivative],
    /// The calls that use one, in the order their placeholders name them.
    custom: Vec<Custom>,
    /// The locals of the result.
    locals: Vec<LocalDecl>,
    /// The allocations of the result: the entry's, then a copy of the callee's for each inlined call.
    allocs: Vec<AllocDecl>,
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
        if let Some(derivative) = custom::reverse_of(self.rules, callee) {
            let site = CustomSite {
                caller,
                at,
                callee,
                derivative,
                args,
                results,
            };
            return self.custom_call(site, out);
        }
        let f = self.callee(caller, callee)?;
        let mut inner = Frame {
            base: self.locals.len() as u32,
            first_alloc: self.adopt(&f, out),
            buffers: vec![Memory::Buffer(0); f.params.len()],
        };
        self.locals.extend_from_slice(&f.locals);
        bind_arguments(&f, (caller, at), args, &mut inner, out)?;
        out.extend(self.block(&f, &inner, &f.body)?.0);
        for (&dst, src) in results.iter().zip(f.all_results()) {
            out.push(Stmt::Let {
                local: at.local(dst),
                init: E::Local(inner.local(src)),
            });
        }
        Ok(())
    }

    /// Append a placeholder for a call of `callee`, whose reverse derivative is function `derivative`, between copies
    /// of its arguments and the bindings of its results.
    fn custom_call(
        &mut self,
        site: CustomSite<'_>,
        out: &mut Vec<Stmt>,
    ) -> Result<(), AutodiffError> {
        let CustomSite {
            caller,
            at,
            callee,
            derivative,
            args,
            results,
        } = site;
        let f = self.callee(caller, callee)?;
        let d = self.callee(caller, derivative)?;
        let held = self.hold((caller, at), &f, args, out)?;
        let rules = std::mem::take(&mut self.rules);
        let arguments: Vec<u32> = held.iter().map(|&(local, _)| local).collect();
        let (primal, values) = self.body(&f, &arguments)?;
        let seeds = self.seeds(&f, &values);
        let mut inputs = arguments;
        inputs.extend(seeds.iter().map(|&(_, seed)| seed));
        let (backward, gradients) = self.body(&d, &inputs)?;
        self.rules = rules;
        let floats = held.iter().filter(|&&(_, elem)| has_tangent(elem));
        let gradients = floats.map(|&(local, _)| local).zip(gradients).collect();
        out.push(Stmt::Call {
            callee: self.custom.len() as u32,
            args: Vec::new(),
            result: None,
        });
        self.custom.push(Custom {
            primal,
            seeds,
            backward,
            gradients,
        });
        for (&dst, src) in results.iter().zip(values) {
            out.push(Stmt::Let {
                local: at.local(dst),
                init: E::Local(src),
            });
        }
        Ok(())
    }

    /// For each result of `f` that has a derivative, the local holding it (of `values`) and a new local for its seed.
    fn seeds(&mut self, f: &KernelFn, values: &[u32]) -> Vec<(u32, u32)> {
        let mut seeds = Vec::new();
        for (value, src) in values.iter().zip(f.all_results()) {
            let decl = f.locals[src as usize];
            if has_tangent(decl.elem) {
                seeds.push((*value, self.fresh(decl)));
            }
        }
        seeds
    }

    /// Copy the arguments of a call of `f` into new locals, a struct's fields one by one: the derivative reads them as
    /// they were passed, so they are held where nothing assigns them again. Returns each local with its type.
    fn hold(
        &mut self,
        (caller, at): (&KernelFn, &Frame),
        f: &KernelFn,
        args: &[CallArg],
        out: &mut Vec<Stmt>,
    ) -> Result<Vec<(u32, ElementKind)>, AutodiffError> {
        let mut held = Vec::new();
        for (local, e) in custom::scalar_arguments(f, args, caller)? {
            let decl = f.locals[local as usize];
            let copy = self.fresh(decl);
            out.push(Stmt::Let {
                local: copy,
                init: at.expr(&e),
            });
            held.push((copy, decl.elem));
        }
        Ok(held)
    }

    /// The body of `f`, a function of scalar and struct parameters, inlined with its scalars and fields set to the
    /// locals `arguments`; and the locals that then hold what it returns.
    fn body(
        &mut self,
        f: &KernelFn,
        arguments: &[u32],
    ) -> Result<(Block, Vec<u32>), AutodiffError> {
        let mut out = Vec::new();
        let frame = Frame {
            base: self.locals.len() as u32,
            first_alloc: self.adopt(f, &mut out),
            buffers: Vec::new(),
        };
        self.locals.extend_from_slice(&f.locals);
        for (local, &argument) in f.params.iter().flat_map(scalar_locals).zip(arguments) {
            out.push(Stmt::Let {
                local: frame.local(local),
                init: E::Local(argument),
            });
        }
        out.extend(self.block(f, &frame, &f.body)?.0);
        let results = f.all_results().map(|l| frame.local(l)).collect();
        Ok((Block(out), results))
    }

    fn fresh(&mut self, decl: LocalDecl) -> u32 {
        self.locals.push(decl);
        (self.locals.len() - 1) as u32
    }

    /// Append a copy of the allocations of `f` for one inlined call, and return the index of the first. The call starts
    /// with their initial values again, so those are stored at the call, not declared on the copy.
    fn adopt(&mut self, f: &KernelFn, out: &mut Vec<Stmt>) -> u32 {
        let first = self.allocs.len() as u32;
        for a in &f.allocs {
            let mut copy = a.clone();
            copy.name = format!("{}_{}{}", a.name, f.name, self.calls);
            if let Some(values) = copy.init.take() {
                initialise(self.allocs.len() as u32, a.elem, &values, out);
            }
            self.allocs.push(copy);
        }
        first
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
        for a in &f.allocs {
            check_adoptable(a)?;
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

/// Refuse a callee's allocation that its copy in the caller would not stand for: a size that names a parameter would
/// name the caller's. A checked module has no callee allocation that is not `Private`.
fn check_adoptable(a: &AllocDecl) -> Result<(), AutodiffError> {
    if matches!(a.extent, Extent::Static(_)) && a.dyn_layout.is_none() {
        return Ok(());
    }
    let what = "reverse mode of a callee allocation sized by a parameter";
    Err(unsupported(what))
}

/// Store `values` into the elements of allocation `alloc`: one entry per element of type `elem`, an integer as its
/// value and a float as its bit pattern.
fn initialise(alloc: u32, elem: ElementKind, values: &[i128], out: &mut Vec<Stmt>) {
    for (i, &v) in values.iter().enumerate() {
        let value = if is_integer(elem) {
            E::ConstInt(v, elem)
        } else {
            let bits = match elem {
                ElementKind::F16 | ElementKind::Bf16 => ElementKind::U16,
                ElementKind::F64 => ElementKind::U64,
                _ => ElementKind::U32,
            };
            E::Bitcast(Box::new(E::ConstInt(v, bits)), elem)
        };
        let index = E::ConstInt(i as i128, ElementKind::U32);
        out.push(Stmt::Store {
            place: Place::Alloc { alloc, index },
            value,
        });
    }
}

/// Bind the parameters of `f`, whose body takes the frame `inner`, to the arguments of a call made at `at` in `caller`.
fn bind_arguments(
    f: &KernelFn,
    (caller, at): (&KernelFn, &Frame),
    args: &[CallArg],
    inner: &mut Frame,
    out: &mut Vec<Stmt>,
) -> Result<(), AutodiffError> {
    for (p, (param, arg)) in f.params.iter().zip(args).enumerate() {
        match (&param.kind, arg) {
            (ParamKind::Buffer { .. }, CallArg::Buffer(b)) => {
                inner.buffers[p] = at.buffers[*b as usize];
            }
            (ParamKind::Buffer { .. }, CallArg::Alloc(a)) => {
                inner.buffers[p] = Memory::Alloc(at.first_alloc + a);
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
    Ok(())
}

/// A call, in `caller` inlined at `at`, of a function whose reverse derivative the caller supplied.
struct CustomSite<'a> {
    caller: &'a KernelFn,
    at: &'a Frame,
    callee: u32,
    derivative: u32,
    args: &'a [CallArg],
    results: &'a [u32],
}

/// The value `arg`, an argument of a struct parameter, gives field `j`.
pub(crate) fn field_value(caller: &KernelFn, arg: &CallArg, j: usize) -> Result<E, AutodiffError> {
    match arg {
        CallArg::Struct(values) => Ok(values[j].clone()),
        CallArg::Group(g) => Ok(E::Local(caller.groups[*g as usize].locals[j])),
        _ => Err(unsupported("this form of struct argument")),
    }
}
